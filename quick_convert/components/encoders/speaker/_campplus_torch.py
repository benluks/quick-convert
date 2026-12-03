"""Length-aware PyTorch execution for the CosyVoice CAM++ ONNX checkpoint."""

import re

import torch
import torch.nn.functional as F
from torch import nn


class TorchCAMPPlus(nn.Module):
    """Adapt the exported CAM++ weights once, including folded convolutions."""

    def __init__(self, path):
        super().__init__()
        import onnx
        from onnx import helper, numpy_helper

        graph = onnx.load(path).graph
        arrays = {value.name: numpy_helper.to_array(value) for value in graph.initializer}
        for node in graph.node:
            if node.op_type == "Constant":
                arrays[node.output[0]] = numpy_helper.to_array(helper.get_attribute_value(node.attribute[0]))
        self.ops = nn.ModuleDict()
        for node in graph.node:
            if node.op_type not in {"Conv", "BatchNormalization"}:
                continue
            name = re.sub(r"(\w+)/\1\.", r"\1.", node.name.strip("/")).replace("/", ".").rsplit(".", 1)[0]
            args = [torch.from_numpy(arrays[key].copy()) for key in node.input[1:]]
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            if node.op_type == "Conv":
                weight = args[0]
                rank = weight.ndim - 2
                pads = attrs["pads"]
                if pads[:rank] != pads[rank:]:
                    raise ValueError(f"Unsupported asymmetric CAMPPlus convolution: {name}")
                conv = nn.Conv1d if rank == 1 else nn.Conv2d
                op = conv(
                    weight.shape[1] * attrs["group"],
                    weight.shape[0],
                    weight.shape[2:],
                    stride=attrs["strides"],
                    padding=pads[:rank],
                    dilation=attrs["dilations"],
                    groups=attrs["group"],
                    bias=len(args) == 2,
                )
                op.weight = nn.Parameter(weight, requires_grad=False)
                if len(args) == 2:
                    op.bias = nn.Parameter(args[1], requires_grad=False)
            else:
                op = nn.BatchNorm1d(len(args[0]), eps=attrs["epsilon"])
                op.load_state_dict(dict(zip(("weight", "bias", "running_mean", "running_var"), args, strict=True)))
            self.ops[name.replace(".", "/")] = op
        if len(self.ops) != 281:
            raise ValueError("Unsupported CosyVoice CAMPPlus graph.")
        self.eval().requires_grad_(False)

    def train(self, mode=True):
        return super().train(False)

    def _op(self, name):
        return self.ops[name]

    def _head(self, features, mask):
        mask = mask[:, None, None]
        x = features.transpose(1, 2).unsqueeze(1)
        x = self._op("head/conv1")(x.masked_fill(~mask, 0)).relu()
        for stage in (1, 2):
            for block in (0, 1):
                prefix = f"head/layer{stage}/{block}"
                valid = x.masked_fill(~mask, 0)
                residual = self._op(f"{prefix}/shortcut/0")(valid) if block == 0 else valid
                hidden = self._op(f"{prefix}/conv1")(valid).relu()
                x = (self._op(f"{prefix}/conv2")(hidden.masked_fill(~mask, 0)) + residual).relu()
        x = self._op("head/conv2")(x.masked_fill(~mask, 0)).relu()
        return x.flatten(1, 2)

    def forward(self, features, lengths, *, pooled):
        # The exported checkpoint uses FP32 convolutions and statistics.
        cudnn = torch.backends.cudnn
        with (
            torch.autocast(features.device.type, enabled=False),
            cudnn.flags(
                enabled=cudnn.enabled,
                benchmark=cudnn.benchmark,
                benchmark_limit=cudnn.benchmark_limit,
                deterministic=cudnn.deterministic,
                allow_tf32=False,
            ),
        ):
            return self._forward(features.float(), lengths, pooled=pooled)

    def _forward(self, features, lengths, *, pooled):
        device = features.device
        mask = torch.arange(features.shape[1], device=device) < lengths[:, None]
        x = self._head(features, mask).masked_fill(~mask[:, None], 0)
        x = self._op("xvector/tdnn/linear")(x).relu()
        lengths = (lengths + 1) // 2
        width = x.shape[-1]
        mask = (torch.arange(width, device=device) < lengths[:, None])[:, None]
        chunk_count = (width + 99) // 100
        chunk_lengths = (lengths[:, None] - 100 * torch.arange(chunk_count, device=device)).clamp(1, 100)
        for block, depth in enumerate((12, 24, 16), start=1):
            for layer in range(1, depth + 1):
                prefix = f"xvector/block{block}/tdnnd{layer}"
                hidden = self._op(f"{prefix}/nonlinear1/batchnorm")(x).relu()
                hidden = self._op(f"{prefix}/linear1")(hidden).relu().masked_fill(~mask, 0)
                cam = f"{prefix}/cam_layer"
                local = self._op(f"{cam}/linear_local")(hidden)
                segments = F.pad(hidden, (0, 100 * chunk_count - width))
                segments = segments.reshape(*hidden.shape[:-1], chunk_count, 100).sum(-1) / chunk_lengths[:, None]
                context = hidden.sum(-1, keepdim=True) / lengths[:, None, None]
                context = context + segments.repeat_interleave(100, dim=-1)[..., :width]
                gating = self._op(f"{cam}/linear2")(self._op(f"{cam}/linear1")(context).relu()).sigmoid()
                x = torch.cat((x, local * gating), dim=1)
            prefix = f"xvector/transit{block}"
            x = self._op(f"{prefix}/nonlinear/batchnorm")(x).relu()
            x = self._op(f"{prefix}/linear")(x)
        frames = x.relu().masked_fill(~mask, 0)
        if not pooled:
            return frames.transpose(1, 2), lengths
        mean = frames.sum(-1) / lengths[:, None]
        variance = (frames - mean[..., None]).square().masked_fill(~mask, 0).sum(-1) / (lengths[:, None] - 1)
        stats = torch.cat((mean, variance.sqrt()), dim=-1)
        embedding = self._op("xvector/dense/linear")(stats.unsqueeze(-1)).squeeze(-1)
        return self._op("xvector/dense/nonlinear/batchnorm")(embedding), None


def campplus_filterbanks(waveforms, lengths):
    """Batched Kaldi-compatible log filterbanks with per-recording mean subtraction."""
    import torchaudio.compliance.kaldi as kaldi

    device = waveforms.device
    waveforms = F.pad(waveforms.float(), (0, max(0, 400 - waveforms.shape[-1])))
    window = torch.hann_window(400, periodic=False, device="cpu").pow(0.85).to(device)
    filters = F.pad(kaldi.get_mel_banks(80, 512, 16_000, 20, 0, 100, -500, 1.0)[0], (0, 1)).to(device)
    with torch.autocast(device.type, enabled=False):
        frames = waveforms.unfold(-1, 400, 160)
        frames = frames - frames.mean(-1, keepdim=True)
        previous = torch.cat((frames[..., :1], frames[..., :-1]), dim=-1)
        spectrum = torch.fft.rfft((frames - 0.97 * previous) * window, n=512).abs().square()
        features = (spectrum @ filters.T).clamp_min(torch.finfo(torch.float32).eps).log()
        frame_lengths = (lengths.clamp_min(400) - 400) // 160 + 1
        mask = torch.arange(features.shape[1], device=device) < frame_lengths[:, None]
        features = features.masked_fill(~mask[..., None], 0)
        mean = features.sum(1, keepdim=True) / frame_lengths[:, None, None]
        return (features - mean).masked_fill(~mask[..., None], 0), frame_lengths


def interpolate_prefixes(values, input_lengths, output_lengths):
    """Resize each prefix independently and zero-pad the returned batch."""
    positions = torch.arange(int(output_lengths.max()), device=values.device)
    scale = input_lengths / output_lengths.clamp_min(1)
    source = ((positions + 0.5) * scale[:, None] - 0.5).clamp_min(0)
    left = source.long().minimum(input_lengths[:, None] - 1)
    right = (left + 1).minimum(input_lengths[:, None] - 1)
    left_values = values.gather(1, left[..., None].expand(-1, -1, values.shape[-1]))
    right_values = values.gather(1, right[..., None].expand_as(left_values))
    result = torch.lerp(left_values, right_values, (source - left)[..., None])
    return result.masked_fill(positions[None, :, None] >= output_lengths[:, None, None], 0)
