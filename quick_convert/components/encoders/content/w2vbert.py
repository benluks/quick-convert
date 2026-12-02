from __future__ import annotations

from contextlib import nullcontext
from os import PathLike
from pathlib import Path

import torch
import torchaudio

from quick_convert.components.encoders.content.base import ContentEncoder, ContentFeatures
from quick_convert.data.types import AudioBatch


def _cuda_filterbank(waveforms, lengths, processor):
    device = waveforms.device
    dtype = torch.float64
    chunk_size = 16
    window = torch.as_tensor(processor.window, device=device, dtype=dtype)
    filters = torch.as_tensor(processor.mel_filters, device=device, dtype=dtype)
    frame_lengths = (lengths - 400) // 160 + 1
    frames_padded = (int(frame_lengths.max()) + 1) // 2 * 2
    chunks = []
    masks = []
    for wave, valid in zip(waveforms.split(chunk_size), frame_lengths.split(chunk_size), strict=True):
        frames = wave.unfold(-1, 400, 160).to(dtype, copy=True)
        frames *= 32768
        frames -= frames.mean(dim=-1, keepdim=True)
        first = frames[..., :1] * (1 - 0.97)
        frames = torch.cat((first, frames[..., 1:] - 0.97 * frames[..., :-1]), dim=-1)
        frames *= window
        spectrum = torch.fft.rfft(frames, n=512).to(torch.complex64)
        power = spectrum.real.to(dtype).square() + spectrum.imag.to(dtype).square()
        mels = (power @ filters).clamp_min(torch.finfo(torch.float32).eps).log().float()
        mask = torch.arange(mels.shape[1], device=device) < valid[:, None]
        masked = mels.masked_fill(~mask[..., None], 0)
        mean = masked.sum(1, keepdim=True) / valid[:, None, None]
        centered = (mels - mean).masked_fill(~mask[..., None], 0)
        variance = centered.square().sum(1, keepdim=True) / (valid - 1)[:, None, None]
        normalized = centered * (variance + 1e-7).rsqrt()
        normalized = normalized.masked_fill(~mask[..., None], processor.padding_value)
        normalized = normalized[:, :frames_padded]
        mask = mask[:, :frames_padded]
        if normalized.shape[1] < frames_padded:
            normalized = torch.nn.functional.pad(
                normalized, (0, 0, 0, frames_padded - normalized.shape[1]), value=processor.padding_value
            )
            mask = torch.nn.functional.pad(mask, (0, frames_padded - mask.shape[1]))
        chunks.append(normalized.reshape(wave.shape[0], frames_padded // 2, -1))
        masks.append(mask[:, 1::2])
    return torch.cat(chunks), torch.cat(masks).int()


class W2VBertContentEncoder(ContentEncoder):
    FEATURE_DIM = 1024
    SAMPLE_RATE = 16_000
    FRAME_HZ = 50
    FBANK_HOP_LENGTH = 160
    TIME_D = 1

    def __init__(
        self,
        model_name: str = "facebook/w2v-bert-2.0",
        layer: int | None = None,
        device: str | None = None,
        local_files_only: bool = False,
        downsample_factor: int = 0,
        max_length: int | None = None,
        *,
        revision: str | None = None,
        cuda_filterbank: bool = False,
        model_fp32: bool = False,
    ) -> None:
        super().__init__(device=device)
        self.model_name = model_name
        self.layer = layer
        self.local_files_only = local_files_only
        self.downsample_factor = downsample_factor
        self.max_length = max_length
        self.cuda_filterbank = cuda_filterbank
        self.model_fp32 = model_fp32

        if downsample_factor > 1:
            assert self.layer is None, (
                "Cannot have downsampling if layers not preserved. Set `layer` to None or `downsample_factor` to 0."
            )

        from transformers import AutoFeatureExtractor, AutoModel

        self.processor = AutoFeatureExtractor.from_pretrained(
            model_name,
            local_files_only=local_files_only,
            revision=revision,
        )
        self.model = AutoModel.from_pretrained(
            model_name,
            local_files_only=local_files_only,
            revision=revision,
        ).to(self.device)
        self.model.eval()

    @property
    def sample_rate(self) -> int:
        """Required input sample rate fixed by the pretrained model."""
        return self.SAMPLE_RATE

    @property
    def frame_hz(self) -> float:
        """Output rate after 10 ms filterbanks are stacked with stride two."""
        return self.sample_rate / (self.FBANK_HOP_LENGTH * self.processor.stride)

    def encode_file(self, path: PathLike) -> ContentFeatures:
        path = Path(path)
        wav, sr = torchaudio.load(path)

        # Convert to mono if needed.
        if wav.dim() == 2 and wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)

        if wav.dim() != 2:
            raise ValueError(f"Expected waveform of shape (channels, time), got {tuple(wav.shape)}")

        # Convert from (1, time) -> (batch=1, time)
        wav = wav.squeeze(0).unsqueeze(0)

        return self.encode_waveforms(wav, sample_rate=sr)

    # def forward(self, batch: AudioBatch):
    #     self.extract_batch(batch)

    def forward(self, batch: AudioBatch, **kwargs):
        if getattr(batch, "waveforms", None) is None:
            raise RuntimeError(
                f"{self.__class__.__name__} only works with loaded audio for now. Please set `load: true` in your dataset config"
            )
        if not (batch.sample_rates == self.sample_rate).all():
            raise RuntimeError(
                f"""Expected sample rates of input audio to be {self.sample_rate}, but got {batch.sample_rates}. 
                Batch resampling within {self.__class__.__name__} is not currently supported. 
                Please set `target_sr={self.sample_rate}` (with `load=True`) in the dataset section of your 
                config to perform resampling at the dataset level."""
            )

        content = self.encode_waveforms(
            batch.waveforms,
            # .to(self.device)
            batch.lengths,
            # .to(self.device)
            **kwargs,
        )
        return content

    def encode_waveforms(
        self,
        waveforms: torch.Tensor,
        lengths: torch.Tensor | None = None,
        sample_rate: int | None = None,
        max_length: int | None = None,
    ) -> ContentFeatures:
        """
        Args:
            wavs:
                Tensor of shape (batch, time).
            lengths:
                Optional valid waveform lengths in samples, shape (batch,).
            sample_rate:
                Input waveform sample rate. If None, self.sample_rate is assumed.

        Returns:
            ContentFeatures with values of shape (batch, frames, dim).
        """
        if waveforms.ndim != 2:
            raise ValueError(f"Expected waveforms with shape (batch, time), got {tuple(waveforms.shape)}")

        input_sample_rate = sample_rate or self.sample_rate
        if input_sample_rate != self.sample_rate:
            raise ValueError(f"Expected {self.sample_rate} Hz audio, got {input_sample_rate} Hz.")

        batch_size, padded_length = waveforms.shape
        if lengths is None:
            lengths = torch.full(
                (batch_size,),
                padded_length,
                dtype=torch.long,
                device=waveforms.device,
            )
        else:
            lengths = lengths.to(dtype=torch.long)

        if lengths.shape != (batch_size,):
            raise ValueError(f"Expected lengths with shape ({batch_size},), got {tuple(lengths.shape)}")
        if torch.any(lengths <= 0):
            raise ValueError("All waveform lengths must be positive.")
        if torch.any(lengths > padded_length):
            raise ValueError(
                "A waveform length exceeds the padded waveform size: "
                f"maximum length is {padded_length}, got {int(lengths.max())}."
            )

        if self.cuda_filterbank and waveforms.is_cuda:
            from transformers import SeamlessM4TFeatureExtractor

            supported = (
                type(self.processor) is SeamlessM4TFeatureExtractor
                and self.processor.stride == 2
                and self.processor.padding_side == "right"
                and bool(torch.all(lengths >= 560))
            )
        else:
            supported = False
        if supported:
            input_features, attention_mask = _cuda_filterbank(waveforms, lengths.to(waveforms.device), self.processor)
            features = {
                "input_features": input_features.to(self.device),
                "attention_mask": attention_mask.to(self.device),
            }
        else:
            waveforms_list = [waveforms[i, : int(lengths[i])].cpu() for i in range(batch_size)]
            features = self.processor(
                waveforms_list,
                sampling_rate=input_sample_rate,
                return_tensors="pt",
                padding=True,
                return_attention_mask=True,
            ).to(self.device)

        precision = torch.autocast(self.device.type, enabled=False) if self.model_fp32 else nullcontext()
        with precision:
            outputs = self.model(
                **features,
                output_hidden_states=True,
                return_dict=True,
            )

        hidden_states = outputs.hidden_states

        if self.layer is None:
            selected = torch.stack(hidden_states[1:], dim=2)  # (batch, frames, layer, dim)
        else:
            selected = hidden_states[self.layer]  # (batch, frames, dim)
        # The W2V-BERT processor produces feature-frame inputs and an attention
        # mask on the same time axis consumed by the model. These are exact
        # runtime lengths, rather than an estimate from waveform samples.
        attention_mask = features["attention_mask"]
        if attention_mask.shape != selected.shape[:2]:
            raise RuntimeError(
                "W2V-BERT processor and model returned different temporal shapes: "
                f"mask {tuple(attention_mask.shape)}, model {tuple(selected.shape[:2])}."
            )
        output_lengths = attention_mask.sum(1).to(dtype=torch.long, device=selected.device)

        # pad to some fixed length
        effective_max_length = max_length or self.max_length
        if effective_max_length is not None:
            selected = self._pad_or_trim_time(selected, effective_max_length)

        # downsample across layer dimension
        if self.downsample_factor:
            B, T, L, D = selected.shape
            selected = selected.transpose(2, 3)
            selected = selected.reshape(B * T, D, L)

            selected = torch.nn.functional.avg_pool1d(
                selected.reshape(B * T, D, L),
                kernel_size=4,
                stride=4,
            )

            selected = selected.reshape(B, T, D, -1).transpose(2, 3)

        return ContentFeatures(
            values=selected,
            lengths=output_lengths,
            feature_dim=selected.shape[-1],
            representation_type="continuous",
            temporal_granularity="frame",
            backend="transformers",
            model_name=self.model_name,
            layer=self.layer,
            frame_hz=self.frame_hz,
        )
