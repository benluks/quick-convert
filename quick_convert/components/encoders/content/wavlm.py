from __future__ import annotations

import math
from os import PathLike
from pathlib import Path
from threading import get_ident

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from quick_convert.components.encoders.content._wavlm_checkpoint import load_microsoft_wavlm_large
from quick_convert.components.encoders.content.base import ContentEncoder, ContentFeatures
from quick_convert.data.types import AudioBatch
from quick_convert.utils.audio import load_audio


class WavLMContentEncoder(ContentEncoder):
    FEATURE_DIM = 1024
    N_LAYERS = 24
    TIME_D = 1

    def __init__(
        self,
        model_name: str = "microsoft/wavlm-large",
        sample_rate: int = 16000,
        layer: int | None = None,
        device: str | None = None,
        local_files_only: bool = False,
        downsample_factor: int = 0,
        max_length: int | None = None,
        do_normalize: bool = False,
        use_original_checkpoint: bool = False,
        apply_final_layer_norm: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(device=device)

        self.use_original_checkpoint = use_original_checkpoint
        self.apply_final_layer_norm = apply_final_layer_norm
        self.model_name = model_name
        self._sample_rate = sample_rate
        self.layer = layer
        self.local_files_only = local_files_only
        self.downsample_factor = downsample_factor
        self.max_length = max_length

        if downsample_factor > 1 and layer is not None:
            raise ValueError("Layer-dimension downsampling requires all layers to be preserved. Set `layer=None`.")

        if use_original_checkpoint and (model_name != "microsoft/wavlm-large" or sample_rate != 16000):
            raise ValueError("The original checkpoint requires microsoft/wavlm-large at 16000 Hz.")

        from transformers import AutoFeatureExtractor, AutoModel

        self.processor = AutoFeatureExtractor.from_pretrained(
            model_name, local_files_only=local_files_only, do_normalize=do_normalize
        )
        if use_original_checkpoint:
            from transformers import AutoConfig

            config = AutoConfig.from_pretrained(model_name, local_files_only=local_files_only)
            model = AutoModel.from_config(config, **kwargs)
            load_microsoft_wavlm_large(model, local_files_only=local_files_only)
        else:
            model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only, **kwargs)
        if not apply_final_layer_norm and (
            not getattr(model.config, "do_stable_layer_norm", False) or layer != model.config.num_hidden_layers
        ):
            raise ValueError(
                "Disabling WavLM's final layer norm requires selecting the final layer of a pre-norm model."
            )
        self.model = model.to(self.device)
        self.model.eval()

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def frame_hz(self) -> float:
        return self.sample_rate / math.prod(self.model.config.conv_stride)

    def encode_file(self, path: PathLike) -> ContentFeatures:
        path = Path(path)
        waveform, sample_rate = load_audio(path, target_sr=self.sample_rate, mono=True, device="cpu")

        # if waveform.ndim == 2 and waveform.shape[0] > 1:
        #     waveform = waveform.mean(dim=0, keepdim=True)

        # if waveform.ndim != 2:
        #     raise ValueError(f"Expected waveform with shape (channels, time), got {tuple(waveform.shape)}")

        lengths = torch.tensor(
            [waveform.shape[-1]],
            dtype=torch.long,
            device=waveform.device,
        )

        return self.encode_waveforms(
            waveform,
            lengths=lengths,
            sample_rate=sample_rate,
        )

    def forward(self, batch: AudioBatch, **kwargs) -> ContentFeatures:
        if getattr(batch, "waveforms", None) is None:
            raise RuntimeError(
                f"{self.__class__.__name__} only works with loaded audio for "
                "now. Please set `load: true` in your dataset config."
            )

        if not (batch.sample_rates == self.sample_rate).all():
            raise RuntimeError(
                f"Expected input audio at {self.sample_rate} Hz, but got "
                f"{batch.sample_rates}. Batch resampling within "
                f"{self.__class__.__name__} is not currently supported. "
                f"Set `target_sr={self.sample_rate}` with `load=True` in the "
                "dataset config."
            )

        return self.encode_waveforms(
            batch.waveforms,
            lengths=batch.lengths,
            sample_rate=self.sample_rate,
            **kwargs,
        )

    def encode_waveforms(
        self,
        waveforms: torch.Tensor,
        lengths: torch.Tensor | None = None,
        sample_rate: int | None = None,
        max_length: int | None = None,
    ) -> ContentFeatures:
        """
        Encode a padded batch of waveforms with WavLM.

        Args:
            waveforms:
                Tensor with shape (batch, samples).
            lengths:
                Valid waveform lengths in samples, with shape (batch,).
                When omitted, every waveform is assumed to use the full padded
                length.
            sample_rate:
                Input sample rate. Must match ``self.sample_rate``.
            max_length:
                Optional fixed output length in WavLM frames.

        Returns:
            ContentFeatures whose values have shape:

            - ``(batch, frames, hidden_dim)`` when ``layer`` is an integer.
            - ``(batch, frames, layers, hidden_dim)`` when ``layer=None``.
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
                f"maximum length is {padded_length}, got "
                f"{int(lengths.max())}."
            )

        waveform_list = [
            waveform[:length].detach().cpu().numpy()
            for waveform, length in zip(waveforms, lengths.tolist(), strict=True)
        ]
        if self.use_original_checkpoint:
            # kNN-VC extracts each utterance independently, without batch padding.
            selected = pad_sequence(
                [self._encode_inputs([waveform], input_sample_rate)[0] for waveform in waveform_list],
                batch_first=True,
            )
        else:
            selected = self._encode_inputs(waveform_list, input_sample_rate)
        return self._finish_features(selected, self.output_lengths(lengths).to(selected.device), max_length)

    def _encode_inputs(self, waveform_list, input_sample_rate):
        inputs = self.processor(
            waveform_list,
            sampling_rate=input_sample_rate,
            return_tensors="pt",
            padding=True,
            return_attention_mask=not self.use_original_checkpoint,
        ).to(self.device)

        if not self.apply_final_layer_norm:
            # The stable encoder applies this norm after the final transformer block.
            # Capture its input without changing model parameters or checkpoint keys.
            before_norm = []
            caller = get_ident()

            def capture(_module, args):
                if get_ident() == caller:
                    before_norm.append(args[0])

            with self.model.encoder.layer_norm.register_forward_pre_hook(capture):
                self.model(**inputs, return_dict=True)
            return before_norm[0]

        outputs = self.model(
            **inputs,
            output_hidden_states=True,
            return_dict=True,
        )

        hidden_states = outputs.hidden_states
        if hidden_states is None:
            raise RuntimeError("WavLM did not return hidden states.")

        if self.layer is None:
            # hidden_states[0] is the projected convolutional representation.
            # hidden_states[1:] are the outputs of transformer layers 1..N.
            selected = torch.stack(
                hidden_states[1:],
                dim=2,
            )
        else:
            try:
                selected = hidden_states[self.layer]
            except IndexError as error:
                raise ValueError(
                    f"Invalid layer {self.layer}; WavLM returned "
                    f"{len(hidden_states)} hidden states. Valid non-negative "
                    f"indices are 0 through {len(hidden_states) - 1}."
                ) from error

        return selected

    def _finish_features(self, selected, output_lengths, max_length):
        effective_max_length = max_length or self.max_length
        if effective_max_length is not None:
            selected = self._pad_or_trim_time(
                selected,
                effective_max_length,
            )
            output_lengths = output_lengths.clamp_max(effective_max_length)

        if self.downsample_factor > 1:
            selected = self._downsample_layers(
                selected,
                self.downsample_factor,
            )

        model_name = f"{self.model_name}:original" if self.use_original_checkpoint else self.model_name
        if not self.apply_final_layer_norm:
            model_name += ":pre-final-norm"
        return ContentFeatures(
            values=selected,
            lengths=output_lengths,
            feature_dim=selected.shape[-1],
            representation_type="continuous",
            temporal_granularity="frame",
            backend="transformers",
            model_name=model_name,
            layer=self.layer,
            frame_hz=self.frame_hz,
        )

    def output_lengths(
        self,
        input_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Calculate exact WavLM convolutional frontend output lengths.

        This follows the Conv1d output-size calculation used by WavLM's
        feature extractor:

            floor((length - kernel_size) / stride) + 1
        """
        output_lengths = input_lengths.clone()

        for kernel_size, stride in zip(
            self.model.config.conv_kernel,
            self.model.config.conv_stride,
            strict=True,
        ):
            output_lengths = (
                torch.div(
                    output_lengths - kernel_size,
                    stride,
                    rounding_mode="floor",
                )
                + 1
            )

        return output_lengths.clamp_min(0)

    @staticmethod
    def _downsample_layers(
        values: torch.Tensor,
        factor: int,
    ) -> torch.Tensor:
        """
        Average-pool across the layer dimension.

        Args:
            values:
                Tensor with shape (batch, frames, layers, hidden_dim).
            factor:
                Pooling kernel size and stride.
        """
        if values.ndim != 4:
            raise ValueError(
                "Layer downsampling expects values with shape "
                "(batch, frames, layers, hidden_dim), but got "
                f"{tuple(values.shape)}."
            )

        batch_size, frames, layers, hidden_dim = values.shape

        if factor > layers:
            raise ValueError(f"Downsample factor {factor} exceeds the number of layers ({layers}).")

        values = values.permute(0, 1, 3, 2)
        values = values.reshape(
            batch_size * frames,
            hidden_dim,
            layers,
        )

        values = F.avg_pool1d(
            values,
            kernel_size=factor,
            stride=factor,
        )

        pooled_layers = values.shape[-1]

        values = values.reshape(
            batch_size,
            frames,
            hidden_dim,
            pooled_layers,
        )

        return values.permute(0, 1, 3, 2)


if __name__ == "__main__":
    # import torch

    wavlm = WavLMContentEncoder()
    wavlm.encode_file("/Users/ben/librispeech/LibriSpeech/test-other/1688/142285/1688-142285-0004.flac")
