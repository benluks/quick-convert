"""Explicit waveform-to-mel contracts shared by decoders and their targets."""

from dataclasses import dataclass

import torch
import torchaudio


@dataclass(frozen=True)
class MelSpectrogramConfig:
    """Matcha-compatible log magnitude mel specification (Slaney scale/norm)."""

    sample_rate: int
    n_fft: int
    hop_size: int
    win_size: int
    num_mels: int
    fmin: float
    fmax: float | None
    center: bool = False

    def __post_init__(self):
        if min(self.sample_rate, self.n_fft, self.hop_size, self.win_size, self.num_mels) <= 0:
            raise ValueError("Mel dimensions and sample rate must be positive.")
        if not self.hop_size <= self.n_fft or not self.win_size <= self.n_fft:
            raise ValueError("Mel hop and window must not exceed n_fft.")
        if not 0 <= self.fmin < (self.fmax if self.fmax is not None else self.sample_rate / 2) <= self.sample_rate / 2:
            raise ValueError("Mel frequency limits must lie within the Nyquist range.")
        if self.center:
            raise ValueError("Matcha mel extraction requires center=False.")

    def output_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        pad = (self.n_fft - self.hop_size) // 2
        return torch.div(lengths + 2 * pad - self.n_fft, self.hop_size, rounding_mode="floor") + 1

    def extract(self, waveforms: torch.Tensor, lengths: torch.Tensor, sample_rate: int):
        """Extract batched mels and return valid frame lengths."""
        if sample_rate <= 0:
            raise ValueError("Input sample rate must be positive.")
        if waveforms.ndim != 2 or lengths.shape != (waveforms.shape[0],):
            raise ValueError("Expected waveforms (B, T) and lengths (B,).")
        if torch.any(lengths <= 0) or torch.any(lengths > waveforms.shape[1]):
            raise ValueError("Waveform lengths must be positive and within the padded tensor.")
        window = torch.hann_window(self.win_size, device=waveforms.device)
        basis = (
            torchaudio.functional.melscale_fbanks(
                self.n_fft // 2 + 1,
                self.fmin,
                self.fmax if self.fmax is not None else self.sample_rate / 2,
                self.num_mels,
                self.sample_rate,
                norm="slaney",
                mel_scale="slaney",
            )
            .to(waveforms.device)
            .transpose(0, 1)
        )
        input_lengths = lengths.to(device=waveforms.device, dtype=torch.long)
        waveforms = waveforms[:, : int(input_lengths.max())].float()
        if sample_rate != self.sample_rate:
            time = torch.arange(waveforms.shape[-1], device=waveforms.device)
            waveforms = waveforms.masked_fill(time >= input_lengths[:, None], 0)
            waveforms = torchaudio.functional.resample(waveforms, sample_rate, self.sample_rate)
            input_lengths = (input_lengths * self.sample_rate + sample_rate - 1) // sample_rate

        pad = (self.n_fft - self.hop_size) // 2
        mel_lengths = self.output_lengths(input_lengths)
        if torch.any((input_lengths <= pad) | (mel_lengths <= 0)):
            raise ValueError("Waveform is too short for the configured reflect-padded mel extraction.")

        # Reflect around each valid endpoint before taking the batched STFT.
        time = torch.arange(-pad, waveforms.shape[-1] + pad, device=waveforms.device)
        endpoints = input_lengths[:, None]
        indices = torch.where(time < endpoints, time.abs(), 2 * (endpoints - 1) - time)
        padded = waveforms.gather(1, indices.clamp_min(0))
        spectrum = torch.stft(
            padded,
            self.n_fft,
            self.hop_size,
            self.win_size,
            window,
            center=False,
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        magnitude = (spectrum.real.square() + spectrum.imag.square() + 1e-9).sqrt()
        mels = (basis @ magnitude).clamp_min(1e-5).log()
        frames = torch.arange(mels.shape[-1], device=mels.device)
        return mels.masked_fill(frames >= mel_lengths[:, None, None], 0), mel_lengths.to(lengths.device)
