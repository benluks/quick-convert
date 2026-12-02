"""S3Tokenizer-specific mel preprocessing."""

import torch


def s3_log_mel(waveforms, *, backend, n_mels=128):
    return backend.log_mel_spectrogram(waveforms, n_mels=n_mels)


def batched_s3_log_mel(waveforms: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the S3Tokenizer V3 frontend in FP32, with reflection and clipping per clip."""
    from s3tokenizer.utils import _mel_filters

    device = waveforms.device
    n_fft, hop = 400, 160
    pad = n_fft // 2
    waveforms = waveforms[:, : int(lengths.max())]
    with torch.autocast(device.type, enabled=False):
        time = torch.arange(-pad, waveforms.shape[-1] + pad, device=device)
        ends = lengths[:, None]
        indices = torch.where(time < ends, time.abs(), 2 * (ends - 1) - time)
        signal = waveforms.float().gather(1, indices.clamp_min(0))
        window = torch.hann_window(n_fft, dtype=torch.float32, device="cpu").to(device)
        spectrum = torch.stft(signal, n_fft, hop, window=window, center=False, return_complex=True)
        magnitudes = spectrum[..., :-1].abs().square()
        log_mel = (_mel_filters(device, 128) @ magnitudes).clamp_min(1e-10).log10()
        mel_lengths = lengths // hop
        valid = torch.arange(log_mel.shape[-1], device=device) < mel_lengths[:, None, None]
        peak = log_mel.masked_fill(~valid, -torch.inf).amax((1, 2), keepdim=True)
        mels = (torch.maximum(log_mel, peak - 8.0) + 4.0) / 4.0
        return mels.masked_fill(~valid, 0), mel_lengths
