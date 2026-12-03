import pytest
import torch

from quick_convert.components.encoders.content.s3tokenizer import S3TokenizerContentEncoder


def test_s3_ternary_factors_match_fsq_rounding():
    values = torch.tensor([[[-1.0, -0.6, -0.49, 0.0, 0.49, 0.6, 0.99, 1.0]]])

    factors = S3TokenizerContentEncoder._ternary_factors(values)

    assert factors.dtype == torch.int64
    assert factors.tolist() == [[[-1, -1, 0, 0, 0, 1, 1, 1]]]


def test_s3_ternary_packing_matches_base_three_codebook():
    factors = torch.tensor(
        [
            [[-1] * 8],
            [[0] * 8],
            [[1] * 8],
        ],
        dtype=torch.int64,
    )

    tokens = S3TokenizerContentEncoder._pack_ternary(factors)

    assert tokens.tolist() == [[0], [3280], [6560]]


def test_s3_declares_continuous_and_discrete_representations():
    assert S3TokenizerContentEncoder.REPRESENTATIONS == (
        "encoder",
        "pre_tanh",
        "post_tanh",
        "ternary",
        "tokens",
    )
    assert S3TokenizerContentEncoder.N_LAYERS == 12
    assert S3TokenizerContentEncoder.FEATURE_DIM == 1280
    assert S3TokenizerContentEncoder.BOTTLENECK_DIM == 8


@pytest.mark.parametrize("valid_lengths", [(24000, 24000), (24021, 12959)])
def test_batched_s3_mels_match_serial_fp32(valid_lengths):
    backend = pytest.importorskip("s3tokenizer")
    from quick_convert.components.features.mel.s3tokenizer import batched_s3_log_mel

    generator = torch.Generator().manual_seed(7)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    waveforms = torch.randn(2, max(valid_lengths) + 381, generator=generator).to(device)
    lengths = torch.tensor(valid_lengths, device=device)
    with torch.autocast(device, dtype=torch.bfloat16):
        actual, actual_lengths = batched_s3_log_mel(waveforms, lengths)

    expected = [backend.log_mel_spectrogram(row[:length]) for row, length in zip(waveforms, valid_lengths, strict=True)]
    assert actual.dtype == torch.float32
    assert actual_lengths.tolist() == [mel.shape[-1] for mel in expected]
    for mel, expected_mel in zip(actual, expected, strict=True):
        frames = expected_mel.shape[-1]
        torch.testing.assert_close(mel[:, :frames], expected_mel, rtol=0, atol=1e-6)
        assert not mel[:, frames:].count_nonzero()
