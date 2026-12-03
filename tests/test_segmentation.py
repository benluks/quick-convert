import pytest
import soundfile as sf
import torch

from quick_convert.data.base_dataset import BaseDataset
from quick_convert.data.segmentation import FixedDurationSegmentation
from quick_convert.data.types import MetadataSample


def test_fixed_segmentation(tmp_path):
    path = tmp_path / "audio.wav"
    sf.write(path, torch.linspace(-0.5, 0.5, 40000).numpy(), 16000)
    row = MetadataSample("original", path, split="train", start=0.25, end=2.5)
    dataset = BaseDataset(rows=[row], load=["audio"], segmentation=FixedDurationSegmentation(1))
    assert [(r.start, r.end) for r in dataset.rows] == [(0.25, 1.25), (1.25, 2.25), (2.25, 2.5)]
    assert [r.utt_id for r in dataset.rows] == [
        "original__000250-001250",
        "original__001250-002250",
        "original__002250-002500",
    ]
    samples = [dataset[i] for i in range(len(dataset))]
    assert [s.waveform.shape[-1] for s in samples] == [16000, 16000, 4000]
    batch = dataset.collate_fn(samples)
    assert batch[0].parent_utt_id == "original"
    assert batch[0].split == "train"
    original = BaseDataset(rows=[row], load=["audio"])[0]
    torch.testing.assert_close(torch.cat([s.waveform for s in samples], dim=-1), original.waveform)
    assert len(FixedDurationSegmentation(1, drop_remainder=True).build([row])) == 2


@pytest.mark.parametrize("duration", [0, -1, float("nan"), float("inf")])
def test_invalid_duration(duration):
    with pytest.raises(ValueError):
        FixedDurationSegmentation(duration)


@pytest.mark.parametrize(
    ("length", "expected"),
    [(6.2, [6.2 / 3] * 3), (0.5, [0.5]), (7.5, [3, 3, 1.5]), (6, [3, 3])],
)
def test_minimum_duration(monkeypatch, tmp_path, length, expected):
    monkeypatch.setattr("quick_convert.data.segmentation.resolve_durations", lambda *a, **kw: [length])
    row = MetadataSample("original", tmp_path / "audio.wav", start=2.0)
    segments = FixedDurationSegmentation(3, min_duration=1).build([row])
    assert [s.end - s.start for s in segments] == pytest.approx(expected)
    assert segments[0].start == 2.0
    assert segments[-1].end == pytest.approx(2.0 + length)
    assert [s.end for s in segments[:-1]] == pytest.approx([s.start for s in segments[1:]])


@pytest.mark.parametrize("minimum", [-1, 4, float("nan"), float("inf")])
def test_invalid_minimum_duration(minimum):
    with pytest.raises(ValueError, match="min_duration"):
        FixedDurationSegmentation(3, min_duration=minimum)
