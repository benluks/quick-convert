from dataclasses import replace

import numpy as np
import soundfile as sf

from quick_convert.data.segmentation import CachedSegmentation, FixedDurationSegmentation
from quick_convert.data.types import MetadataSample


def test_cache_rebinds_and_invalidates(tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"
    sf.write(audio, np.zeros(16000), 16000)
    row = MetadataSample("a", audio, split="train")
    policy = FixedDurationSegmentation(0.5)
    cached = CachedSegmentation(policy, tmp_path / "cache")
    expected = cached.build([row])
    assert len(expected) == 2
    relocated = tmp_path / "relocated.wav"
    audio.rename(relocated)
    moved = replace(row, path=relocated, split="validation")

    def unexpected(_):
        raise AssertionError("Cache hit must not rebuild")

    monkeypatch.setattr(policy, "build", unexpected)
    assert cached.build([moved]) == [replace(s, path=relocated, split="validation") for s in expected]
    other = CachedSegmentation(FixedDurationSegmentation(0.25), tmp_path / "cache")
    assert len(other.build([moved])) == 4
    assert len(list((tmp_path / "cache").glob("*.json"))) == 2
