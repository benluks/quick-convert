import json

import pytest

from quick_convert.data.alignment_segmentation import AlignmentAwareSegmentation
from quick_convert.data.alignments import ManifestAlignmentProvider, WordAlignment
from quick_convert.data.types import MetadataSample


def test_alignment_segmentation(tmp_path, monkeypatch):
    path = tmp_path / "alignments.jsonl"
    words = [{"word": "a", "start": i + 0.1, "end": i + 0.9} for i in range(6)]
    path.write_text(json.dumps({"id": "original", "words": words}))
    provider = ManifestAlignmentProvider(path)
    monkeypatch.setattr("quick_convert.data.alignment_segmentation.resolve_durations", lambda *a, **kw: [6.0])
    rows = AlignmentAwareSegmentation(provider).build([MetadataSample("original", tmp_path / "audio.wav")])
    assert [(row.start, row.end) for row in rows] == [(0, 3), (3, 6)]
    assert all(row.parent_utt_id == "original" for row in rows)


def test_impossible_partition():
    policy = AlignmentAwareSegmentation({}, relax_constraints=False)
    with pytest.raises(ValueError, match="No word-boundary partition"):
        policy.boundaries(6, [WordAlignment("word", 0, 6)])


def test_relaxed_partition():
    policy = AlignmentAwareSegmentation({})
    assert policy.boundaries(6.0, [WordAlignment("word", 0, 6)]) == [0.0, 6.0]
    assert policy.relaxed_utterances == 1
