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
    policy = AlignmentAwareSegmentation({}, on_infeasible="error")
    with pytest.raises(ValueError, match="No word-boundary partition"):
        policy.boundaries(6, [WordAlignment("word", 0, 6)])


def test_relaxed_partition():
    policy = AlignmentAwareSegmentation({})
    assert policy.boundaries(6.0, [WordAlignment("word", 0, 6)]) == [0.0, 6.0]
    assert policy.relaxed_utterances == 1


@pytest.mark.parametrize("mode, count", [("relax", 1), ("drop", 0)])
def test_violation_records(tmp_path, monkeypatch, mode, count):
    monkeypatch.setattr("quick_convert.data.alignment_segmentation.resolve_durations", lambda *a, **kw: [6.0])
    policy = AlignmentAwareSegmentation({"original": [WordAlignment("word", 0, 6)]}, on_infeasible=mode)
    rows = policy.build([MetadataSample("original", tmp_path / "audio.wav")])
    assert len(rows) == count
    assert policy.discarded_utterances == int(mode == "drop")
    assert policy.violations[0]["duration"] == 6.0
    assert policy.violations[0]["words"] == ["word"]
    assert policy.violations[0]["action"] == ("dropped" if mode == "drop" else "retained")


def test_drop_maximizes_retention(tmp_path, monkeypatch):
    monkeypatch.setattr("quick_convert.data.alignment_segmentation.resolve_durations", lambda *a, **kw: [5.0])
    words = [WordAlignment("long", 0, 3), WordAlignment("short", 3, 5)]
    policy = AlignmentAwareSegmentation(
        {"original": words}, target_duration=1.5, min_duration=0.75, max_duration=2.25, on_infeasible="drop"
    )
    rows = policy.build([MetadataSample("original", tmp_path / "audio.wav")])
    assert [(row.start, row.end) for row in rows] == [(3.0, 5.0)]
    assert policy.violations[0]["duration"] == 3.0


def test_missing_alignment(tmp_path, monkeypatch):
    monkeypatch.setattr("quick_convert.data.alignment_segmentation.resolve_durations", lambda *a, **kw: [2.0])
    rows = [MetadataSample("missing", tmp_path / "audio.wav")]
    with pytest.raises(ValueError, match="Missing alignment for missing"):
        AlignmentAwareSegmentation({}).build(rows)
    policy = AlignmentAwareSegmentation({}, on_missing_alignment="drop")
    assert policy.build(rows) == []
    assert policy.discarded_utterances == 1
    assert policy.violations[0]["violation"] == "missing_alignment"
    assert policy.violations[0]["duration"] == 2.0
    assert policy.violations[0]["violation_seconds"] is None
