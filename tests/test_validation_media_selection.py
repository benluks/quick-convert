from types import SimpleNamespace

from quick_convert.training.lightning.logging import selection


def test_representative_indices(monkeypatch):
    rows = [SimpleNamespace(utt_id=str(i)) for i in range(6)]
    monkeypatch.setattr(selection, "resolve_durations", lambda rows: [6, 1, 5, 2, 4, 3])
    assert selection.representative_indices(rows, 3) == [3, 4, 0]
    assert selection.representative_indices(rows, 0) == []
    assert selection.representative_indices(rows, 20) == [1, 3, 5, 4, 2, 0]
