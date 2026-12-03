"""Deterministic qualitative validation example selection."""

from quick_convert.data.durations import resolve_durations


def representative_indices(rows, count):
    """Choose evenly spaced duration quantiles, breaking ties by utterance ID."""
    if count <= 0 or not rows:
        return []
    durations = resolve_durations(rows)
    ordered = sorted(range(len(rows)), key=lambda i: (durations[i], rows[i].utt_id))
    count = min(count, len(ordered))
    return [ordered[(2 * i + 1) * len(ordered) // (2 * count)] for i in range(count)]
