"""Fixed-duration segmentation."""

import math
from dataclasses import replace

from ..types import MetadataSample
from .base import segment_id


class FixedDurationSegmentation:
    """Partition source intervals into non-overlapping duration-limited segments."""

    def __init__(
        self,
        duration: float,
        drop_remainder: bool = False,
        duration_cache: str | None = None,
        min_duration: float = 0.0,
    ):
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("duration must be finite and positive.")
        if not math.isfinite(min_duration) or not 0 <= min_duration <= duration:
            raise ValueError("min_duration must be finite and between zero and duration.")
        self.min_duration = min_duration
        self.duration = duration
        self.drop_remainder = drop_remainder
        self.duration_cache = duration_cache

    def cache_identity(self):
        return {
            "version": 2,
            "duration": self.duration,
            "min_duration": self.min_duration,
            "drop_remainder": self.drop_remainder,
        }

    def build(self, rows: list[MetadataSample]) -> list[MetadataSample]:
        if any(list(row.resources) for row in rows):
            raise ValueError("Segmentation of existing resources requires explicit resource slicing.")
        from . import resolve_durations

        lengths = resolve_durations(rows, cache_path=self.duration_cache)
        segments = []
        for row, length in zip(rows, lengths, strict=True):
            start = row.start or 0.0
            count = math.ceil(length / self.duration)
            # Redistribute a short tail across the preceding segments. If the
            # constraints cannot both hold, preserve audio and the upper bound.
            redistribute = (
                not self.drop_remainder and count > 1 and length - (count - 1) * self.duration < self.min_duration
            )
            step = length / count if redistribute else self.duration
            for index in range(count):
                left = index * step
                right = min((index + 1) * step, length)
                if right - left <= 1e-9:
                    continue
                if self.drop_remainder and right - left < self.duration - 1e-9:
                    continue
                segments.append(
                    replace(
                        row,
                        utt_id=segment_id(row.utt_id, start + left, start + right),
                        start=start + left,
                        end=start + right,
                        parent_utt_id=row.parent_utt_id or row.utt_id,
                    )
                )
        if len({row.utt_id for row in segments}) != len(segments):
            raise ValueError("Segmentation produced duplicate utterance IDs.")
        return segments
