"""Partition utterances at word boundaries without dropping audio."""

import math
from dataclasses import replace

from ..durations import resolve_durations
from .alignments import AlignmentProvider


class AlignmentAwareSegmentation:
    def __init__(
        self,
        alignment_provider: AlignmentProvider,
        target_duration: float = 3.0,
        min_duration: float = 1.0,
        max_duration: float = 4.5,
        pause_weight: float = 0.1,
        duration_cache: str | None = None,
        relax_constraints: bool = True,
    ):
        if not all(math.isfinite(x) for x in (min_duration, target_duration, max_duration, pause_weight)):
            raise ValueError("Segmentation parameters must be finite.")
        if not 0 < min_duration <= target_duration <= max_duration or pause_weight < 0:
            raise ValueError("Invalid segmentation constraints.")
        self.alignment_provider = alignment_provider
        self.target_duration = target_duration
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.pause_weight = pause_weight
        self.duration_cache = duration_cache
        self.relax_constraints = relax_constraints
        self.relaxed_utterances = 0

    def boundaries(self, length, words):
        """Find the minimum-cost feasible partition using inter-word gaps."""
        cuts = [0.0]
        pauses = [0.0]
        previous = 0.0
        for word in words:
            if word.start < previous - 1e-6 or word.end > length + 0.02:
                raise ValueError("Alignment is overlapping, unordered or outside audio.")
            if previous > 0:
                cut = min(length, (previous + word.start) / 2)
                if cuts[-1] < cut < length:
                    cuts.append(cut)
                    pauses.append(max(0.0, word.start - previous))
            previous = word.end
        cuts.append(length)
        pauses.append(0.0)
        if length <= self.min_duration:
            return cuts[:1] + cuts[-1:]
        parents = self._partition(cuts, pauses, relaxed=False)
        if parents[-1] == -1:
            if not self.relax_constraints:
                raise ValueError("No word-boundary partition satisfies duration constraints.")
            parents = self._partition(cuts, pauses, relaxed=True)
            self.relaxed_utterances += 1
        result = []
        j = len(cuts) - 1
        while j >= 0:
            result.append(cuts[j])
            j = parents[j]
        return result[::-1]

    def _partition(self, cuts, pauses, *, relaxed):
        costs = [0.0] + [math.inf] * (len(cuts) - 1)
        parents = [-1] * len(cuts)
        for j in range(1, len(cuts)):
            for i in range(j - 1, -1, -1):
                duration = cuts[j] - cuts[i]
                if not relaxed:
                    if duration > self.max_duration + 1e-9:
                        break
                    if duration < self.min_duration - 1e-9:
                        continue
                violation = max(self.min_duration - duration, duration - self.max_duration, 0.0)
                cost = costs[i] + (duration / self.target_duration - 1) ** 2
                cost += 100 * (violation / self.target_duration) ** 2
                cost -= self.pause_weight * min(pauses[j], 1.0)
                if cost < costs[j]:
                    costs[j], parents[j] = cost, i
        return parents

    def build(self, rows):
        if any(row.start is not None or row.end is not None or list(row.resources) for row in rows):
            raise ValueError("Alignment segmentation requires original rows without resources.")
        self.relaxed_utterances = 0
        lengths = resolve_durations(rows, cache_path=self.duration_cache)
        segments = []
        for row, length in zip(rows, lengths, strict=True):
            try:
                cuts = self.boundaries(length, self.alignment_provider[row.utt_id])
            except (KeyError, ValueError) as exc:
                raise ValueError(f"Cannot segment {row.utt_id}: {exc}") from exc
            for left, right in zip(cuts[:-1], cuts[1:], strict=True):
                segments.append(
                    replace(
                        row,
                        utt_id=f"{row.utt_id}__align_{left.hex()}_{right.hex()}",
                        start=left,
                        end=right,
                        parent_utt_id=row.utt_id,
                    )
                )
        return segments
