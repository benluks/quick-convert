"""Partition utterances at word boundaries with configurable duration constraints."""

import math
from dataclasses import replace

from ..durations import resolve_durations
from .alignments import AlignmentProvider
from .base import segment_id


class AlignmentAwareSegmentation:
    def __init__(
        self,
        alignment_provider: AlignmentProvider,
        target_duration: float = 3.0,
        min_duration: float = 1.0,
        max_duration: float = 4.5,
        pause_weight: float = 0.1,
        duration_cache: str | None = None,
        on_infeasible: str = "relax",
        on_missing_alignment: str = "error",
        gap_step: float | None = 0.1,
        flexible_gap_min: float = 0.3,
        gap_optimization: str = "continuous",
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
        if on_infeasible not in ("error", "relax", "drop"):
            raise ValueError("Invalid on_infeasible policy.")
        self.on_infeasible = on_infeasible
        if on_missing_alignment not in ("error", "drop"):
            raise ValueError("Invalid on_missing_alignment policy.")
        self.on_missing_alignment = on_missing_alignment
        if gap_step is not None and (not math.isfinite(gap_step) or gap_step <= 0):
            raise ValueError("gap_step must be positive and finite or None.")
        if not math.isfinite(flexible_gap_min) or flexible_gap_min < 0:
            raise ValueError("flexible_gap_min must be nonnegative and finite.")
        if gap_optimization not in ("grid", "continuous"):
            raise ValueError("Invalid gap_optimization.")
        self.gap_optimization = gap_optimization
        self.gap_step = gap_step
        self.flexible_gap_min = flexible_gap_min
        self.violations = []
        self.discarded_utterances = 0
        self.relaxed_utterances = 0

    def cache_identity(self):
        return {
            "version": 2,
            "alignment": self.alignment_provider.cache_identity(),
            "target_duration": self.target_duration,
            "min_duration": self.min_duration,
            "max_duration": self.max_duration,
            "pause_weight": self.pause_weight,
            "on_infeasible": self.on_infeasible,
            "on_missing_alignment": self.on_missing_alignment,
            "gap_step": self.gap_step,
            "flexible_gap_min": self.flexible_gap_min,
            "gap_optimization": self.gap_optimization,
        }

    def boundaries(self, length, words):
        """Find a grid partition, optionally refining cuts within selected gaps.

        Continuous mode minimizes duration error without the grid pause reward.
        Refinement is local, not a guarantee of a globally optimal partition.
        """
        cuts = [0.0]
        pauses = [0.0]
        intervals = [(0.0, 0.0)]

        def add_gap(left, right, *, edge=False):
            gap = right - left
            if self.gap_step is not None and gap >= self.flexible_gap_min:
                count = max(1, math.ceil(gap / self.gap_step))
                candidates = [left + gap * i / count for i in range(count + 1)]
                candidates.append((left + right) / 2)
            elif not edge:
                candidates = [(left + right) / 2]
            else:
                candidates = []
            for cut in sorted(set(candidates)):
                if cuts[-1] < cut < length:
                    cuts.append(cut)
                    pauses.append(max(0.0, gap))
                    intervals.append(
                        (left, right) if self.gap_step is not None and gap >= self.flexible_gap_min else (cut, cut)
                    )

        previous = 0.0
        for word in words:
            if word.start < previous - 1e-6 or word.end > length + 0.02:
                raise ValueError("Alignment is overlapping, unordered or outside audio.")
            add_gap(previous, min(length, word.start), edge=previous == 0)
            previous = word.end
        add_gap(previous, length, edge=True)
        cuts.append(length)
        pauses.append(0.0)
        intervals.append((length, length))
        parents = self._partition(cuts, pauses, relaxed=False)
        if parents[-1] == -1:
            if self.on_infeasible == "error":
                raise ValueError("No word-boundary partition satisfies duration constraints.")
            parents = self._partition(cuts, pauses, relaxed=True)
            self.relaxed_utterances += 1
        result = []
        selected = []
        j = len(cuts) - 1
        while j >= 0:
            result.append(cuts[j])
            selected.append(intervals[j])
            j = parents[j]
        result.reverse()
        if self.gap_step is not None and self.gap_optimization == "continuous":
            if all(
                self.min_duration - 1e-9 <= b - a <= self.max_duration + 1e-9
                for a, b in zip(result[:-1], result[1:], strict=True)
            ):
                self._refine_boundaries(result, selected[::-1])
        return result

    def _refine_boundaries(self, cuts, intervals):
        """Minimize squared duration error within the selected continuous gaps."""
        for _ in range(200):
            change = 0.0
            for i in range(1, len(cuts) - 1):
                left, right = intervals[i]
                left = max(left, cuts[i - 1] + self.min_duration, cuts[i + 1] - self.max_duration)
                right = min(right, cuts[i - 1] + self.max_duration, cuts[i + 1] - self.min_duration)
                if left > right:
                    continue
                cut = min(right, max(left, (cuts[i - 1] + cuts[i + 1]) / 2))
                change = max(change, abs(cut - cuts[i]))
                cuts[i] = cut
            if change < 1e-8:
                break

    def _partition(self, cuts, pauses, *, relaxed):
        costs = [(0.0, 0.0)] + [(math.inf, math.inf)] * (len(cuts) - 1)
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
                dropping = relaxed and self.on_infeasible == "drop" and violation > 1e-9
                lost = costs[i][0] + (duration if dropping else 0.0)
                cost = costs[i][1] + (duration / self.target_duration - 1) ** 2
                cost += 100 * (violation / self.target_duration) ** 2
                if self.gap_optimization == "grid":
                    cost -= self.pause_weight * min(pauses[j], 1.0)
                cost = (lost, cost)
                if cost < costs[j]:
                    costs[j], parents[j] = cost, i
        return parents

    def build(self, rows):
        if any(row.start is not None or row.end is not None or list(row.resources) for row in rows):
            raise ValueError("Alignment segmentation requires original rows without resources.")
        self.relaxed_utterances = 0
        self.violations = []
        self.discarded_utterances = 0
        lengths = resolve_durations(rows, cache_path=self.duration_cache)
        segments = []
        for row, length in zip(rows, lengths, strict=True):
            try:
                words = tuple(self.alignment_provider[row.utt_id])
            except KeyError as exc:
                if self.on_missing_alignment == "error":
                    raise ValueError(f"Missing alignment for {row.utt_id}") from exc
                self.violations.append(
                    {
                        "parent_utt_id": row.utt_id,
                        "path": str(row.path),
                        "start": 0.0,
                        "end": float(length),
                        "duration": float(length),
                        "violation": "missing_alignment",
                        "violation_seconds": None,
                        "action": "dropped",
                        "words": None,
                    }
                )
                self.discarded_utterances += 1
                continue
            try:
                cuts = self.boundaries(float(length), words)
            except ValueError as exc:
                raise ValueError(f"Cannot segment {row.utt_id}: {exc}") from exc
            retained = 0
            for left, right in zip(cuts[:-1], cuts[1:], strict=True):
                duration = right - left
                violation = max(self.min_duration - duration, duration - self.max_duration, 0.0)
                if violation > 1e-9:
                    dropped = self.on_infeasible == "drop"
                    self.violations.append(
                        {
                            "parent_utt_id": row.utt_id,
                            "path": str(row.path),
                            "start": left,
                            "end": right,
                            "duration": duration,
                            "violation": "below_minimum" if duration < self.min_duration else "above_maximum",
                            "violation_seconds": violation,
                            "action": "dropped" if dropped else "retained",
                            "words": [word.word for word in words if word.start < right and word.end > left],
                        }
                    )
                    if dropped:
                        continue
                retained += 1
                segments.append(
                    replace(
                        row,
                        utt_id=segment_id(row.utt_id, left, right),
                        start=left,
                        end=right,
                        parent_utt_id=row.utt_id,
                    )
                )
            self.discarded_utterances += int(retained == 0)
        if len({row.utt_id for row in segments}) != len(segments):
            raise ValueError("Segmentation produced duplicate utterance IDs.")
        return segments
