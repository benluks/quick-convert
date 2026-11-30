"""Compare segmentation and batching without decoding waveforms."""

import json
from pathlib import Path

from quick_convert.data.base_dataset import BaseDataset
from quick_convert.data.durations import resolve_durations
from quick_convert.data.segmentation import FixedDurationSegmentation

from .batching import BatchingBenchmarkPipeline, cost_percentiles


class SegmentationBenchmarkPipeline:
    def __init__(self, dataset, strategies, durations=(), seeds=(0,), duration_cache=None, output=None, policies=None):
        self.dataset = dataset
        self.strategies = strategies
        self.durations = durations
        self.seeds = seeds
        self.duration_cache = duration_cache
        self.output = output
        self.policies = policies or {}

    def run(self):
        reports = {}
        policies = {"original": None}
        for duration in self.durations:
            policies[f"{duration:g}s"] = FixedDurationSegmentation(duration, duration_cache=self.duration_cache)
        for name, policy in self.policies.items():
            if name in policies:
                raise ValueError(f"Duplicate segmentation strategy: {name}")
            policies[name] = policy
        for name, policy in policies.items():
            print(f"\nSegmentation: {name}")
            dataset = self.dataset
            if policy is not None:
                if dataset.resource_providers or dataset.max_length is not None:
                    raise ValueError("Segmentation benchmark requires variable-length audio without providers.")
                dataset = BaseDataset(
                    rows=dataset.rows,
                    segmentation=policy,
                )
            report = BatchingBenchmarkPipeline(
                dataset, self.strategies, seeds=self.seeds, duration_cache=self.duration_cache
            ).run()
            lengths = sorted(resolve_durations(dataset.rows, cache_path=self.duration_cache))
            report["segment_duration_seconds"] = cost_percentiles(lengths)
            for percentile in (0, 1, 5, 10):
                index = max(0, (len(lengths) * percentile + 99) // 100 - 1)
                if lengths:
                    report["segment_duration_seconds"][f"p{percentile}"] = lengths[index]
            if hasattr(policy, "violations"):
                violations = policy.violations
                original_seconds = reports["original"]["duration_seconds"]
                stats = {
                    "on_infeasible": policy.on_infeasible,
                    "on_missing_alignment": policy.on_missing_alignment,
                    "relaxed_utterances": policy.relaxed_utterances,
                    "relaxed_fraction": policy.relaxed_utterances / len(self.dataset.rows),
                    "discarded_utterances": policy.discarded_utterances,
                    "largest_violation_seconds": max(
                        (v["violation_seconds"] for v in violations if v["violation_seconds"] is not None),
                        default=0.0,
                    ),
                    "violating_audio_seconds": sum(v["duration"] for v in violations),
                    "discarded_audio_seconds": sum(v["duration"] for v in violations if v["action"] == "dropped"),
                }
                stats["retention_without_violations"] = 1 - stats["violating_audio_seconds"] / original_seconds
                for kind in ("below_minimum", "above_maximum", "missing_alignment"):
                    durations = sorted(v["duration"] for v in violations if v["violation"] == kind)
                    stats[kind] = {
                        "count": len(durations),
                        "audio_seconds": sum(durations),
                        "duration_seconds": (
                            {
                                **cost_percentiles(durations),
                                "min": durations[0],
                                "mean": sum(durations) / len(durations),
                            }
                            if durations
                            else {}
                        ),
                    }
                if policy.on_infeasible in ("relax", "drop") or policy.on_missing_alignment == "drop":
                    output = Path(self.output or "outputs/benchmarks/segmentation/report.json")
                    manifest = output.with_name(f"{output.stem}.{name}.violations.jsonl")
                    manifest.parent.mkdir(parents=True, exist_ok=True)
                    with manifest.open("w") as handle:
                        for violation in violations:
                            handle.write(json.dumps(violation) + "\n")
                    stats["manifest"] = str(manifest)
                report["alignment_constraints"] = stats
            baseline = reports.get("original", report)
            report["audio_retained_fraction"] = report["duration_seconds"] / baseline["duration_seconds"]
            report["intrinsic_attention_ratio"] = (
                report["intrinsic_attention_cost"] / baseline["intrinsic_attention_cost"]
            )
            reports[name] = report
        print(f"{'Segmentation':>14} {'Examples':>10} {'Retained':>10} {'Intrinsic attention':>20}")
        for name, report in reports.items():
            print(
                f"{name:>14} {report['examples']:10} {report['audio_retained_fraction']:10.2%} "
                f"{report['intrinsic_attention_ratio']:20.2%}"
            )
        if self.output is not None:
            path = Path(self.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(reports, indent=2) + "\n")
        return reports
