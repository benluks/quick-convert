"""Persistent, metadata-only segmentation cache."""

import json
import logging
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

from quick_convert.provenance import execution_metadata, fingerprint

from ..durations import resolve_durations

logger = logging.getLogger(__name__)


class CachedSegmentation:
    """Cache boundaries, rebinding them to current source rows on every build.

    Audio identity is recording ID and resolved duration, not file content.
    Policies must explicitly describe their cache identity and version.
    """

    def __init__(self, policy, cache_dir):
        self.policy = policy
        self.cache_dir = Path(cache_dir)
        self.violations = []
        self.relaxed_utterances = 0
        self.discarded_utterances = 0

    def build(self, rows):
        if any(list(row.resources) for row in rows):
            raise ValueError("Cached segmentation requires rows without resources.")
        sources = {row.utt_id: row for row in rows}
        if len(sources) != len(rows):
            raise ValueError("Cached segmentation requires unique source IDs.")
        if any(row.parent_utt_id is not None for row in rows):
            raise ValueError("Cached segmentation requires original source rows.")
        durations = resolve_durations(rows, cache_path=getattr(self.policy, "duration_cache", None))
        cls = type(self.policy)
        identity = {
            "schema_version": 1,
            "policy_type": f"{cls.__module__}.{cls.__qualname__}",
            "policy": self.policy.cache_identity(),
            "sources": [
                [row.utt_id, row.start, row.end, duration]
                for row, duration in zip(rows, durations, strict=True)
            ],
        }
        key = fingerprint(identity)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            logger.info("Segmentation cache hit: %s", path)
            payload = json.loads(path.read_text())
            if fingerprint(payload["identity"]) != key:
                raise ValueError(f"Segmentation cache identity mismatch: {path}")
        else:
            logger.info("Segmentation cache miss: %s (%d recordings)", path, len(rows))
            segments = self.policy.build(rows)
            payload = {
                "identity": identity,
                "provenance": {"execution": execution_metadata()},
                "segments": [
                    [segment.parent_utt_id, segment.utt_id, segment.start, segment.end]
                    for segment in segments
                ],
                "statistics": {
                    "recordings": len(rows),
                    "segments": len(segments),
                    "retained_audio_seconds": sum(segment.end - segment.start for segment in segments),
                    "violations": getattr(self.policy, "violations", []),
                    "relaxed_utterances": getattr(self.policy, "relaxed_utterances", 0),
                    "discarded_utterances": getattr(self.policy, "discarded_utterances", 0),
                },
            }
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", dir=self.cache_dir, delete=False) as handle:
                json.dump(payload, handle, allow_nan=False)
                temporary = Path(handle.name)
            temporary.replace(path)
        stats = payload["statistics"]
        self.violations = [
            {**violation, "path": str(sources[violation["parent_utt_id"]].path)}
            for violation in stats["violations"]
        ]
        self.relaxed_utterances = stats["relaxed_utterances"]
        self.discarded_utterances = stats["discarded_utterances"]
        logger.info("Segmentation: %d segments, %.2f seconds", stats["segments"], stats["retained_audio_seconds"])
        return [
            replace(sources[parent], utt_id=utt_id, start=start, end=end, parent_utt_id=parent)
            for parent, utt_id, start, end in payload["segments"]
        ]
