"""Storage-independent word alignments."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from quick_convert.provenance import fingerprint


@dataclass(frozen=True)
class WordAlignment:
    word: str
    start: float
    end: float

    def __post_init__(self):
        if not (math.isfinite(self.start) and math.isfinite(self.end) and 0 <= self.start < self.end):
            raise ValueError("Invalid word alignment interval.")


class AlignmentProvider(Protocol):
    def __getitem__(self, utt_id: str) -> tuple[WordAlignment, ...]: ...


class ManifestAlignmentProvider:
    """Read JSONL rows or Parquet files containing nested word intervals.

    Only alignment columns are read from Parquet; audio is never decoded.
    """

    def __init__(
        self, paths, id_field="id", words_field="words", word_field="word", start_field="start", end_field="end"
    ):
        if isinstance(paths, (str, Path)):
            paths = [paths]
        self.index = {}
        for path in map(Path, paths):
            if path.suffix == ".parquet":
                import pyarrow.parquet as pq

                rows = (
                    row
                    for batch in pq.ParquetFile(path).iter_batches(columns=[id_field, words_field])
                    for row in batch.to_pylist()
                )
            else:
                rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
            for row in rows:
                key = str(row[id_field])
                if key in self.index:
                    raise ValueError(f"Duplicate alignment ID: {key}")
                self.index[key] = tuple(
                    WordAlignment(str(w[word_field]), float(w[start_field]), float(w[end_field]))
                    for w in row[words_field]
                )

    def cache_identity(self):
        return fingerprint(
            {key: [[word.word, word.start, word.end] for word in words] for key, words in self.index.items()}
        )

    def __getitem__(self, utt_id):
        return self.index[utt_id]
