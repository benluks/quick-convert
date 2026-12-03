"""Segmentation policy interface."""

from typing import Protocol

from ..types import MetadataSample


class SegmentationPolicy(Protocol):
    def build(self, rows: list[MetadataSample]) -> list[MetadataSample]: ...


def segment_id(utt_id: str, start: float, end: float) -> str:
    """Format recording-relative boundaries in milliseconds without changing them."""
    return f"{utt_id}__{round(start * 1000):06d}-{round(end * 1000):06d}"
