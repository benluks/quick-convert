"""Segmentation policy interface."""

from typing import Protocol

from ..types import MetadataSample


class SegmentationPolicy(Protocol):
    def build(self, rows: list[MetadataSample]) -> list[MetadataSample]: ...
