"""Segmentation policies."""

from ..durations import resolve_durations as resolve_durations
from .base import SegmentationPolicy as SegmentationPolicy
from .cached import CachedSegmentation as CachedSegmentation
from .fixed import FixedDurationSegmentation as FixedDurationSegmentation
