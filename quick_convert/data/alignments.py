"""Compatibility alias for :mod:`quick_convert.data.segmentation.alignments`."""

import sys

from .segmentation import alignments as _implementation


sys.modules[__name__] = _implementation
