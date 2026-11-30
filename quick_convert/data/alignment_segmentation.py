"""Compatibility alias for :mod:`quick_convert.data.segmentation.aligned`."""

import sys

from .segmentation import aligned as _implementation


sys.modules[__name__] = _implementation
