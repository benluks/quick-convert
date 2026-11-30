"""Compatibility alias for :mod:`quick_convert.data.datasets.recording_index`."""

import sys

from .datasets import recording_index as _implementation


sys.modules[__name__] = _implementation
