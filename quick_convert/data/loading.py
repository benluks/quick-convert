"""Compatibility alias for :mod:`quick_convert.data.datasets.loading`."""

import sys

from .datasets import loading as _implementation


sys.modules[__name__] = _implementation
