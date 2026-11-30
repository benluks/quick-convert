"""Compatibility alias for :mod:`quick_convert.data.datasets.indexing`."""

import sys

from .datasets import indexing as _implementation


sys.modules[__name__] = _implementation
