"""Compatibility alias for :mod:`quick_convert.data.datasets.manifest`."""

import sys

from .datasets import manifest as _implementation


sys.modules[__name__] = _implementation
