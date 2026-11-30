"""Compatibility alias for :mod:`quick_convert.data.datasets.base`."""

import sys

from .datasets import base as _implementation


sys.modules[__name__] = _implementation
