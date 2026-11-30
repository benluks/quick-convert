"""Compatibility alias for :mod:`quick_convert.data.partitioning.cross_validation`."""

import sys

from .partitioning import cross_validation as _implementation


sys.modules[__name__] = _implementation
