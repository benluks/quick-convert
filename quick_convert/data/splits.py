"""Compatibility alias for :mod:`quick_convert.data.partitioning.splits`."""

import sys

from .partitioning import splits as _implementation


sys.modules[__name__] = _implementation
