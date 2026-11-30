"""Compatibility alias for :mod:`quick_convert.data.sampling.bucketed`."""

import sys

from .sampling import bucketed as _implementation


sys.modules[__name__] = _implementation
