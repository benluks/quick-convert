"""Sampling policy interface."""

from typing import Protocol

import torch


class SamplingPolicy(Protocol):
    """Construct an index batch sampler from dataset metadata."""

    def build(self, dataset, *, batch_size: int, shuffle: bool, drop_last: bool) -> torch.utils.data.Sampler: ...
