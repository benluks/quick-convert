"""Duration-aware batch sampling."""

import torch


class LengthAwareBatchSampler(torch.utils.data.Sampler):
    """Pool-sort shuffled training indices or globally sort deterministic batches."""

    def __init__(
        self,
        lengths,
        batch_size,
        *,
        max_batch_cost=None,
        max_batch_seconds=None,
        max_batch_attention_cost=None,
        pool_size=1024,
        cost_power=1,
        shuffle=True,
        drop_last=False,
        seed=0,
    ):
        import math

        self.lengths = tuple(float(x) for x in lengths)
        if any(not math.isfinite(x) or x <= 0 for x in self.lengths):
            raise ValueError("Lengths must be finite and positive.")
        if batch_size < 1 or pool_size < 1 or (shuffle and pool_size < batch_size) or cost_power not in (1, 2):
            raise ValueError(
                "Require positive batch/pool sizes, pool_size >= batch_size when shuffling, and cost_power in (1, 2)."
            )
        budgets = {1: max_batch_seconds, 2: max_batch_attention_cost}
        if max_batch_cost is not None:
            if budgets[cost_power] is not None:
                raise ValueError("Duplicate budget for the same cost power.")
            budgets[cost_power] = max_batch_cost
        self.budgets = {power: budget for power, budget in budgets.items() if budget is not None}
        for power, budget in self.budgets.items():
            if not math.isfinite(budget) or budget <= 0:
                raise ValueError("Batch cost must be finite and positive.")
            if any(x**power > budget for x in self.lengths):
                raise ValueError("An individual sample exceeds the batch cost budget.")
        if self.budgets and drop_last:
            raise ValueError("drop_last is ambiguous with dynamic batching.")
        self.batch_size = batch_size
        self.max_batch_cost = max_batch_cost
        self.pool_size = pool_size
        self.cost_power = cost_power
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0
        self._cached_epoch = None
        self._cached_batches = ()

    @property
    def sampler(self):
        """Expose the epoch-aware sampler through the BatchSampler protocol."""
        return self

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _build_batches(self):
        rng = torch.Generator().manual_seed(self.seed + self.epoch)
        if self.shuffle:
            indices = torch.randperm(len(self.lengths), generator=rng).tolist()
            ordered = []
            for start in range(0, len(indices), self.pool_size):
                ordered.extend(sorted(indices[start : start + self.pool_size], key=self.lengths.__getitem__))
        else:
            ordered = sorted(range(len(self.lengths)), key=self.lengths.__getitem__)
        batches = []
        batch = []
        longest = 0.0
        for idx in ordered:
            length = self.lengths[idx]
            exceeds_budget = any(
                (len(batch) + 1) * max(longest, length) ** power > budget for power, budget in self.budgets.items()
            )
            if batch and (len(batch) == self.batch_size or exceeds_budget):
                batches.append(batch)
                batch = []
                longest = 0.0
            batch.append(idx)
            longest = max(longest, length)
        if batch and (not self.drop_last or len(batch) == self.batch_size):
            batches.append(batch)
        if self.shuffle:
            batches = [batches[i] for i in torch.randperm(len(batches), generator=rng).tolist()]
        return batches

    def _batches(self):
        epoch = self.epoch if self.shuffle else 0
        if self._cached_epoch != epoch:
            self._cached_batches = tuple(tuple(batch) for batch in self._build_batches())
            self._cached_epoch = epoch
        return self._cached_batches

    def __iter__(self):
        return (list(batch) for batch in self._batches())

    def __len__(self):
        return len(self._batches())


class LengthAwareSampling:
    """Configure duration-based batching independently of the dataset loader."""

    def __init__(
        self,
        pool_size: int = 1024,
        max_batch_seconds: float | None = None,
        max_batch_cost: float | None = None,
        cost_power: int = 1,
        duration_cache: str | None = None,
        seed: int = 0,
        max_batch_attention_cost: float | None = None,
    ):
        self.duration_cache = duration_cache
        self.options = dict(
            pool_size=pool_size,
            max_batch_cost=max_batch_cost,
            max_batch_seconds=max_batch_seconds,
            max_batch_attention_cost=max_batch_attention_cost,
            cost_power=cost_power,
            seed=seed,
        )

    def build(self, dataset, *, batch_size: int, shuffle: bool, drop_last: bool) -> LengthAwareBatchSampler:
        from ..durations import resolve_durations

        if dataset.max_length is not None:
            raise ValueError("Length-aware sampling requires variable-length collation.")
        return LengthAwareBatchSampler(
            resolve_durations(dataset.rows, cache_path=self.duration_cache),
            batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            **self.options,
        )
