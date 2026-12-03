"""Group-disjoint fold assignment and selection for indexed datasets."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from random import Random
from typing import TYPE_CHECKING, Literal


if TYPE_CHECKING:
    from ..types import MetadataSample


def assign_folds(
    group_ids: Iterable[str],
    *,
    n_splits: int,
    seed: int = 0,
    balance_vectors: Mapping[str, Sequence[float]] | None = None,
    balance_weights: Sequence[float] | None = None,
) -> dict[str, int]:
    """Assign whole groups to zero-based folds, balancing the number of items.

    Supply one nonempty group ID per item. Larger groups are placed first in
    the fold with the fewest items. The seed breaks ties between groups of
    equal size, independently of input order. The returned mapping can be
    reused across dataset views or serialized as JSON.

    With ``balance_vectors``, assign whole groups to minimize weighted squared
    relative deviations of additive vector totals from their per-fold ideals.
    Include item/frame/group counts as vector columns if they should be balanced.
    Zero-total/zero-weight columns are ignored. Seeded greedy placement followed
    by bounded moves/swaps is heuristic; indivisible groups can prevent equality.
    The result never has a worse objective than the count-based initialization.
    Every fold remains nonempty. Inputs are not mutated.
    """
    group_sizes = Counter(group_ids)
    if any(not isinstance(group_id, str) or not group_id.strip() for group_id in group_sizes):
        raise ValueError("Group IDs must be nonempty strings.")
    if not 2 <= n_splits <= len(group_sizes):
        raise ValueError("n_splits must be between 2 and the number of distinct groups.")

    groups = sorted(group_sizes)
    Random(seed).shuffle(groups)
    groups.sort(key=group_sizes.__getitem__, reverse=True)

    fold_sizes = [0] * n_splits
    assignments = {}
    for group_id in groups:
        fold = min(range(n_splits), key=fold_sizes.__getitem__)
        assignments[group_id] = fold
        fold_sizes[fold] += group_sizes[group_id]
    if balance_vectors is not None:
        return _balance_vectors(group_sizes, assignments, balance_vectors, balance_weights, n_splits, seed)
    if balance_weights is not None:
        raise ValueError("balance_weights requires balance_vectors.")
    return assignments


def _balance_vectors(group_sizes, baseline, vectors, weights, n_splits, seed):
    import numpy as np

    groups = sorted(group_sizes)
    if set(vectors) != set(groups):
        raise ValueError("balance_vectors must contain exactly the input groups.")
    matrix = np.asarray([vectors[group] for group in groups], dtype=np.float64)
    if matrix.ndim != 2 or not matrix.shape[1] or not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("Balance vectors must be equal-length nonempty finite nonnegative vectors.")
    weights = np.ones(matrix.shape[1]) if weights is None else np.asarray(weights, dtype=np.float64)
    if weights.shape != (matrix.shape[1],) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Balance weights must be finite nonnegative and match the vector dimension.")
    totals = matrix.sum(axis=0)
    if not np.isfinite(totals).all() or not np.isfinite(weights.sum()):
        raise ValueError("Balance totals and total weight must be finite.")
    active = (totals > 0) & (weights > 0)
    if not active.any():
        raise ValueError("At least one weighted vector column must have positive mass.")
    weights = weights[active] / weights[active].sum()
    ideal = np.sqrt(weights)
    matrix = matrix[:, active] / totals[active] * n_splits * ideal
    rng = Random(seed)
    order = list(range(len(groups)))
    rng.shuffle(order)
    order.sort(key=lambda index: float((matrix[index] ** 2).sum()), reverse=True)
    folds = list(range(n_splits))
    rng.shuffle(folds)

    def loads_for(assignment):
        loads = np.zeros((n_splits, matrix.shape[1]))
        np.add.at(loads, assignment, matrix)
        return loads

    def cost(loads):
        return float(((loads - ideal) ** 2).sum())

    assignment = np.zeros(len(groups), dtype=int)
    loads = np.zeros((n_splits, matrix.shape[1]))
    counts = np.zeros(n_splits, dtype=int)
    for index in order:
        candidates = [fold for fold in folds if counts[fold] == 0] or folds
        fold = min(candidates, key=lambda fold: float((2 * loads[fold] * matrix[index] + matrix[index] ** 2).sum()))
        assignment[index] = fold
        loads[fold] += matrix[index]
        counts[fold] += 1
    initial = np.array([baseline[group] for group in groups])
    initial_loads = loads_for(initial)
    if cost(initial_loads) < cost(loads):
        assignment, loads = initial.copy(), initial_loads
        counts = np.bincount(assignment, minlength=n_splits)

    # Fixed effort: five coordinate passes, at most 32 swap candidates per group.
    for _ in range(5):
        improved = False
        rng.shuffle(order)
        for index in order:
            source = assignment[index]
            vector = matrix[index]
            if counts[source] > 1:
                removal = ((loads[source] - vector - ideal) ** 2 - (loads[source] - ideal) ** 2).sum()
                deltas = removal + ((loads + vector - ideal) ** 2 - (loads - ideal) ** 2).sum(axis=1)
                deltas[source] = np.inf
                destination = min(folds, key=lambda fold: deltas[fold])
                if deltas[destination] < -1e-12:
                    loads[source] -= vector
                    loads[destination] += vector
                    counts[source] -= 1
                    counts[destination] += 1
                    assignment[index] = source = destination
                    improved = True
            candidates = rng.sample(range(len(groups)), min(32, len(groups)))
            destinations = assignment[candidates]
            difference = matrix[candidates] - vector
            deltas = ((loads[source] + difference - ideal) ** 2 - (loads[source] - ideal) ** 2).sum(axis=1) + (
                (loads[destinations] - difference - ideal) ** 2 - (loads[destinations] - ideal) ** 2
            ).sum(axis=1)
            deltas[destinations == source] = np.inf
            chosen = int(np.argmin(deltas))
            if deltas[chosen] < -1e-12:
                other = candidates[chosen]
                destination = assignment[other]
                loads[source] += difference[chosen]
                loads[destination] -= difference[chosen]
                assignment[index], assignment[other] = destination, source
                improved = True
        if not improved:
            break
    return {group: int(fold) for group, fold in zip(groups, assignment, strict=True)}


def fold_indices(group_ids: Iterable[str], assignments: Mapping[str, int], *, fold: int) -> tuple[list[int], list[int]]:
    """Return training and held-out indices in the order of the input items."""
    train, held_out = [], []
    for index, group_id in enumerate(group_ids):
        if group_id not in assignments:
            raise ValueError(f"Missing fold assignment for group {group_id!r}.")
        indices = held_out if assignments[group_id] == fold else train
        indices.append(index)
    if not train or not held_out:
        raise ValueError(f"Fold {fold} must have both training and held-out items.")
    return train, held_out


def select_fold_rows(
    rows: Iterable[MetadataSample],
    *,
    group_resource: str,
    n_splits: int,
    fold: int,
    partition: Literal["train", "held_out"],
    seed: int = 0,
    balance_vectors: Mapping[str, Sequence[float]] | None = None,
    balance_weights: Sequence[float] | None = None,
) -> list[MetadataSample]:
    """Select a partition of the full metadata index before loading audio.

    Use the same full index, group resource, split count and seed for both
    partitions. The resource must contain a materialized string group ID.
    """
    if partition not in ("train", "held_out"):
        raise ValueError("partition must be 'train' or 'held_out'.")

    rows = list(rows)
    group_ids = []
    for row in rows:
        if group_resource not in row.resources.keys():
            raise ValueError(f"Missing group resource {group_resource!r} on row {row.utt_id!r}.")
        group_ids.append(row.resources[group_resource].value)
    assignments = assign_folds(
        group_ids, n_splits=n_splits, seed=seed, balance_vectors=balance_vectors, balance_weights=balance_weights
    )
    train, held_out = fold_indices(group_ids, assignments, fold=fold)
    indices = train if partition == "train" else held_out
    return [rows[index] for index in indices]
