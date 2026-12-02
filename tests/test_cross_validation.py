import pytest

from quick_convert.data.cross_validation import assign_folds, fold_indices


def test_grouped_folds_are_disjoint_exhaustive_and_order_independent():
    group_ids = ["a", "b", "a", "c", "d", "c", "e", "f", "a"]
    assignments = assign_folds(group_ids, n_splits=3, seed=17)
    assert assignments == assign_folds(reversed(group_ids), n_splits=3, seed=17)

    held_out_indices = []
    for fold in range(3):
        train, held_out = fold_indices(group_ids, assignments, fold=fold)
        assert sorted(train + held_out) == list(range(len(group_ids)))
        assert {group_ids[index] for index in train}.isdisjoint(group_ids[index] for index in held_out)
        assert len(held_out) == 3
        held_out_indices.extend(held_out)
    assert sorted(held_out_indices) == list(range(len(group_ids)))


def test_rejects_invalid_groups_and_folds():
    with pytest.raises(ValueError, match="distinct groups"):
        assign_folds(["a", "a"], n_splits=2)
    with pytest.raises(ValueError, match="nonempty strings"):
        assign_folds(["a", " "], n_splits=2)
    with pytest.raises(ValueError, match="Missing fold assignment"):
        fold_indices(["a", "b"], {"a": 0}, fold=0)
    with pytest.raises(ValueError, match="both training and held-out"):
        fold_indices(["a", "b"], {"a": 0, "b": 1}, fold=2)


def test_balances_group_vectors_without_splitting_or_mutating_inputs():
    import copy

    import numpy as np

    groups = [f"g{index:02}" for index in range(60)]
    vectors = {
        group: [int(index % 3 == value) * 100 for value in range(3)] + [100, 1] for index, group in enumerate(groups)
    }
    original = copy.deepcopy(vectors)
    weights = [1 / 3, 1 / 3, 1 / 3, 1, 1]
    baseline = assign_folds(groups, n_splits=5, seed=7)
    balanced = assign_folds(groups, n_splits=5, seed=7, balance_vectors=vectors, balance_weights=weights)

    def score(mapping):
        loads = np.array(
            [
                [sum(vectors[group][column] for group in groups if mapping[group] == fold) for column in range(5)]
                for fold in range(5)
            ],
            dtype=float,
        )
        ideal = loads.sum(axis=0) / 5
        return (((loads / ideal - 1) ** 2) * weights).sum()

    assert score(balanced) < score(baseline)
    assert score(balanced) == pytest.approx(0)
    assert vectors == original
    assert balanced == assign_folds(
        reversed(groups),
        n_splits=5,
        seed=7,
        balance_vectors=dict(reversed(list(vectors.items()))),
        balance_weights=weights,
    )
    held_out = []
    for fold in range(5):
        train, val = fold_indices(groups + groups, balanced, fold=fold)
        assert {(groups + groups)[i] for i in train}.isdisjoint((groups + groups)[i] for i in val)
        held_out.extend(val)
    assert sorted(held_out) == list(range(120))


def test_indivisible_tail_and_zero_columns_still_give_nonempty_folds():
    groups = ["large"] * 100 + [f"small{i}" for i in range(4)]
    vectors = {"large": [1000, 1, 0], **{f"small{i}": [0, 1, 0] for i in range(4)}}
    balanced = assign_folds(groups, n_splits=5, balance_vectors=vectors)
    assert set(balanced.values()) == set(range(5))
    assert len(balanced) == 5


@pytest.mark.parametrize(
    "vectors,weights",
    [
        ({"a": [1]}, None),
        ({"a": [1], "b": [-1]}, None),
        ({"a": [1], "b": [float("nan")]}, None),
        ({"a": [], "b": []}, None),
        ({"a": [0], "b": [0]}, None),
        ({"a": [1], "b": [2]}, [1, 2]),
        ({"a": [1], "b": [2]}, [-1]),
        ({"a": [1], "b": [2]}, [0]),
        ({"a": [1], "b": [2]}, [float("inf")]),
    ],
)
def test_invalid_balance_vectors_and_weights(vectors, weights):
    with pytest.raises(ValueError):
        assign_folds(["a", "b"], n_splits=2, balance_vectors=vectors, balance_weights=weights)


def test_weights_require_vectors():
    with pytest.raises(ValueError, match="requires balance_vectors"):
        assign_folds(["a", "b"], n_splits=2, balance_weights=[1])
