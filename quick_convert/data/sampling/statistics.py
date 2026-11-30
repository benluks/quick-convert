"""Batching statistics."""


def batching_statistics(lengths, batches):
    """Measure padding and attention cost without loading any samples."""
    valid = padded = attention = count = steps = 0
    for batch in batches:
        if not batch:
            continue
        values = [lengths[i] for i in batch]
        valid += sum(values)
        padded += len(values) * max(values)
        attention += len(values) * max(values) ** 2
        count += len(values)
        steps += 1
    return dict(
        examples=count,
        batches=steps,
        valid_volume=valid,
        padded_volume=padded,
        attention_cost=attention,
        padding_fraction=1 - valid / padded if padded else 0.0,
    )
