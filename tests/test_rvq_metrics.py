import torch

from quick_convert.training.lightning.logging.rvq import code_counts, code_metrics


def test_code_statistics_are_additive():
    codes = torch.tensor([[[0, 1, 3]], [[2, 3, -1]]])
    lengths = torch.tensor([2, 3])
    whole = code_counts(codes, lengths, 2, 4)
    split = sum(code_counts(codes[i : i + 1], lengths[i : i + 1], 2, 4) for i in range(2))
    assert torch.equal(whole, split)
    assert whole.tolist() == [[1, 1, 1, 1], [0, 0, 0, 0]]
    metrics = code_metrics(whole)
    assert metrics["utilization"].tolist() == [1, 0]
    assert metrics["perplexity"].tolist() == [4, 0]
