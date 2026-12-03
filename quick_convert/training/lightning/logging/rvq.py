"""Additive code assignment statistics."""

import torch

from quick_convert.utils.masking import make_padding_mask


def code_counts(codes, lengths, n_codebooks, codebook_size):
    valid = make_padding_mask(lengths, max_length=codes.shape[-1])
    counts = torch.zeros(n_codebooks, codebook_size, dtype=torch.long, device=codes.device)
    for index in range(codes.shape[1]):
        values = codes[:, index][valid]
        counts[index] = torch.bincount(values[values >= 0], minlength=codebook_size)
    return counts


def code_metrics(counts):
    probabilities = counts.double() / counts.sum(-1, keepdim=True).clamp_min(1)
    return {
        "utilization": (counts > 0).float().mean(-1),
        "perplexity": (-(probabilities * probabilities.clamp_min(1e-30).log()).sum(-1)).exp()
        * (counts.sum(-1) > 0),
        "max_usage": probabilities.max(-1).values,
    }
