"""Multiclass Lovasz-Softmax (Berman et al., CVPR 2018), present classes."""
import torch


def lovasz_gradient(sorted_foreground):
    total = sorted_foreground.sum()
    intersection = total - sorted_foreground.cumsum(0)
    union = total + (1.0 - sorted_foreground).cumsum(0)
    jaccard = 1.0 - intersection / union
    if sorted_foreground.numel() == 1:
        return jaccard
    return torch.cat([jaccard[:1], jaccard[1:] - jaccard[:-1]])


def lovasz_softmax(probabilities, target, valid):
    probabilities = probabilities.float().permute(0, 2, 3, 1)[valid]
    labels = target[valid]
    if labels.numel() == 0:
        return probabilities.sum() * 0.0
    terms = []
    for c in range(probabilities.shape[1]):
        foreground = (labels == c).float()
        if foreground.sum() == 0:
            continue
        errors, order = (foreground - probabilities[:, c]).abs().sort(descending=True)
        terms.append(torch.dot(errors, lovasz_gradient(foreground[order])))
    return torch.stack(terms).mean()
