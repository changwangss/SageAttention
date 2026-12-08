"""Value-guided token grouping for noncausal SageAttention3."""

import torch
import torch.nn.functional as F


TILE_SIZE = 128


def _value_order(values):
    """Return a stable permutation from four batched Lloyd assignment passes."""
    heads, tokens, features = values.shape
    clusters = max(1, tokens // (4 * TILE_SIZE))
    if clusters == 1:
        return torch.arange(tokens, device=values.device).expand(heads, -1)

    initial = (torch.arange(clusters, device=values.device) * tokens + tokens // 2) // clusters
    centroids = values[:, initial, :]
    fp32_values = values.float()

    for iteration in range(4):
        # The squared norm of each value is common to all candidate centroids.
        similarities = torch.bmm(values, centroids.transpose(1, 2)).float()
        similarities.mul_(2).sub_(centroids.float().square().sum(-1).unsqueeze(1))
        labels = similarities.argmax(dim=-1)
        del similarities
        order = labels.argsort(dim=-1, stable=True)

        if iteration < 3:
            counts = torch.zeros((heads, clusters), dtype=torch.int64, device=values.device)
            counts.scatter_add_(1, labels, torch.ones_like(labels))
            sorted_values = fp32_values.gather(1, order.unsqueeze(-1).expand(-1, -1, features))
            sums = torch.segment_reduce(sorted_values, "sum", lengths=counts, axis=1, unsafe=True)
            nonempty = counts.unsqueeze(-1)
            centroids = torch.where(nonempty > 0, sums / nonempty.clamp_min(1), centroids).to(values.dtype)

    return order


def smooth_values(key, value, *, reorder=True):
    """Permute K and V together, then return centered V and means for each PV tile."""
    batches, heads, tokens, features = value.shape
    if reorder:
        order = _value_order(value.reshape(-1, tokens, features))
        indices = order.reshape(batches, heads, tokens, 1).expand(-1, -1, -1, features)
        key = key.gather(-2, indices)
        value = value.gather(-2, indices)
    ordered_values = value.float()

    padding = (-tokens) % TILE_SIZE
    blocks = F.pad(ordered_values, (0, 0, 0, padding)).reshape(batches, heads, -1, TILE_SIZE, features)
    counts = TILE_SIZE
    if padding:
        counts = (tokens - TILE_SIZE * torch.arange(blocks.shape[2], device=value.device)).clamp(max=TILE_SIZE)
        counts = counts.reshape(1, 1, -1, 1)
    means = blocks.sum(dim=-2) / counts
    residuals = (blocks - means.unsqueeze(-2)).reshape(batches, heads, -1, features)
    return key, residuals[:, :, :tokens, :].to(value.dtype).contiguous(), means.contiguous()
