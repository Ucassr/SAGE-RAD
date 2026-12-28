"""Shared full-scene tiling for evaluation and inference (CPU accumulation)."""
import torch


def tile_starts(length, tile_size, stride):
    if length <= tile_size:
        return [0]
    values = list(range(0, length - tile_size + 1, stride))
    if values[-1] != length - tile_size:
        values.append(length - tile_size)
    return values


@torch.no_grad()
def predict_probabilities(model, rgb, sar, device, tile_size=512, overlap=64,
                          tile_batch_size=1, amp=True):
    """CHW CPU inputs -> averaged building/severity probabilities on CPU.

    Input imagery stays in host RAM. Peak device allocation depends on tile size
    and tile_batch_size. Raised-cosine blending reduces seams, not all edge effects.
    """
    if rgb.ndim != 3 or sar.ndim != 3 or rgb.shape[-2:] != sar.shape[-2:]:
        raise ValueError("Expected aligned CHW inputs")
    if tile_size < 32 or not 0 <= overlap < tile_size or tile_batch_size < 1:
        raise ValueError("Require tile_size >= 32, 0 <= overlap < tile_size, tile_batch_size >= 1")
    if model.training:
        raise ValueError("Call model.eval() before tiled prediction")
    rgb, sar = rgb.cpu(), sar.cpu()
    h, w = rgb.shape[-2:]
    th, tw = min(h, tile_size), min(w, tile_size)
    coords = [(y, x) for y in tile_starts(h, tile_size, tile_size - overlap)
              for x in tile_starts(w, tile_size, tile_size - overlap)]
    wy = torch.hann_window(th, periodic=False).clamp(min=0.01)
    wx = torch.hann_window(tw, periodic=False).clamp(min=0.01)
    window = wy[:, None] * wx[None, :]
    building, damage = torch.zeros(2, h, w), torch.zeros(3, h, w)
    total_weight = torch.zeros(h, w)
    for start in range(0, len(coords), tile_batch_size):
        group = coords[start:start + tile_batch_size]
        optical = torch.stack([rgb[:, y:y + th, x:x + tw] for y, x in group]).to(device)
        radar = torch.stack([sar[:, y:y + th, x:x + tw] for y, x in group]).to(device)
        with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
            outputs = model(optical, radar)
        loc = outputs["building_logits"].float().softmax(1).cpu()
        dmg = outputs["damage_logits"].float().softmax(1).cpu()
        for i, (y, x) in enumerate(group):
            building[:, y:y + th, x:x + tw] += loc[i] * window
            damage[:, y:y + th, x:x + tw] += dmg[i] * window
            total_weight[y:y + th, x:x + tw] += window
    return building / total_weight, damage / total_weight


def gated_prediction(building, damage, threshold=0.5):
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0,1]")
    return torch.where(building[1] >= threshold, damage.argmax(0) + 1,
                       torch.zeros_like(damage[0], dtype=torch.long))
