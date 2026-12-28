"""Bounded spatial cross-attention: aligned windows cap the quadratic term."""
import torch
from torch import nn
from torch.nn import functional as F

from models.modules import LayerNorm2d


class BSAttention(nn.Module):
    """RGB queries attend to SAR keys/values in matching W x W windows.

    Attention storage is O(B * H * W * heads * window_size**2), not
    O(B * (H * W)**2). Padded keys are masked before softmax.
    """
    def __init__(self, rgb_channels, sar_channels, heads=4, window_size=8, gamma_init=0.1):
        super().__init__()
        if rgb_channels % heads or window_size < 1:
            raise ValueError("Channels must divide heads; window_size must be positive")
        self.heads = heads
        self.window_size = window_size
        self.scale = (rgb_channels // heads) ** -0.5
        self.rgb_norm = LayerNorm2d(rgb_channels)
        self.sar_norm = LayerNorm2d(sar_channels)
        self.q = nn.Conv2d(rgb_channels, rgb_channels, 1)
        self.kv = nn.Conv2d(sar_channels, 2 * rgb_channels, 1)
        self.proj = nn.Conv2d(rgb_channels, rgb_channels, 1)
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))

    def _windows(self, x):
        b, c, h, w = x.shape
        s = self.window_size
        return x.reshape(b, c, h // s, s, w // s, s).permute(0, 2, 4, 3, 5, 1).reshape(-1, s * s, c)

    def forward(self, rgb, sar):
        if rgb.shape[0] != sar.shape[0] or rgb.shape[-2:] != sar.shape[-2:]:
            raise ValueError("Fusion features must be spatially aligned")
        b, c, h, w = rgb.shape
        s = self.window_size
        pad = (0, (-w) % s, 0, (-h) % s)
        hp, wp = h + pad[3], w + pad[1]
        q = self._windows(F.pad(self.q(self.rgb_norm(rgb)), pad))
        kv = self._windows(F.pad(self.kv(self.sar_norm(sar)), pad))
        q = q.reshape(-1, s * s, self.heads, c // self.heads).transpose(1, 2)
        kv = kv.reshape(-1, s * s, 2, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        scores = (q * self.scale) @ kv[0].transpose(-1, -2)
        if pad[1] or pad[3]:
            valid = self._windows(F.pad(rgb.new_ones((b, 1, h, w)), pad)).squeeze(-1).bool()
            scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
        weights = scores.float().softmax(-1).to(q.dtype)
        out = (weights @ kv[1]).transpose(1, 2).reshape(b, hp // s, wp // s, s, s, c)
        out = out.permute(0, 5, 1, 3, 2, 4).reshape(b, c, hp, wp)[:, :, :h, :w]
        return rgb + self.gamma * self.proj(out)
