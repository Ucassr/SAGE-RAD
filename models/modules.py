"""Shared operations using only the PyTorch 1.7.1 API."""
import inspect
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class DropPath(nn.Module):
    def __init__(self, probability=0.0):
        super().__init__()
        self.probability = probability

    def forward(self, x):
        if not self.training or self.probability == 0:
            return x
        keep = 1.0 - self.probability
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        return x * (torch.rand(shape, device=x.device, dtype=x.dtype) < keep) / keep


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        # FP32 moments avoid overflow with CUDA AMP on old PyTorch.
        xf = x.float()
        mean = xf.mean(1, keepdim=True)
        var = (xf - mean).pow(2).mean(1, keepdim=True)
        out = (xf - mean) * torch.rsqrt(var + self.eps)
        return (out * self.weight[:, None, None] + self.bias[:, None, None]).to(x.dtype)


def checkpoint_block(function, *args):
    # 1.7 checkpoint does not restore autocast state on recomputation.
    enabled = torch.is_autocast_enabled()

    def run(*values):
        with torch.cuda.amp.autocast(enabled=enabled):
            return function(*values)

    return checkpoint(run, *args, preserve_rng_state=True)


def init_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Conv2d):
        fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
        fan_out /= module.groups
        nn.init.normal_(module.weight, std=math.sqrt(2.0 / fan_out))
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.LayerNorm, nn.GroupNorm)):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


def load_torch_file(path, map_location="cpu"):
    # Explicit trusted-checkpoint behavior also works on recent PyTorch.
    kwargs = {"map_location": map_location}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    return torch.load(str(path), **kwargs)


def load_encoder_weights(module, path, prefixes=(), remap=None):
    """Require every encoder tensor; permit only known classification heads."""
    state = load_torch_file(path)
    for key in ("state_dict", "model"):
        if key in state and isinstance(state[key], dict):
            state = state[key]
            break
    expected = module.state_dict()
    mapped = {}
    unused = []
    for key, value in state.items():
        while key.startswith("module."):
            key = key[7:]
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix):]
                break
        if remap is not None:
            key, value = remap(key, value)
        if key in expected:
            mapped[key] = value
        elif not key.startswith(("head.", "norm.", "norm_pre.", "classifier.", "decode_head.")):
            unused.append(key)
    missing = sorted(set(expected) - set(mapped))
    if missing or unused:
        raise ValueError("Incompatible encoder checkpoint. Missing: {}; unexpected: {}".format(missing, unused))
    module.load_state_dict(mapped, strict=True)
    return {"loaded_tensors": len(mapped), "path": str(path)}
