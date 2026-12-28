"""ConvNeXt-Tiny with original checkpoint key layout and a SAR adapter."""
import re

import torch
from torch import nn

from models.modules import DropPath, LayerNorm2d, checkpoint_block


def remap_convnext_key(key, value):
    """Map original, torchvision, or timm ConvNeXt-Tiny state dicts.

    No torchvision ConvNeXt import is needed (it is absent in torchvision 0.8).
    Incompatible variants are rejected by strict shape/key validation downstream.
    """
    if key.startswith("features."):
        parts = key.split(".")
        feature = int(parts[1])
        if feature % 2 == 0:
            return "downsample_layers.{}.{}".format(feature // 2, ".".join(parts[2:])), value
        stage, block = (feature - 1) // 2, parts[2]
        if parts[3] == "layer_scale":
            return "stages.{}.{}.gamma".format(stage, block), value.reshape(-1)
        mapping = {"0": "dwconv", "2": "norm", "3": "pwconv1", "5": "pwconv2"}
        if parts[3] == "block" and parts[4] in mapping:
            return "stages.{}.{}.{}.{}".format(stage, block, mapping[parts[4]], ".".join(parts[5:])), value
    if key.startswith("stem."):
        return "downsample_layers.0." + key[5:], value
    downsample = re.match(r"stages\.(\d+)\.downsample\.(.+)", key)
    if downsample:
        return "downsample_layers.{}.{}".format(*downsample.groups()), value
    block = re.match(r"stages\.(\d+)\.blocks\.(\d+)\.(.+)", key)
    if block:
        stage, number, suffix = block.groups()
        suffix = suffix.replace("conv_dw.", "dwconv.").replace("mlp.fc1.", "pwconv1.").replace("mlp.fc2.", "pwconv2.")
        if suffix.startswith(("pwconv1.", "pwconv2.")) and value.ndim == 4:
            value = value.squeeze(-1).squeeze(-1)
        return "stages.{}.{}.{}".format(stage, number, suffix), value
    return key, value


class ConvNeXtBlock(nn.Module):
    def __init__(self, channels, drop_path):
        super().__init__()
        self.dwconv = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.pwconv1 = nn.Linear(channels, channels * 4)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(channels * 4, channels)
        self.gamma = nn.Parameter(torch.full((channels,), 1e-6))
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        y = self.dwconv(x).permute(0, 2, 3, 1)
        y = self.pwconv2(self.act(self.pwconv1(self.norm(y)))) * self.gamma
        return x + self.drop_path(y.permute(0, 3, 1, 2))


class ConvNeXtTiny(nn.Module):
    channels = (96, 192, 384, 768)
    depths = (3, 3, 9, 3)

    def __init__(self, drop_path_rate=0.1, gradient_checkpointing=True):
        super().__init__()
        self.gradient_checkpointing = gradient_checkpointing
        self.downsample_layers = nn.ModuleList([
            nn.Sequential(nn.Conv2d(3, 96, 4, stride=4), LayerNorm2d(96))])
        for a, b in zip(self.channels[:-1], self.channels[1:]):
            self.downsample_layers.append(nn.Sequential(LayerNorm2d(a), nn.Conv2d(a, b, 2, stride=2)))
        rates = torch.linspace(0, drop_path_rate, sum(self.depths)).tolist()
        self.stages = nn.ModuleList()
        offset = 0
        for channels, depth in zip(self.channels, self.depths):
            self.stages.append(nn.Sequential(*[ConvNeXtBlock(channels, rates[offset + j]) for j in range(depth)]))
            offset += depth
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        features = []
        for downsample, stage in zip(self.downsample_layers, self.stages):
            x = downsample(x)
            for block in stage:
                x = checkpoint_block(block, x) if self.training and self.gradient_checkpointing and x.requires_grad else block(x)
            features.append(x)
        return features


class ConvNeXtSAREncoder(nn.Module):
    channels = ConvNeXtTiny.channels

    def __init__(self, **kwargs):
        super().__init__()
        self.adapter = nn.Sequential(nn.Conv2d(1, 3, 3, padding=1, bias=False), nn.BatchNorm2d(3), nn.GELU())
        self.backbone = ConvNeXtTiny(**kwargs)

    def forward(self, sar):
        # BN remains outside checkpointed regions to avoid duplicate running-stat updates.
        return self.backbone(self.adapter(sar))
