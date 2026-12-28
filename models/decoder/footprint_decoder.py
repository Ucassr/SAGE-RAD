"""FPN decoder with differentiable footprint gating for severity features."""
from torch import nn
from torch.nn import functional as F


def conv_block(channels):
    return nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                         nn.GroupNorm(8, channels), nn.GELU())


class FootprintDecoder(nn.Module):
    def __init__(self, in_channels=(64, 128, 320, 512), channels=128, dropout=0.1):
        super().__init__()
        if channels < 8 or channels % 8:
            raise ValueError("decoder channels must be a positive multiple of 8")
        self.lateral = nn.ModuleList([nn.Conv2d(c, channels, 1) for c in in_channels])
        self.smooth = nn.ModuleList([conv_block(channels) for _ in in_channels])
        self.refine = conv_block(channels)
        self.building_head = nn.Sequential(nn.Dropout2d(dropout), nn.Conv2d(channels, 2, 1))
        self.damage_head = nn.Sequential(conv_block(channels), nn.Dropout2d(dropout), nn.Conv2d(channels, 3, 1))

    def forward(self, features, output_size):
        pyramid = [layer(x) for layer, x in zip(self.lateral, features)]
        for i in range(2, -1, -1):
            pyramid[i] = pyramid[i] + F.interpolate(pyramid[i + 1], size=pyramid[i].shape[-2:], mode="bilinear", align_corners=False)
        size = pyramid[0].shape[-2:]
        merged = None
        for smooth, x in zip(self.smooth, pyramid):
            x = F.interpolate(smooth(x), size=size, mode="bilinear", align_corners=False)
            merged = x if merged is None else merged + x
        merged = self.refine(merged / len(pyramid))
        building = self.building_head(merged)
        gate = building.float().softmax(1)[:, 1:2].to(merged.dtype)
        damage = self.damage_head(merged * gate)
        return {"building_logits": F.interpolate(building, size=output_size, mode="bilinear", align_corners=False),
                "damage_logits": F.interpolate(damage, size=output_size, mode="bilinear", align_corners=False)}
