"""SAGE-RAD: Spatial-Aware Gated Encoder for Radar-Assisted Damage Assessment."""
import torch
from torch import nn
from torch.nn import functional as F

from models.encoders.convnext_sar_encoder import ConvNeXtSAREncoder, ConvNeXtTiny, remap_convnext_key
from models.fusion.bs_attention import BSAttention
from models.decoder.footprint_decoder import FootprintDecoder
from models.modules import checkpoint_block, load_encoder_weights


class SAGERAD(nn.Module):
    def __init__(self, decoder_channels=256, window_size=8, attention_heads=4,
                 gamma_init=0.1, drop_path_rate=0.1, dropout=0.1,
                 gradient_checkpointing=True, rgb_encoder="convnext"):
        super().__init__()
        self.gradient_checkpointing = gradient_checkpointing
        kwargs = dict(drop_path_rate=drop_path_rate, gradient_checkpointing=gradient_checkpointing)
        if rgb_encoder != "convnext":
            raise ValueError("rgb_encoder must be 'convnext'")
        self.rgb_encoder = ConvNeXtTiny(**kwargs)
        self.sar_encoder = ConvNeXtSAREncoder(**kwargs)
        self.fusion = nn.ModuleList([BSAttention(a, b, attention_heads, window_size, gamma_init)
                                    for a, b in zip(self.rgb_encoder.channels, self.sar_encoder.channels)])
        self.decoder = FootprintDecoder(self.rgb_encoder.channels, decoder_channels, dropout)

    def load_pretrained(self, rgb_path=None, sar_path=None):
        report = {}
        if rgb_path:
            report["rgb"] = load_encoder_weights(
                self.rgb_encoder, rgb_path, ("backbone.", "rgb_encoder."),
                remap_convnext_key)
        if sar_path:
            report["sar"] = load_encoder_weights(self.sar_encoder.backbone, sar_path,
                                                 ("backbone.", "sar_encoder.backbone."), remap_convnext_key)
        return report

    def forward(self, rgb, sar):
        if rgb.ndim != 4 or sar.ndim != 4 or rgb.shape[1] != 3 or sar.shape[1] != 1:
            raise ValueError("Expected RGB [B,3,H,W] and SAR [B,1,H,W]")
        if rgb.shape[0] != sar.shape[0] or rgb.shape[-2:] != sar.shape[-2:]:
            raise ValueError("RGB and SAR must have the same batch and spatial dimensions")
        h, w = rgb.shape[-2:]
        if min(h, w) < 1:
            raise ValueError("Empty spatial dimensions")
        pad = (0, (-w) % 32, 0, (-h) % 32)
        rgb, sar = F.pad(rgb, pad, mode="replicate"), F.pad(sar, pad, mode="replicate")
        rgb_features, sar_features = self.rgb_encoder(rgb), self.sar_encoder(sar)
        fused = []
        for layer, optical, radar in zip(self.fusion, rgb_features, sar_features):
            if self.training and self.gradient_checkpointing and optical.requires_grad:
                fused.append(checkpoint_block(layer, optical, radar))
            else:
                fused.append(layer(optical, radar))
        outputs = self.decoder(fused, rgb.shape[-2:])
        return {key: value[:, :, :h, :w] for key, value in outputs.items()}

    @staticmethod
    def predict(outputs, threshold=0.5):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        building = outputs["building_logits"].float().softmax(1)[:, 1]
        severity = outputs["damage_logits"].argmax(1) + 1
        return torch.where(building >= threshold, severity, torch.zeros_like(severity))
