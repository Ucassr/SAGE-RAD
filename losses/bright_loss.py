import torch
from torch import nn
from torch.nn import functional as F

from .dice_loss import binary_dice_loss
from .lovasz_loss import lovasz_softmax
from .wasserstein_ordinal import SpatialWassersteinOrdinalLoss


class BRIGHTLoss(nn.Module):
    def __init__(self, class_weights=(1., 2., 2.), building_weight=1., damage_weight=1.,
                 ordinal_weight=0.3, bce_weight=1., dice_weight=1., ce_weight=1.,
                 lovasz_weight=1., ignore_index=255):
        super().__init__()
        weights = torch.tensor(class_weights, dtype=torch.float32)
        if weights.shape != (3,) or not torch.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("class_weights must contain three finite positive values")
        self.register_buffer("class_weights", weights)
        self.ordinal = SpatialWassersteinOrdinalLoss()
        self.ignore_index = ignore_index
        self.weights = (building_weight, damage_weight, ordinal_weight, bce_weight, dice_weight, ce_weight, lovasz_weight)

    def forward(self, outputs, target):
        loc, dmg = outputs["building_logits"].float(), outputs["damage_logits"].float()
        valid = target != self.ignore_index
        if ((target[valid] < 0) | (target[valid] > 3)).any():
            raise ValueError("Labels must be 0, 1, 2, 3 or ignore_index")
        building = (target > 0) & valid
        # Two logits represent one binary log-odds; sigmoid(l1-l0)=softmax(l)[1].
        log_odds = loc[:, 1] - loc[:, 0]
        zero_loc, zero_dmg = loc.sum() * 0.0, dmg.sum() * 0.0
        bce = F.binary_cross_entropy_with_logits(log_odds[valid], building[valid].float()) if valid.any() else zero_loc
        dice = binary_dice_loss(log_odds.sigmoid(), building, valid)
        severity = (target - 1).clamp(0, 2)
        if building.any():
            ce = F.cross_entropy(dmg.permute(0, 2, 3, 1)[building], severity[building], weight=self.class_weights)
        else:
            ce = zero_dmg
        p = dmg.softmax(1)
        lovasz = lovasz_softmax(p, severity, building)
        ordinal = self.ordinal(p, severity, building)
        bw, dw, ow, bcw, diw, cew, low = self.weights
        loc_loss, damage_loss = bcw * bce + diw * dice, cew * ce + low * lovasz
        return {"total": bw * loc_loss + dw * damage_loss + ow * ordinal,
                "building": loc_loss, "damage": damage_loss, "ordinal": ordinal,
                "bce": bce, "dice": dice, "ce": ce, "lovasz": lovasz}
