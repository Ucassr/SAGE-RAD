"""Metrics of the BRIGHT benchmark, evaluation over a split, and the learning-rate schedule."""
import math
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np
import tifffile
import torch
from torch.utils.data import DataLoader

from datasets.bright_dataset import SUFFIXES
from predict import gated_prediction, predict_probabilities
from utils import seed_worker

CLASS_NAMES = ("background", "intact", "damaged", "destroyed")


def event_of(name):
    """'turkey-earthquake_00000452' -> 'turkey-earthquake'."""
    return re.sub(r"_\d+$", "", name)


def raw_label(root, name):
    """Label map of a tile. Values outside 0..3 are ignored (255)."""
    array = np.squeeze(np.asarray(tifffile.imread(str(Path(root) / "target" / (name + SUFFIXES[2])))))
    if array.ndim != 2:
        raise ValueError("Unexpected label shape {} for {}".format(array.shape, name))
    label = array.astype(np.int64)
    label[(label < 0) | (label > 3)] = 255
    return label


def confusion(prediction, label):
    """4 x 4 matrix, rows: reference, columns: prediction."""
    valid = label != 255
    return np.bincount(4 * label[valid] + prediction[valid], minlength=16).reshape(4, 4)


def class_iou(cm):
    cm = np.asarray(cm, dtype=np.float64)
    diag = np.diag(cm)
    return diag / (cm.sum(0) + cm.sum(1) - diag + 1e-7)


def bright_metrics(cm, event_cms=None):
    """OA, F1_loc, F1_clf, mIoU and per-class IoU as defined by the BRIGHT benchmark."""
    cm = np.asarray(cm, dtype=np.float64)
    iou = class_iou(cm)
    tp, fp, fn = cm[1:, 1:].sum(), cm[0, 1:].sum(), cm[1:, 0].sum()
    f1_loc = 2 * tp / (2 * tp + fp + fn + 1e-7)
    # severity on reference building pixels, harmonic mean over the three classes
    b = cm.copy()
    b[0, :] = 0
    tps = np.diag(b)[1:]
    precision, recall = tps / (b.sum(0)[1:] + 1e-7), tps / (b.sum(1)[1:] + 1e-7)
    f1s = 2 * precision * recall / (precision + recall + 1e-7)
    out = OrderedDict([("OA", float(np.diag(cm).sum() / cm.sum())), ("F1_loc", float(f1_loc)),
                       ("F1_clf", float(len(f1s) / np.sum(1.0 / (f1s + 1e-7)))), ("mIoU", float(np.nanmean(iou))),
                       ("IoU", OrderedDict((n, float(v)) for n, v in zip(CLASS_NAMES, iou)))])
    if event_cms:
        out["mIoU_per_event"] = OrderedDict((e, float(np.nanmean(class_iou(c)))) for e, c in sorted(event_cms.items()))
    return out


@torch.no_grad()
def evaluate_split(model, dataset, device, config, amp=True, limit=None):
    """Score every labelled pixel of a split with overlapping tiles."""
    model.eval()
    options = dict(config["evaluation"])
    threshold = options.pop("threshold")
    cm, event_cms = np.zeros((4, 4), dtype=np.int64), {}
    n = min(len(dataset), limit) if limit else len(dataset)
    for i in range(n):
        item = dataset[i]
        building, damage = predict_probabilities(model, item["rgb"], item["sar"], device, amp=amp, **options)
        prediction = gated_prediction(building, damage, threshold).numpy().astype(np.int64)
        counts = confusion(prediction, raw_label(config["dataset"]["root"], item["id"]))
        cm += counts
        event = event_of(item["id"])
        event_cms[event] = event_cms.get(event, 0) + counts
    result = bright_metrics(cm, event_cms)
    result["tiles"] = n
    result["confusion_matrix_rows_reference_cols_prediction"] = cm.tolist()
    return result


def lr_factor(step, warmup, total, floor_ratio):
    """Linear warm-up, then cosine decay to floor_ratio."""
    if step < warmup:
        return float(step + 1) / float(warmup)
    t = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
    return floor_ratio + (1.0 - floor_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))


def epoch_order(n, seed, epoch):
    generator = torch.Generator()
    generator.manual_seed(seed * 100003 + epoch)
    return torch.randperm(n, generator=generator).tolist()


def make_loader(dataset, indices, options, seed, epoch, device):
    generator = torch.Generator()
    generator.manual_seed(seed * 7919 + epoch)
    return DataLoader(dataset, batch_size=options["batch_size"], sampler=indices, num_workers=options["num_workers"],
                      pin_memory=device.type == "cuda", worker_init_fn=seed_worker, generator=generator)
