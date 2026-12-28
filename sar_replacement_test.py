"""SAR replacement test: how much does each damage class depend on the SAR image of its own tile?

The weights stay fixed. Every tile keeps its optical image and its label, and gets the SAR image of another tile of the
same event. The relative IoU loss of each class is reported. No training is needed.

    python sar_replacement_test.py --checkpoint runs/sagerad_seed0/best_val.pth --data-root data/BRIGHT --splits data/splits

To test another model, pass your own `predict(optical_path, sar_path) -> H x W array of classes 0..3` to `run`.
"""
import argparse
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from datasets.bright_dataset import SUFFIXES, prepare_pair, read_ids
from engine import CLASS_NAMES, class_iou, confusion, event_of, raw_label
from predict import gated_prediction, predict_probabilities
from utils import load_inference_model, set_data_paths, write_json


def replacement_mapping(ids, seed=0):
    """Tile -> tile that lends its SAR image. Within each event the sorted tiles are shuffled, and every tile takes the
    SAR image of the next one (cyclic). Each SAR image is used once, and no tile keeps its own."""
    by_event = OrderedDict()
    for name in sorted(ids):
        by_event.setdefault(event_of(name), []).append(name)
    rng, mapping = np.random.RandomState(seed), {}
    for event, names in by_event.items():
        if len(names) < 2:
            raise ValueError("Event {} has only one tile".format(event))
        order = list(names)
        rng.shuffle(order)
        for i, name in enumerate(order):
            mapping[name] = order[(i + 1) % len(order)]
    return mapping


def run(predict, root, tiles, mapping):
    """Confusion matrices with the paired and with the replaced SAR image."""
    root = Path(root)
    cms = {"paired": np.zeros((4, 4), dtype=np.int64), "replaced": np.zeros((4, 4), dtype=np.int64)}
    for i, name in enumerate(tiles):
        label, optical = raw_label(root, name), root / "pre-event" / (name + SUFFIXES[0])
        for key, donor in (("paired", name), ("replaced", mapping[name])):
            cms[key] += confusion(predict(optical, root / "post-event" / (donor + SUFFIXES[1])), label)
        if (i + 1) % 25 == 0:
            print("{}/{}".format(i + 1, len(tiles)), flush=True)
    return cms


def relative_change(cms):
    """Change of the class IoU in percent of its value with the paired SAR image."""
    paired, replaced = class_iou(cms["paired"]), class_iou(cms["replaced"])
    with np.errstate(divide="ignore", invalid="ignore"):
        return OrderedDict((n, float(100 * (r - p) / p) if p > 0 else None)
                           for n, p, r in zip(CLASS_NAMES, paired, replaced))


def sagerad_predictor(checkpoint, device=None):
    model, config, device = load_inference_model(checkpoint, device)
    options = dict(config["evaluation"])
    threshold = options.pop("threshold")
    normalization = config["dataset"]["normalization"]

    def predict(optical_path, sar_path):
        rgb, sar, _ = prepare_pair(optical_path, sar_path, **normalization)
        rgb, sar = [torch.from_numpy(x.transpose(2, 0, 1).copy()) for x in (rgb, sar)]
        building, damage = predict_probabilities(model, rgb, sar, device, **options)
        return gated_prediction(building, damage, threshold).numpy().astype(np.int64)
    return predict, config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--splits")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--mapping-seed", type=int, default=0, help="0 is the main mapping of the paper; 1 to 10 the others")
    parser.add_argument("--device")
    parser.add_argument("--limit", type=int, help="only the first N tiles")
    parser.add_argument("--output", default="outputs/sar_replacement.json")
    args = parser.parse_args()
    predict, config = sagerad_predictor(args.checkpoint, args.device)
    set_data_paths(config, args.data_root, args.splits)
    ids = sorted(read_ids(config["dataset"][args.split + "_split"]))
    cms = run(predict, config["dataset"]["root"], ids[:args.limit], replacement_mapping(ids, args.mapping_seed))
    change = relative_change(cms)
    write_json(args.output, {"split": args.split, "mapping_seed": args.mapping_seed, "tiles": len(ids[:args.limit]),
                             "relative_IoU_change_percent": change,
                             "confusion_rows_reference_cols_prediction": {k: v.tolist() for k, v in cms.items()}})
    print("{:<12s}{:>10s}{:>10s}{:>12s}".format("class", "paired", "replaced", "change %"))
    for i, name in enumerate(CLASS_NAMES):
        value = "undefined" if change[name] is None else "{:.1f}".format(change[name])
        print("{:<12s}{:>10.2f}{:>10.2f}{:>12s}".format(
            name, 100 * class_iou(cms["paired"])[i], 100 * class_iou(cms["replaced"])[i], value))


if __name__ == "__main__":
    main()
