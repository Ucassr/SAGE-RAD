"""Predict one aligned optical/SAR TIFF pair, with optional probabilities."""
import argparse
from pathlib import Path

import numpy as np
import tifffile
import torch

from datasets.bright_dataset import prepare_pair
from predict import predict_probabilities, gated_prediction
from utils import load_inference_model, write_json


def write_prediction(path, mask, reference):
    # Preserve standard GeoTIFF transform/CRS tags without depending on GDAL.
    tags = []
    with tifffile.TiffFile(str(reference)) as tif:
        for code in (33550, 33922, 34264, 34735, 34736, 34737):
            tag = tif.pages[0].tags.get(code)
            if tag is not None:
                tags.append((code, int(tag.dtype), tag.count, tag.value, False))
    tags.append((42113, "s", 0, "255", False))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(path), mask.astype(np.uint8), photometric="minisblack", metadata=None, extratags=tags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--rgb", required=True)
    parser.add_argument("--sar", required=True)
    parser.add_argument("--output", default="outputs/prediction.tif")
    parser.add_argument("--device")
    parser.add_argument("--probabilities", action="store_true")
    args = parser.parse_args()
    model, config, device = load_inference_model(args.checkpoint, args.device)
    rgb, sar, valid = prepare_pair(args.rgb, args.sar, **config["dataset"].get("normalization", {}))
    rgb, sar = [torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))) for x in (rgb, sar)]
    options = dict(config["evaluation"])
    threshold = options.pop("threshold")
    loc, dmg = predict_probabilities(model, rgb, sar, device, amp=config["training"].get("amp", True), **options)
    prediction = gated_prediction(loc, dmg, threshold).numpy().astype(np.uint8)
    prediction[~valid] = 255
    write_prediction(args.output, prediction, args.rgb)
    if args.probabilities:
        joint = torch.cat([loc[:1], loc[1:2] * dmg], dim=0).numpy()
        joint[:, ~valid] = np.nan
        np.savez_compressed(str(Path(args.output).with_suffix(".npz")), probabilities=joint, valid=valid)
    write_json(str(Path(args.output).with_suffix(".json")),
               {"checkpoint": args.checkpoint, "rgb": args.rgb, "sar": args.sar,
                "shape": list(prediction.shape), "threshold": threshold,
                "classes": {"0": "background", "1": "intact", "2": "damaged", "3": "destroyed", "255": "nodata"}})
    print("Saved {}".format(args.output))


if __name__ == "__main__":
    main()
