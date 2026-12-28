"""Score a checkpoint on a BRIGHT split with the metrics of the benchmark.

    python evaluate.py --checkpoint runs/sagerad_seed0/best_val.pth --data-root data/BRIGHT --splits data/splits --split val
"""
import argparse
import json

from engine import evaluate_split
from utils import build_dataset, load_inference_model, set_data_paths, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--splits")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--device")
    parser.add_argument("--limit", type=int, help="only the first N tiles")
    parser.add_argument("--output", default="outputs/metrics.json")
    args = parser.parse_args()
    model, config, device = load_inference_model(args.checkpoint, args.device)
    set_data_paths(config, args.data_root, args.splits)
    result = evaluate_split(model, build_dataset(config, args.split), device, config, limit=args.limit)
    result["split"] = args.split
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
