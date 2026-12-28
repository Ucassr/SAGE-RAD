"""Train SAGE-RAD on BRIGHT: 50,000 steps x 16 samples, crop 640, checkpoint chosen on the validation split.

    python train.py --data-root data/BRIGHT --splits data/splits --seed 0
    python train.py --data-root data/BRIGHT --splits data/splits --smoke     # three steps, checks the setup
    python train.py ... --resume runs/sagerad_seed0/last.pth
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from datasets.bright_dataset import read_ids
from engine import epoch_order, evaluate_split, lr_factor, make_loader
from losses import BRIGHTLoss
from models import SAGERAD
from models.modules import load_torch_file
from utils import (build_dataset, build_optimizer, environment_info, load_config, resolve_device, save_checkpoint,
                   seed_everything, set_data_paths, write_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/sagerad_bright.yaml")
    parser.add_argument("--data-root", help="folder with pre-event, post-event and target")
    parser.add_argument("--splits", help="folder with train_set.txt, val_set.txt and test_set.txt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", help="default: runs/sagerad_seed<seed>")
    parser.add_argument("--resume")
    parser.add_argument("--device")
    parser.add_argument("--smoke", action="store_true", help="three steps and three validation tiles")
    args = parser.parse_args()

    config = load_config(args.config)
    set_data_paths(config, args.data_root, args.splits)
    config["seed"] = seed = args.seed
    run_dir = Path(args.output or "runs/sagerad_{}seed{}".format("smoke_" if args.smoke else "", seed))
    if not args.resume and run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit("{} is not empty. Use --output or --resume.".format(run_dir))
    run_dir.mkdir(parents=True, exist_ok=True)

    ids = {s: set(read_ids(config["dataset"][s + "_split"])) for s in ("train", "val", "test")}
    if ids["train"] & ids["val"] or ids["test"] & (ids["train"] | ids["val"]):
        raise SystemExit("The splits overlap")

    seed_everything(seed, config.get("deterministic", True))
    device = resolve_device(args.device or config.get("device", "auto"))
    options = config["training"]
    training, validation = build_dataset(config, "train", True), build_dataset(config, "val")
    model = SAGERAD(**config["model"])
    if not args.resume:
        print("ImageNet weights:", json.dumps(model.load_pretrained(**config["pretrained"])))
    model = model.to(device)
    criterion = BRIGHTLoss(ignore_index=config["dataset"]["ignore_index"], **config["loss"]).to(device)
    optimizer = build_optimizer(model, config["optimizer"])

    batch, accumulation = int(options["batch_size"]), int(options["accumulation_steps"])
    total = 3 if args.smoke else int(options["sample_budget"]) // (batch * accumulation)
    val_every = 3 if args.smoke else int(options["val_every_steps"])
    warmup = 1 if args.smoke else int(config["optimizer"]["warmup_steps"])
    floor = float(config["optimizer"]["min_lr"]) / float(config["optimizer"]["decoder_lr"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, warmup, total, floor))
    scaler = torch.cuda.amp.GradScaler(enabled=options.get("amp", True) and device.type == "cuda",
                                      init_scale=options.get("amp_init_scale", 1024.0))
    amp = scaler.is_enabled()
    step, micro, best, best_step = 0, 0, -1.0, None
    if args.resume:
        saved = load_torch_file(args.resume)
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        step, micro, best, best_step = saved["step"], saved["micro"], saved["best"], saved["best_step"]
        random.setstate(saved["rng"]["python"])
        np.random.set_state(saved["rng"]["numpy"])
        torch.set_rng_state(saved["rng"]["torch"].cpu())
    else:
        write_json(run_dir / "environment.json", environment_info())
        (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print("{:,} parameters, {} steps x {} samples".format(
        sum(p.numel() for p in model.parameters()), total, batch * accumulation), flush=True)

    per_epoch = int(math.ceil(len(training) / float(batch)))
    running, count, started = 0.0, 0, time.time()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    while step < total:
        epoch, offset = micro // per_epoch, micro % per_epoch
        order = epoch_order(len(training), seed, epoch)[offset * batch:]
        for data in make_loader(training, order, options, seed, epoch, device):
            rgb, sar, target = [data[k].to(device, non_blocking=True) for k in ("rgb", "sar", "target")]
            micro += 1
            if (target != criterion.ignore_index).any():
                with torch.cuda.amp.autocast(enabled=amp):
                    outputs = model(rgb, sar)
                loss = criterion(outputs, target)["total"]
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss at step {}".format(step))
                scaler.scale(loss / accumulation).backward()
                running, count = running + float(loss.detach()), count + 1
            if micro % accumulation:
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(options.get("grad_clip", 1.0)))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1
            if step % int(options.get("log_every", 100)) == 0:
                print("step {}/{}  loss {:.4f}  lr {:.2e}  {:.1f} h".format(
                    step, total, running / max(1, count), optimizer.param_groups[0]["lr"],
                    (time.time() - started) / 3600), flush=True)
            if step % val_every == 0 or step == total:
                result = evaluate_split(model, validation, device, config, amp, 3 if args.smoke else None)
                model.train()
                improved = result["mIoU"] > best
                if improved:
                    best, best_step = result["mIoU"], step
                with (run_dir / "history.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"step": step, "train_loss": running / max(1, count),
                                             "validation": result}) + "\n")
                state = {"step": step, "micro": micro, "best": best, "best_step": best_step,
                         "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "config": config,
                         "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                                 "torch": torch.get_rng_state()}}
                save_checkpoint(run_dir / "last.pth", state)
                if improved:
                    save_checkpoint(run_dir / "best_val.pth", state)
                print("validation at step {}: mIoU {:.2f}  best {:.2f} at {}".format(
                    step, 100 * result["mIoU"], 100 * best, best_step), flush=True)
                running, count = 0.0, 0
            if step >= total:
                break


if __name__ == "__main__":
    main()
