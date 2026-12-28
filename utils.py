"""Configuration, reproducibility, optimizer grouping and checkpoint utilities."""
import json
import os
import platform
import random
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml

from datasets import BRIGHTDataset
from models import SAGERAD
from models.modules import load_torch_file


def load_config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def set_data_paths(config, root=None, splits=None):
    """Point the config to the BRIGHT images and to the folder with the official split files."""
    if root:
        config["dataset"]["root"] = str(root)
    if splits:
        for name in ("train", "val", "test"):
            config["dataset"][name + "_split"] = str(Path(splits) / (name + "_set.txt"))


def seed_everything(seed, deterministic=True):
    # Must be set before CUDA context creation for deterministic GEMM where applicable.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "cpu":
        warnings.warn("Running on CPU; training is slow")
    return device


def build_dataset(config, split, training=False):
    data = config["dataset"]
    split_path = data.get(split + "_split")
    if not split_path:
        raise ValueError("An explicit {}_split is required to prevent data leakage".format(split))
    return BRIGHTDataset(root=data["root"], split_file=split_path, training=training,
                         crop_size=config["training"]["crop_size"], ignore_index=data.get("ignore_index", 255),
                         speckle_probability=data.get("speckle_probability", 0.5),
                         speckle_alpha=data.get("speckle_alpha", 8.), normalization=data.get("normalization"),
                         mask_image_nodata=data.get("mask_image_nodata", True))


def build_optimizer(model, config):
    if config.get("name", "AdamW") != "AdamW":
        raise ValueError("This implementation supports AdamW")
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # Adapter is learned from scratch at the decoder LR.
        encoder = name.startswith(("rgb_encoder.", "sar_encoder.backbone."))
        decay = param.ndim > 1
        key = (encoder, decay)
        groups.setdefault(key, []).append(param)
    return torch.optim.AdamW([
        {"params": params, "lr": float(config["encoder_lr"] if encoder else config["decoder_lr"]),
         "weight_decay": float(config["weight_decay"]) if decay else 0.0}
        for (encoder, decay), params in groups.items()])


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(temporary))
    os.replace(str(temporary), str(path))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def environment_info():
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def load_inference_model(checkpoint, device=None):
    saved = load_torch_file(checkpoint)
    if "model" not in saved or "config" not in saved:
        raise ValueError("Expected a SAGE-RAD checkpoint with model and config")
    config = saved["config"]
    seed_everything(config.get("seed", 0), config.get("deterministic", True))
    device = resolve_device(device or "auto")
    model = SAGERAD(**config["model"])
    model.load_state_dict(saved["model"], strict=True)
    return model.to(device).eval(), config, device
