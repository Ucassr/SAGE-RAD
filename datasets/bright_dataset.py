"""Paired BRIGHT TIFF loader with explicit radiometry and synchronized geometry."""
from pathlib import Path

import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset


SUFFIXES = ("_pre_disaster.tif", "_post_disaster.tif", "_building_damage.tif")


def sample_id(text):
    text = text.strip()
    for suffix in SUFFIXES:
        if text.endswith(suffix):
            text = text[:-len(suffix)]
            break
    if not text or "/" in text or "\\" in text or text in (".", ".."):
        raise ValueError("Split entries must be sample IDs or TIFF basenames: {!r}".format(text))
    return text


def read_ids(path):
    ids = [sample_id(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
           if line.strip() and not line.lstrip().startswith("#")]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Split file is empty or contains duplicate sample IDs: {}".format(path))
    return ids


def read_image(path, channels):
    with tifffile.TiffFile(str(path)) as tif:
        array = tif.asarray()
        nodata_tag = tif.pages[0].tags.get(42113)
        nodata = float(nodata_tag.value.rstrip("\x00")) if nodata_tag is not None else None
    if channels == 1:
        if array.ndim == 3 and array.shape[-1] == 1:
            array = array[..., 0]
        elif array.ndim == 3 and array.shape[0] == 1:
            array = array[0]
        if array.ndim != 2:
            raise ValueError("Expected single-channel TIFF: {} has {}".format(path, array.shape))
        array = array[..., None]
    elif array.ndim == 3 and array.shape[-1] == channels:
        pass
    elif array.ndim == 3 and array.shape[0] == channels:
        array = array.transpose(1, 2, 0)
    else:
        raise ValueError("Expected {} channels: {} has {}".format(channels, path, array.shape))
    array = array.astype(np.float32)
    valid = np.isfinite(array).all(axis=2)
    if nodata is not None:
        valid &= (array != nodata).all(axis=2)
    array[~valid] = 0
    return array, valid


def prepare_pair(rgb_path, sar_path, rgb_scale=255., rgb_mean=(0.485, 0.456, 0.406),
                 rgb_std=(0.229, 0.224, 0.225), sar_scale=1., sar_log1p=True,
                 sar_mean=0., sar_std=1., speckle_alpha=None):
    if rgb_scale <= 0 or sar_scale <= 0 or sar_std <= 0 or min(rgb_std) <= 0:
        raise ValueError("Normalization scales/stds must be positive")
    rgb, rgb_valid = read_image(rgb_path, 3)
    sar, sar_valid = read_image(sar_path, 1)
    if rgb.shape[:2] != sar.shape[:2]:
        raise ValueError("RGB/SAR dimensions differ; co-register imagery before loading")
    if (sar[sar_valid] < 0).any():
        raise ValueError("SAR must be nonnegative linear amplitude, not dB or complex data")
    valid = rgb_valid & sar_valid
    if speckle_alpha is not None:
        if speckle_alpha <= 0:
            raise ValueError("speckle_alpha must be positive")
        sar *= np.random.gamma(speckle_alpha, 1.0 / speckle_alpha, sar.shape).astype(np.float32)
    rgb = (rgb / rgb_scale - np.asarray(rgb_mean, dtype=np.float32)) / np.asarray(rgb_std, dtype=np.float32)
    sar = sar / sar_scale
    if sar_log1p:
        sar = np.log1p(sar)
    sar = (sar - sar_mean) / sar_std
    rgb[~valid], sar[~valid] = 0, 0
    return rgb, sar, valid


class BRIGHTDataset(Dataset):
    def __init__(self, root, split_file=None, training=False, crop_size=512,
                 ignore_index=255, augment=True, speckle_probability=0.5,
                 speckle_alpha=8., normalization=None, mask_image_nodata=True):
        self.root = Path(root)
        # False (used in the paper): only invalid labels are ignored, as in the loader of BRIGHT.
        # True: pixels without image data are also left out of the loss.
        self.mask_image_nodata = bool(mask_image_nodata)
        self.training, self.crop_size = training, int(crop_size)
        self.ignore_index, self.augment = ignore_index, augment
        self.speckle_probability, self.speckle_alpha = speckle_probability, speckle_alpha
        self.normalization = normalization or {}
        if self.crop_size < 1 or not 0 <= speckle_probability <= 1:
            raise ValueError("Invalid crop_size or speckle_probability")
        if 0 <= ignore_index <= 3:
            raise ValueError("ignore_index must differ from classes 0..3")
        if split_file:
            self.ids = read_ids(split_file)
        else:
            self.ids = sorted(sample_id(p.name) for p in (self.root / "pre-event").glob("*" + SUFFIXES[0]))
        if not self.ids:
            raise ValueError("No paired samples found under {}".format(root))
        for name in self.ids:
            for folder, suffix in zip(("pre-event", "post-event", "target"), SUFFIXES):
                path = self.root / folder / (name + suffix)
                if not path.is_file():
                    raise FileNotFoundError("Missing paired file: {}".format(path))

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        name = self.ids[index]
        alpha = None
        if self.training and self.augment and np.random.random() < self.speckle_probability:
            alpha = self.speckle_alpha
        rgb, sar, valid = prepare_pair(self.root / "pre-event" / (name + SUFFIXES[0]),
                                       self.root / "post-event" / (name + SUFFIXES[1]),
                                       speckle_alpha=alpha, **self.normalization)
        target_array, label_valid = read_image(self.root / "target" / (name + SUFFIXES[2]), 1)
        target_array = target_array[..., 0]
        if target_array.shape != valid.shape:
            raise ValueError("Image/label dimensions differ for {}".format(name))
        if not np.equal(target_array, np.floor(target_array)).all():
            raise ValueError("Target contains non-integer labels: {}".format(name))
        target = target_array.astype(np.int64)
        allowed = (target == self.ignore_index) | ((target >= 0) & (target <= 3))
        if not allowed[label_valid].all():
            raise ValueError("Unexpected labels {} in {}".format(np.unique(target[~allowed]), name))
        target[~((valid if self.mask_image_nodata else True) & label_valid)] = self.ignore_index
        if self.training:
            h, w = target.shape
            ph, pw = max(0, self.crop_size - h), max(0, self.crop_size - w)
            rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="edge")
            sar = np.pad(sar, ((0, ph), (0, pw), (0, 0)), mode="edge")
            target = np.pad(target, ((0, ph), (0, pw)), constant_values=self.ignore_index)
            y = np.random.randint(0, target.shape[0] - self.crop_size + 1)
            x = np.random.randint(0, target.shape[1] - self.crop_size + 1)
            rgb, sar, target = [a[y:y + self.crop_size, x:x + self.crop_size] for a in (rgb, sar, target)]
            if self.augment:
                k = np.random.randint(4)
                rgb, sar, target = [np.rot90(a, k, axes=(0, 1)) for a in (rgb, sar, target)]
                for axis in (0, 1):
                    if np.random.random() < 0.5:
                        rgb, sar, target = [np.flip(a, axis=axis) for a in (rgb, sar, target)]
        return {"rgb": torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))),
                "sar": torch.from_numpy(np.ascontiguousarray(sar.transpose(2, 0, 1))),
                "target": torch.from_numpy(np.ascontiguousarray(target)), "id": name}
