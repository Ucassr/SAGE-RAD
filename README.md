<div align="center">

<h1>🛰️ SAGE-RAD 🛰️</h1>

<h3>Class-Dependent SAR Reliance and Optical-Anchored Fusion<br>for Post-Disaster Building Damage Mapping</h3>

Muhammad Mubeen<sup>a</sup>, Zhenfeng Shao<sup>a,*</sup>, Saim Khan<sup>a</sup>, Muhammad Aziz Abid<sup>a</sup>, Shimaa Holail<sup>a</sup>, Zhang Nan<sup>b</sup>

<sup>a</sup> LIESMARS, Wuhan University &nbsp;·&nbsp; <sup>b</sup> WISDRI City Construction Engineering Research Incorporation Ltd, Wuhan &nbsp;·&nbsp; <sup>*</sup> Corresponding author

![Paper](https://img.shields.io/badge/Paper-coming%20soon-b31b1b)
[![Dataset](https://img.shields.io/badge/Dataset-BRIGHT-1f6feb)](https://github.com/ChenHongruixuan/BRIGHT)
![Checkpoints](https://img.shields.io/badge/Checkpoints-upon%20publication-8250df)
![PyTorch](https://img.shields.io/badge/PyTorch-1.7.1%2B-ee4c2c?logo=pytorch&logoColor=white)
[![License](https://img.shields.io/badge/License-MIT-2da44e)](LICENSE)

[**Overview**](#-overview) | [**Results**](#-results) | [**Get started**](#-get-started) | [**SAR replacement test**](#-sar-replacement-test) | [**Citation**](#-citation)

</div>

## 🔔 Updates

* **Dec 28, 2026**: Code for training, evaluation and the SAR replacement test is available.
* Trained checkpoints and the analysis scripts of the paper follow upon publication.

## 🔭 Overview

After a disaster, clouds and smoke often leave radar as the only timely view of the ground. Models therefore pair an
optical image from **before** the event with a SAR image from **after** it. But does such a model really read the damage
from the radar image?

* 🔍 **SAR replacement test.** Exchange the SAR image of a tile for that of another tile from the same event, keep the
  weights fixed, and see what each damage class loses. No retraining, two inference passes, any checkpoint.
* 🏚️ **Finding.** In five models on BRIGHT, the *destroyed* class depends on the radar image far more than the *damaged*
  class. In SAGE-RAD, building localisation rests mainly on the optical image.
* 🧠 **SAGE-RAD.** A network built on this division of roles. The optical image is the main path and locates the
  buildings. SAR evidence enters through bounded spatial cross-attention and helps to grade the damage.

<p align="center"><img src="assets/architecture.png" width="88%" alt="Architecture of SAGE-RAD: two ConvNeXt-T encoders, bounded spatial cross-attention at four scales and a footprint-gated decoder"></p>

## 📊 Results

**When the SAR image is replaced, SAGE-RAD loses the smallest share of its destroyed-class IoU among the five models.**

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/sar_replacement_dark.svg">
  <img src="assets/sar_replacement_light.svg" width="88%" alt="Loss of destroyed-class IoU when the SAR image is replaced: SAGE-RAD 49.9, DeepLabV3+ 60.2, UNet 60.8, ChangeMamba 65.5, SiamAttnUNet 72.4 percent">
</picture>
</p>

BRIGHT validation split, main replacement mapping:

| Model | Damaged, IoU change | Destroyed, IoU change | mIoU with replaced SAR |
|:--|:-:|:-:|:-:|
| UNet | -26.2 % | -60.8 % | 51.76 |
| DeepLabV3+ | -17.0 % | -60.2 % | 54.24 |
| SiamAttnUNet | -32.5 % | -72.4 % | 48.05 |
| ChangeMamba | -17.1 % | -65.5 % | 55.42 |
| **SAGE-RAD** | -19.5 ± 1.1 % | **-49.9 ± 1.8 %** | 56.57 ± 0.18 |

Ten further mappings, single events, the missing-data mask and SAR shifts are covered in [`results/`](results/README.md).

BRIGHT test split (878 tiles), paired images:

| Model | Intact | Damaged | Destroyed | mIoU |
|:--|:-:|:-:|:-:|:-:|
| UNet | 71.27 | 39.13 | 53.17 | 64.94 |
| DeepLabV3+ | 71.62 | 38.00 | 53.62 | 64.84 |
| SiamAttnUNet | 71.90 | 35.05 | 53.92 | 64.25 |
| ChangeMamba | **75.59** | **40.05** | **57.91** | **67.63** |
| SAGE-RAD | 73.62 ± 0.15 | 39.09 ± 0.77 | 52.17 ± 0.04 | 65.37 ± 0.21 |

SAGE-RAD: mean ± SD of three training runs. Other models: released checkpoints, run by us.

## 🚀 Get started

### 1. Install

```bash
git clone https://github.com/Ucassr/SAGE-RAD.git
cd SAGE-RAD
conda create -n sagerad python=3.8 -y
conda activate sagerad
# first install PyTorch for your CUDA version, see https://pytorch.org
pip install -r requirements.txt
python -m unittest discover -s tests -t .
```

The paper used PyTorch 1.7.1 with CUDA 10.1.

### 2. Data

Download **BRIGHT** from its [official page](https://github.com/ChenHongruixuan/BRIGHT) and copy the three files of its
`standard_ML` split into `data/splits`. This repository does not contain any BRIGHT images.

```text
data
├── BRIGHT
│   ├── pre-event     <event>_<number>_pre_disaster.tif
│   ├── post-event    <event>_<number>_post_disaster.tif
│   └── target        <event>_<number>_building_damage.tif
└── splits
    ├── train_set.txt
    ├── val_set.txt
    └── test_set.txt
```

Put the ImageNet-1k weights of [ConvNeXt-T](https://github.com/facebookresearch/ConvNeXt) at
`pretrained/convnext_tiny_1k_224_ema.pth`.

### 3. Train

```bash
python train.py --seed 0 --smoke   # three steps, checks the setup
python train.py --seed 0           # 50,000 steps, uses about 4 GB of GPU memory
```

### 4. Evaluate and predict

```bash
python evaluate.py --checkpoint runs/sagerad_seed0/best_val.pth --split val

python inference.py --checkpoint runs/sagerad_seed0/best_val.pth \
    --rgb <pre_event_optical.tif> --sar <post_event_sar.tif> --output outputs/prediction.tif
```

Classes: `0` background, `1` intact, `2` damaged, `3` destroyed, `255` no data.

## 🔬 SAR replacement test

```bash
python sar_replacement_test.py --checkpoint runs/sagerad_seed0/best_val.pth
```

`--mapping-seed 0` is the main mapping of the paper, and `1` to `10` are the further ones. To test **your own model**, give
the function `run` a predictor:

```python
from sar_replacement_test import run, replacement_mapping, relative_change

def predict(optical_path, sar_path):
    ...                       # returns an H x W integer array with classes 0..3

cms = run(predict, "data/BRIGHT", ids, replacement_mapping(ids))
print(relative_change(cms))   # percent change of the IoU of each class
```

## 📜 Citation

The paper is in preparation for a journal. Until it appears, please cite this repository:

```bibtex
@misc{mubeen2026sagerad,
  author = {Mubeen, Muhammad and Shao, Zhenfeng and Khan, Saim and Abid, Muhammad Aziz and Holail, Shimaa and Zhang, Nan},
  title  = {Class-Dependent {SAR} Reliance and Optical-Anchored Fusion for Post-Disaster Building Damage Mapping},
  year   = {2026},
  url    = {https://github.com/Ucassr/SAGE-RAD}
}
```

Please also cite the BRIGHT dataset:

```bibtex
@article{chen2025bright,
  author  = {Chen, H. and Song, J. and Dietrich, O. and Broni-Bediako, C. and Xuan, W. and Wang, J. and Shao, X. and Wei, Y. and Xia, J. and Lan, C. and Schindler, K. and Yokoya, N.},
  title   = {{BRIGHT}: a globally distributed multimodal building damage assessment dataset with very-high-resolution for all-weather disaster response},
  journal = {Earth System Science Data},
  volume  = {17},
  number  = {11},
  pages   = {6217--6253},
  year    = {2025},
  doi     = {10.5194/essd-17-6217-2025}
}
```

## 🤝 Acknowledgments

We thank the authors of [BRIGHT](https://github.com/ChenHongruixuan/BRIGHT) for the dataset and the reference models, and
the authors of [ConvNeXt](https://github.com/facebookresearch/ConvNeXt) for the pretrained weights. The input images in the
architecture figure come from BRIGHT.

The code is released under the [MIT License](LICENSE). Datasets and pretrained weights keep their own licences.

## 🙋 Questions

Please open an [issue](https://github.com/Ucassr/SAGE-RAD/issues). If this work helps you, a ⭐ is welcome.
