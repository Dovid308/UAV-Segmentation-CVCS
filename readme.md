# UAVScenes Multi-Modal Semantic Segmentation

This repository contains the code for the **Computer Vision and Cognitive Systems 2025/26** course project, by Francesco Furno and Giacomo D'Ovidio, focused on semantic segmentation of UAV imagery using multi-modal RGB–LiDAR data.

---

## Overview

We work on **semantic segmentation** of UAV images from the **UAVScenes** dataset, combining RGB frames with LiDAR-derived depth maps. The project:
- Generates dense depth maps from sparse LiDAR using camera–LiDAR calibration and guided filtering.
- Builds a smaller, balanced multi-modal dataset (RGB, labels, sparse/dense depth, mask).
- Trains and compares three U-Net–based models:
  - RGB-only U-Net.
  - RGB–Depth Early Fusion U-Net.
  - Multi-Level Two-Stream RGB–Depth U-Net.

For more details, see our [project report](Report.pdf).

---

## Depth and Dataset Pipeline

Main steps:
1. Project LiDAR points into the camera frame using intrinsics, extrinsics, and distortion.
2. Create sparse depth and binary mask, then densify with nearest-neighbor + guided filter.
3. Save depth as 16-bit PNG (sparse and dense) plus an 8-bit validity mask.
4. Collect RGB, labels, depth (sparse/dense), and masks.
5. Split into train/val/test ensuring all classes appear in each split.

---

## Models

All models use a U-Net decoder with a MobileNetV2 encoder:

- **RGB U-Net (baseline)**  
  Input: RGB only. Pre-trained MobileNetV2 encoder, standard U-Net decoder.

- **Early Fusion RGB–Depth U-Net**  
  Input: 4-channel RGBD (RGB + dense depth). First conv adapted to 4 channels, depth weights initialized to zero.

- **Multi-Level Two-Stream RGB–Depth U-Net**  
  Inputs: RGB, sparse depth, and depth mask.  
  Two encoders:
  - RGB encoder: pre-trained MobileNetV2.
  - Depth encoder: custom CNN with partial convolutions.  
  Features are fused at multiple scales via 1×1 convolutions before the U-Net decoder.

---

## Training

- Loss: weighted combination of Dice Loss and Cross-Entropy Loss with class weights for imbalance.
- Metrics: mIoU (foreground classes only) and pixel accuracy.
- Optimization: Adam, ReduceLROnPlateau scheduler, early stopping, optional weighted sampling for rare classes.
- Input resolution: 512×512 with light augmentations (flip, small shift/scale/rotation, normalization).

---

## Results (Test Set on Our Subset)

| Model                   | Test mIoU | Test Pixel Accuracy |
|-------------------------|----------:|--------------------:|
| RGB U-Net               | 65.99     | 86.61               |
| Early Fusion U-Net      | 66.21     | 90.11               |
| Multi-Level Fusion U-Net| **69.37** | 89.47               |

The multi-level two-stream U-Net achieves the best mIoU, showing the benefit of multi-modal fusion with separate encoders and multi-scale feature merging.