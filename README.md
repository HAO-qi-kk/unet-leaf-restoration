# U-Net Leaf Contour & Image Restoration (`unet-leaf-restoration`)

A PyTorch encoder-decoder U-Net pipeline for reconstructing thin leaf boundary contours from damaged 64×64 grayscale leaf images under mixed synthetic corruptions (random mosaic noise patches and circular white-mask occlusions).

## Overview

In botanical and fossil leaf imaging, partial occlusion or surface degradation breaks the continuity of leaf margins, making downstream morphometric analysis unreliable. This project frames contour restoration as a dense pixel-level reconstruction task on 64×64 single-channel inputs:

- **Input**: Damaged 64×64 grayscale leaf image (mixed-trained on both random rectangular mosaic noise patches and circular white occlusions).
- **Target**: Binary 64×64 leaf contour mask (1–2 px wide boundary).
- **Model**: 4-stage symmetric U-Net (`UNet64`, `32 → 64 → 128 → 256 → 512` bottleneck) with skip connections, BatchNorm, and ReLU activations.
- **Loss Benchmarks**: Direct comparison of **BCE + Dice**, **Focal + Dice**, and **Tversky** losses to address severe foreground/background class imbalance on thin contours.

### Sample Input & Ground-Truth Contour

| Clean 64×64 Grayscale Sample | Ground-Truth Contour Mask |
| :---: | :---: |
| ![Grayscale sample](assets/sample_gray64.png) | ![Boundary sample](assets/sample_boundary.png) |

---

## Experimental Results

### 1. Loss-Function Benchmark ($n = 32$ Test Samples)

| Loss Function | Dice (Mean ± Std) | IoU (Mean ± Std) | Precision (Mean ± Std) | Recall (Mean ± Std) | Boundary F1 (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bce_dice` | 0.4341 ± 0.0979 | 0.2819 ± 0.0758 | 0.2861 ± 0.0750 | **0.9347 ± 0.0774** | 0.8820 ± 0.1171 |
| `focal_dice` | **0.5702 ± 0.1385** | **0.4100 ± 0.1166** | **0.4605 ± 0.1249** | 0.7599 ± 0.1634 | 0.8831 ± 0.1583 |
| `tversky` | 0.5554 ± 0.1176 | 0.3927 ± 0.1027 | 0.4177 ± 0.1014 | 0.8501 ± 0.0977 | **0.9268 ± 0.1025** |

- **Key Finding**: `bce_dice` over-predicts contour thickness (high recall `0.935`, low precision `0.286`). Switching to `focal_dice` yields the highest pixel-overlap Dice (`0.570`) and IoU (`0.410`), while `tversky` achieves the sharpest structural contour alignment with **0.927 Boundary F1**.

### 2. Hyperparameter & Batch-Size Sweep

Across 5 controlled runs (`lr = 5e-4`, `seed = 0`, `dice_lambda = 0.8`, `area_lambda = 0.1`, `far_margin = 3`, `far_lambda = 0.3`; full table in `results/hyperparam_sweep.csv`):

- **`batch_size = 32`** converged to `best_val = 0.9318` at epoch 61 (early-stopped at epoch 71).
- **`batch_size = 64`** converged more slowly and plateaued higher at `best_val = 1.0748` (epoch 76), showing that smaller batches improve generalization on the ~170–190 image leaf dataset.

![Validation Loss Curve](assets/val_loss_curve.png)

### 3. Qualitative Restoration Results (Mixed-Corruption Training)

Each triplet displays **Damaged 64×64 Input (left) | Reconstructed Contour (center) | Ground-Truth Contour (right)** for models M1–M3 trained jointly on both corruption types:

| Model | Circular White-Mask Occlusion | Random Mosaic Noise Patch |
| :---: | :---: | :---: |
| **M1** | ![M1 Circle](assets/qualitative_m1_circle.png) | ![M1 Mosaic](assets/qualitative_m1_mosaic.png) |
| **M2** | ![M2 Circle](assets/qualitative_m2_circle.png) | ![M2 Mosaic](assets/qualitative_m2_mosaic.png) |
| **M3** | ![M3 Circle](assets/qualitative_m3_circle.png) | ![M3 Mosaic](assets/qualitative_m3_mosaic.png) |

---

## Project Structure

```text
unet-leaf-restoration/
├── pyproject.toml
├── src/unet_leaf/
│   ├── model.py          # UNet64 encoder-decoder with skip connections
│   ├── losses.py         # BCEDiceLoss, FocalDiceLoss, TverskyLoss + build_loss factory
│   ├── corruptions.py    # Mosaic patch, circular occlusion, and MixedCorruption transforms
│   ├── metrics.py        # Dice, IoU, Precision/Recall, and torch-only Boundary F1
│   └── train.py          # CLI trainer with early stopping & synthetic demo mode
├── tests/
│   └── test_unet_leaf.py # Forward/backward, finite gradients, corruptions, metrics, smoke test
├── results/
│   └── hyperparam_sweep.csv
└── assets/               # Validation curve, qualitative triplets, and sample inputs
```

## Quickstart

```bash
# Run the full PyTorch unit test suite
PYTHONPATH=src pytest -v

# Run a fast 2-epoch synthetic sanity training check (no external dataset required)
PYTHONPATH=src python -m unet_leaf.train --synthetic-demo --loss tversky --batch-size 32 --epochs 2

# Train on a local dataset directory containing grayscale/ and boundary/ PNG folders
PYTHONPATH=src python -m unet_leaf.train --data-dir ./data --loss focal_dice --batch-size 32 --epochs 80
```
