import argparse
import os
import random

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .corruptions import MixedCorruption
from .losses import build_loss
from .metrics import evaluate_batch
from .model import UNet64, count_parameters


class LeafContourDataset(Dataset):
    def __init__(self, data_dir, image_size=64, corrupt_prob=0.0, seed=None):
        self.image_dir = os.path.join(data_dir, "grayscale")
        self.boundary_dir = os.path.join(data_dir, "boundary")
        if not os.path.isdir(self.image_dir) or not os.path.isdir(self.boundary_dir):
            raise FileNotFoundError(
                f"Expected grayscale/ and boundary/ folders under {data_dir}"
            )
        names = sorted(
            f for f in os.listdir(self.image_dir) if f.lower().endswith(".png")
        )
        self.files = [
            (os.path.join(self.image_dir, f), os.path.join(self.boundary_dir, f))
            for f in names
            if os.path.isfile(os.path.join(self.boundary_dir, f))
        ]
        if not self.files:
            raise RuntimeError(f"No matching PNG pairs found in {data_dir}")
        self.image_size = image_size
        self.corruption = (
            MixedCorruption(seed=seed) if corrupt_prob and corrupt_prob > 0 else None
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_path, mask_path = self.files[idx]
        img = Image.open(img_path).convert("L")
        mask = Image.open(mask_path).convert("L")
        img = np.asarray(
            img.resize((self.image_size, self.image_size), Image.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        mask = (
            np.asarray(
                mask.resize((self.image_size, self.image_size), Image.NEAREST),
                dtype=np.float32,
            )
            / 255.0
            > 0.5
        ).astype(np.float32)
        img_t = torch.from_numpy(img)[None]
        if self.corruption is not None:
            img_t = self.corruption(img_t)
        mask_t = torch.from_numpy(mask)[None]
        return img_t, mask_t


class SyntheticLeafDataset(Dataset):
    def __init__(self, length=64, image_size=64, seed=0, corrupt_prob=0.5):
        self.length = length
        self.image_size = image_size
        self.seed = seed
        self.corrupt_prob = corrupt_prob

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        r = np.random.default_rng(self.seed * 100003 + idx)
        s = self.image_size
        yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
        cy = s * (0.45 + 0.1 * r.random())
        cx = s * (0.45 + 0.1 * r.random())
        ry = s * (0.22 + 0.12 * r.random())
        rx = s * (0.16 + 0.10 * r.random())
        angle = r.uniform(0.0, np.pi)
        ca, sa = np.cos(angle), np.sin(angle)
        dy = (yy - cy) / ry
        dx = (xx - cx) / rx
        u = ca * dx + sa * dy
        v = -sa * dx + ca * dy
        dist = np.sqrt(u * u + v * v)

        leaf = dist <= 1.0
        inner = dist <= 0.80
        boundary = leaf & ~inner

        img = 0.12 + 0.08 * r.random((s, s)).astype(np.float32)
        img[leaf] = 0.45 + 0.12 * r.random((s, s)).astype(np.float32)[leaf]
        img[boundary] = 0.85
        img = np.clip(img, 0.0, 1.0).astype(np.float32)

        img_t = torch.from_numpy(img)[None]
        if self.corrupt_prob > 0:
            corruption = MixedCorruption(seed=int(r.integers(0, 2**31 - 1)))
            img_t = corruption(img_t)
        mask_t = torch.from_numpy(boundary.astype(np.float32))[None]
        return img_t, mask_t


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device):
    if device is None or str(device).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _run_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_count = 0
    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()
        n = images.shape[0]
        total_loss += float(loss.item()) * n
        total_count += n
    return total_loss / max(total_count, 1)


def _evaluate(model, loader, criterion, device, threshold, tolerance):
    model.eval()
    total_loss = 0.0
    total_count = 0
    metric_sums = {"dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0, "bf1": 0.0}
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            logits = model(images)
            loss = criterion(logits, masks)
            n = images.shape[0]
            total_loss += float(loss.item()) * n
            total_count += n
            batch_metrics = evaluate_batch(
                logits.detach().cpu(), masks.detach().cpu(),
                threshold=threshold, tolerance=tolerance,
            )
            for key in metric_sums:
                metric_sums[key] += batch_metrics[key] * n
    denom = max(total_count, 1)
    result = {key: value / denom for key, value in metric_sums.items()}
    result["loss"] = total_loss / denom
    return result


def run_training(
    data_dir=None,
    synthetic_demo=False,
    loss_name="bce_dice",
    batch_size=32,
    epochs=80,
    lr=5e-4,
    seed=0,
    patience=10,
    device="auto",
    save_dir="checkpoints",
    synthetic_size=64,
    num_workers=0,
    threshold=0.5,
    tolerance=2,
):
    set_seed(seed)
    dev = resolve_device(device)

    if synthetic_demo:
        val_size = max(1, synthetic_size // 4)
        train_size = max(1, synthetic_size - val_size)
        train_set = SyntheticLeafDataset(train_size, seed=seed)
        val_set = SyntheticLeafDataset(val_size, seed=seed + 1000)
    else:
        if not data_dir:
            raise ValueError("data_dir is required unless synthetic_demo=True")
        full_set = LeafContourDataset(data_dir, seed=seed)
        if len(full_set) < 2:
            train_set = full_set
            val_set = full_set
        else:
            val_size = max(1, len(full_set) // 5)
            train_size = len(full_set) - val_size
            train_set, val_set = torch.utils.data.random_split(
                full_set, [train_size, val_size],
                generator=torch.Generator().manual_seed(seed),
            )

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, drop_last=False,
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, drop_last=False,
    )

    model = UNet64(in_channels=1, base_channels=32, out_channels=1).to(dev)
    criterion = build_loss(loss_name)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_path = None
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        best_path = os.path.join(save_dir, f"best_{loss_name}.pt")

    history = []
    best_dice = -1.0
    wait = 0

    for epoch in range(1, int(epochs) + 1):
        train_loss = _run_epoch(model, train_loader, criterion, optimizer, dev)
        val_metrics = _evaluate(
            model, val_loader, criterion, dev, threshold, tolerance
        )
        record = {"epoch": epoch, "train_loss": train_loss, **val_metrics}
        history.append(record)
        print(
            f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} "
            f"| val_loss={val_metrics['loss']:.4f} "
            f"| dice={val_metrics['dice']:.4f} iou={val_metrics['iou']:.4f} "
            f"bf1={val_metrics['bf1']:.4f}"
        )

        if val_metrics["dice"] > best_dice + 1e-4:
            best_dice = val_metrics["dice"]
            wait = 0
            if best_path is not None:
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "loss_name": loss_name,
                        "epoch": epoch,
                        "metrics": val_metrics,
                    },
                    best_path,
                )
        else:
            wait += 1
            if patience is not None and patience > 0 and wait >= patience:
                print(f"Early stopping at epoch {epoch} (patience={patience})")
                break

    return {
        "history": history,
        "best_dice": best_dice,
        "best_checkpoint": best_path,
        "parameters": count_parameters(model),
        "device": str(dev),
    }


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train UNet64 leaf contour restoration under mixed corruption"
    )
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--synthetic-demo", action="store_true")
    parser.add_argument(
        "--loss", dest="loss_name", type=str, default="bce_dice",
        choices=["bce_dice", "focal_dice", "tversky"],
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--synthetic-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    epochs = args.epochs
    if args.synthetic_demo and epochs == 80:
        epochs = 2
    return run_training(
        data_dir=args.data_dir,
        synthetic_demo=args.synthetic_demo,
        loss_name=args.loss_name,
        batch_size=args.batch_size,
        epochs=epochs,
        lr=args.lr,
        seed=args.seed,
        patience=args.patience,
        device=args.device,
        save_dir=args.save_dir,
        synthetic_size=args.synthetic_size,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
