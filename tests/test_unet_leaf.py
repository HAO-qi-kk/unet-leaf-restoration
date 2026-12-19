import math

import numpy as np
import pytest
import torch

from unet_leaf.corruptions import (
    MixedCorruption,
    apply_circular_occlusion,
    apply_mosaic_patch,
)
from unet_leaf.losses import (
    BCEDiceLoss,
    FocalDiceLoss,
    TverskyLoss,
    build_loss,
)
from unet_leaf.metrics import (
    boundary_f1,
    dice_score,
    evaluate_batch,
    iou_score,
    precision_recall,
)
from unet_leaf.model import UNet64, count_parameters
from unet_leaf.train import run_training


def test_unet64_forward_backward():
    torch.manual_seed(0)
    model = UNet64()
    assert count_parameters(model) > 0
    x = torch.randn(2, 1, 64, 64)
    out = model(x)
    assert out.shape == (2, 1, 64, 64)
    loss = out.mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert len(grads) > 0
    for grad in grads:
        assert grad is not None
        assert torch.isfinite(grad).all()


@pytest.mark.parametrize("name", ["bce_dice", "focal_dice", "tversky"])
def test_losses_finite_and_gradients(name):
    torch.manual_seed(1)
    logits = torch.randn(2, 1, 64, 64, requires_grad=True)
    targets = (torch.rand(2, 1, 64, 64) > 0.5).float()
    criterion = build_loss(name)
    loss = criterion(logits, targets)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


def test_loss_classes_and_invalid_name():
    assert isinstance(build_loss("bce_dice"), BCEDiceLoss)
    assert isinstance(build_loss("focal_dice"), FocalDiceLoss)
    assert isinstance(build_loss("tversky"), TverskyLoss)
    tversky = TverskyLoss(alpha=0.3, beta=0.7)
    assert tversky.alpha == 0.3 and tversky.beta == 0.7
    with pytest.raises(ValueError):
        build_loss("unknown")


def test_corruptions_torch_and_numpy():
    rng = np.random.default_rng(0)
    base_np = rng.random((64, 64)).astype(np.float32)
    base_t = torch.from_numpy(base_np.copy())[None]

    for img in (base_t, base_np):
        out = apply_mosaic_patch(img, rng=np.random.default_rng(1))
        assert out.shape == img.shape
        assert out.dtype == img.dtype
        lo = float(out.min())
        hi = float(out.max())
        assert 0.0 <= lo and hi <= 1.0
        assert not torch.equal(out, img) if torch.is_tensor(img) else not np.array_equal(out, img)

    zeros_t = torch.zeros(1, 1, 64, 64)
    occ = apply_circular_occlusion(zeros_t, rng=np.random.default_rng(2))
    assert occ.shape == zeros_t.shape
    assert occ.dtype == zeros_t.dtype
    assert float(occ.min()) >= 0.0 and float(occ.max()) <= 1.0
    assert float(occ.max()) == 1.0
    assert float(occ.min()) == 0.0

    zeros_np = np.zeros((64, 64), dtype=np.float32)
    occ_np = apply_circular_occlusion(zeros_np, radius_range=(4, 6),
                                      fill_value=1.0,
                                      rng=np.random.default_rng(2))
    assert occ_np.shape == zeros_np.shape
    assert occ_np.dtype == zeros_np.dtype
    assert occ_np.max() == 1.0 and occ_np.min() == 0.0

    transform = MixedCorruption(mosaic_prob=0.5, seed=7)
    for i in range(6):
        img_t = torch.from_numpy(rng.random((1, 1, 64, 64)).astype(np.float32))
        out_t = transform(img_t)
        assert out_t.shape == img_t.shape
        assert out_t.dtype == img_t.dtype
        assert float(out_t.min()) >= 0.0 and float(out_t.max()) <= 1.0
        assert not torch.equal(out_t, img_t)

    transform_np = MixedCorruption(mosaic_prob=0.5, seed=11)
    img_np = rng.random((64, 64)).astype(np.float32)
    out_np = transform_np(img_np)
    assert out_np.shape == img_np.shape
    assert out_np.dtype == img_np.dtype
    assert out_np.min() >= 0.0 and out_np.max() <= 1.0
    assert not np.array_equal(out_np, img_np)


def test_metrics_perfect_match_and_zero_edge_cases():
    target = torch.zeros(1, 1, 64, 64)
    target[:, :, 10:54, 32] = 1.0
    target[:, :, 32, 10:54] = 1.0
    pred = target.clone()

    assert dice_score(pred, target) == pytest.approx(1.0, abs=1e-5)
    assert iou_score(pred, target) == pytest.approx(1.0, abs=1e-5)
    prec, rec = precision_recall(pred, target)
    assert prec == pytest.approx(1.0, abs=1e-5)
    assert rec == pytest.approx(1.0, abs=1e-5)
    assert boundary_f1(pred, target) == pytest.approx(1.0, abs=1e-5)

    empty = torch.zeros(1, 1, 64, 64)
    for fn in (dice_score, iou_score, boundary_f1):
        value = fn(empty, empty)
        assert math.isfinite(value)
        assert value == pytest.approx(1.0, abs=1e-5)
    p, r = precision_recall(empty, empty)
    assert math.isfinite(p) and math.isfinite(r)
    assert p == pytest.approx(1.0, abs=1e-5)
    assert r == pytest.approx(1.0, abs=1e-5)

    for fn in (dice_score, iou_score, boundary_f1):
        value = fn(empty, target)
        assert math.isfinite(value)
        value2 = fn(target, empty)
        assert math.isfinite(value2)


def test_boundary_f1_tolerance_shift():
    target = torch.zeros(1, 1, 64, 64)
    target[:, :, 32, 16:48] = 1.0
    shifted = torch.zeros_like(target)
    shifted[:, :, 33, 16:48] = 1.0

    bf1_tol = boundary_f1(shifted, target, tolerance=2)
    assert math.isfinite(bf1_tol)
    assert bf1_tol > 0.9
    bf1_strict = boundary_f1(shifted, target, tolerance=0)
    assert bf1_strict < bf1_tol


def test_evaluate_batch():
    target = torch.zeros(2, 1, 64, 64)
    target[:, :, 20:44, 20:44] = 1.0
    logits = torch.where(target > 0.5, 10.0, -10.0)
    metrics = evaluate_batch(logits, target)
    assert set(metrics.keys()) == {"dice", "iou", "precision", "recall", "bf1"}
    for value in metrics.values():
        assert math.isfinite(value)
        assert 0.0 <= value <= 1.0
    assert metrics["dice"] > 0.99
    assert metrics["iou"] > 0.99
    assert metrics["bf1"] > 0.99


def test_synthetic_training_smoke(tmp_path):
    result = run_training(
        synthetic_demo=True,
        loss_name="bce_dice",
        batch_size=8,
        epochs=1,
        lr=1e-3,
        seed=0,
        patience=10,
        device="cpu",
        save_dir=str(tmp_path),
        synthetic_size=12,
        num_workers=0,
    )
    assert len(result["history"]) == 1
    record = result["history"][0]
    assert math.isfinite(record["train_loss"])
    assert math.isfinite(record["loss"])
    for key in ("dice", "iou", "precision", "recall", "bf1"):
        assert math.isfinite(record[key])
    assert result["parameters"] > 0
