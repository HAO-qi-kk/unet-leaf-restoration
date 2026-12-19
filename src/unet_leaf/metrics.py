import numpy as np
import torch
import torch.nn.functional as F


def _to_4d(x):
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    x = x.float()
    if x.ndim == 2:
        return x.unsqueeze(0).unsqueeze(0)
    if x.ndim == 3:
        return x.unsqueeze(1)
    if x.ndim != 4:
        raise ValueError(f"Expected 2D-4D input, got shape {tuple(x.shape)}")
    return x


def _binary_masks(pred, target, threshold):
    p = _to_4d(pred) >= threshold
    t = _to_4d(target) > 0.5
    if p.shape != t.shape:
        raise ValueError(f"Shape mismatch: pred {tuple(p.shape)} vs target {tuple(t.shape)}")
    return p, t


def _avg(values):
    return float(sum(values) / len(values))


def dice_score(pred, target, threshold=0.5, eps=1e-6):
    p, t = _binary_masks(pred, target, threshold)
    scores = []
    for i in range(p.shape[0]):
        pi, ti = p[i].float(), t[i].float()
        inter = (pi * ti).sum()
        denom = pi.sum() + ti.sum()
        if float(denom) == 0.0:
            scores.append(torch.tensor(1.0, dtype=torch.float32))
        else:
            scores.append((2.0 * inter + eps) / (denom + eps))
    return _avg([float(s) for s in scores])


def iou_score(pred, target, threshold=0.5, eps=1e-6):
    p, t = _binary_masks(pred, target, threshold)
    scores = []
    for i in range(p.shape[0]):
        pi, ti = p[i].float(), t[i].float()
        inter = (pi * ti).sum()
        union = pi.sum() + ti.sum() - inter
        if float(union) == 0.0:
            scores.append(torch.tensor(1.0, dtype=torch.float32))
        else:
            scores.append((inter + eps) / (union + eps))
    return _avg([float(s) for s in scores])


def precision_recall(pred, target, threshold=0.5, eps=1e-6):
    p, t = _binary_masks(pred, target, threshold)
    precisions = []
    recalls = []
    for i in range(p.shape[0]):
        pi, ti = p[i], t[i]
        tp = (pi & ti).sum().float()
        fp = (pi & ~ti).sum().float()
        fn = (~pi & ti).sum().float()
        if float(tp + fp) > 0.0:
            precisions.append((tp + eps) / (tp + fp + eps))
        else:
            precisions.append(torch.tensor(1.0 if float(ti.sum()) == 0.0 else 0.0))
        if float(tp + fn) > 0.0:
            recalls.append((tp + eps) / (tp + fn + eps))
        else:
            recalls.append(torch.tensor(1.0 if float(pi.sum()) == 0.0 else 0.0))
    return _avg([float(v) for v in precisions]), _avg([float(v) for v in recalls])


def _dilate(mask, tolerance):
    if tolerance <= 0:
        return mask
    kernel = 2 * int(tolerance) + 1
    return F.max_pool2d(mask, kernel_size=kernel, stride=1, padding=tolerance) > 0.5


def boundary_f1(pred, target, threshold=0.5, tolerance=2, eps=1e-6):
    p, t = _binary_masks(pred, target, threshold)
    scores = []
    for i in range(p.shape[0]):
        pi, ti = p[i:i + 1].float(), t[i:i + 1].float()
        p_sum = pi.sum()
        t_sum = ti.sum()
        if float(p_sum) == 0.0 and float(t_sum) == 0.0:
            scores.append(torch.tensor(1.0))
            continue
        if float(p_sum) == 0.0 or float(t_sum) == 0.0:
            scores.append(torch.tensor(0.0))
            continue
        p_dil = _dilate(pi, tolerance)
        t_dil = _dilate(ti, tolerance)
        p_match = (pi * t_dil.float()).sum()
        t_match = (ti * p_dil.float()).sum()
        prec = (p_match + eps) / (p_sum + eps)
        rec = (t_match + eps) / (t_sum + eps)
        f1 = (2.0 * prec * rec + eps) / (prec + rec + eps)
        scores.append(f1)
    return _avg([float(s) for s in scores])


def evaluate_batch(logits, targets, threshold=0.5, tolerance=2):
    if isinstance(logits, np.ndarray):
        logits = torch.from_numpy(logits)
    probs = torch.sigmoid(logits.float())
    prec, rec = precision_recall(probs, targets, threshold=threshold)
    return {
        "dice": dice_score(probs, targets, threshold=threshold),
        "iou": iou_score(probs, targets, threshold=threshold),
        "precision": prec,
        "recall": rec,
        "bf1": boundary_f1(
            probs, targets, threshold=threshold, tolerance=tolerance
        ),
    }
