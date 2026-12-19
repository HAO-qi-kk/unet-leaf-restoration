import numpy as np
import torch


def _make_rng(rng):
    if rng is None:
        return np.random.default_rng()
    if isinstance(rng, (int, np.integer)):
        return np.random.default_rng(int(rng))
    return rng


def _randint(rng, low, high):
    if hasattr(rng, "integers"):
        return int(rng.integers(low, high))
    return int(rng.randint(low, high))


def _uniform01(rng, shape):
    if hasattr(rng, "uniform"):
        return rng.uniform(0.0, 1.0, size=shape)
    return rng.rand(*shape)


def _is_torch(x):
    return isinstance(x, torch.Tensor)


def _copy(img):
    return img.clone() if _is_torch(img) else np.array(img, copy=True)


def _assign_patch(img, y, x, ph, pw, values):
    if _is_torch(img):
        patch = torch.as_tensor(values, dtype=img.dtype, device=img.device)
        img[..., y : y + ph, x : x + pw] = patch
    else:
        img[..., y : y + ph, x : x + pw] = values.astype(img.dtype)


def _assign_mask(img, mask, value):
    if _is_torch(img):
        flat = img.reshape(-1, img.shape[-2], img.shape[-1])
        flat[:, mask] = value
        img.copy_(flat.reshape(img.shape))
    else:
        flat = img.reshape(-1, img.shape[-2], img.shape[-1])
        flat[:, mask] = value


def _clamp(img):
    if _is_torch(img):
        return img.clamp(0.0, 1.0)
    return np.clip(img, 0.0, 1.0)


def apply_mosaic_patch(img, patch_size_range=(12, 24), rng=None):
    r = _make_rng(rng)
    out = _copy(img)
    h, w = out.shape[-2], out.shape[-1]
    low, high = int(patch_size_range[0]), int(patch_size_range[1])
    ph = min(max(_randint(r, low, high + 1), 1), h)
    pw = min(max(_randint(r, low, high + 1), 1), w)
    y = _randint(r, 0, h - ph + 1)
    x = _randint(r, 0, w - pw + 1)

    if _uniform01(r, ()) < 0.5:
        noise = _uniform01(r, (ph, pw))
    else:
        noise = r.choice(np.array([0.0, 1.0]), size=(ph, pw))
    noise = np.clip(np.asarray(noise, dtype=np.float32), 0.0, 1.0)
    _assign_patch(out, y, x, ph, pw, noise)
    return _clamp(out)


def apply_circular_occlusion(img, radius_range=(8, 16), fill_value=1.0, rng=None):
    r = _make_rng(rng)
    out = _copy(img)
    h, w = out.shape[-2], out.shape[-1]
    low, high = int(radius_range[0]), int(radius_range[1])
    radius = min(max(_randint(r, low, high + 1), 1), max(h, w))
    cy = _randint(r, 0, h)
    cx = _randint(r, 0, w)
    yy, xx = np.ogrid[:h, :w]
    mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius**2
    _assign_mask(out, mask, fill_value)
    return _clamp(out)


class MixedCorruption:
    def __init__(self, mosaic_prob=0.5, seed=None, patch_size_range=(12, 24),
                 radius_range=(8, 16), fill_value=1.0):
        self.mosaic_prob = mosaic_prob
        self.seed = seed
        self.patch_size_range = patch_size_range
        self.radius_range = radius_range
        self.fill_value = fill_value
        self.rng = np.random.default_rng(seed)

    def __call__(self, img):
        out = img
        if float(self.rng.random()) < self.mosaic_prob:
            out = apply_mosaic_patch(
                out, patch_size_range=self.patch_size_range, rng=self.rng
            )
            if float(self.rng.random()) < 0.25:
                out = apply_circular_occlusion(
                    out,
                    radius_range=self.radius_range,
                    fill_value=self.fill_value,
                    rng=self.rng,
                )
        else:
            out = apply_circular_occlusion(
                out,
                radius_range=self.radius_range,
                fill_value=self.fill_value,
                rng=self.rng,
            )
        return _clamp(out)
