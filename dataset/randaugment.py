# copyright: https://github.com/ildoonet/pytorch-randaugment
# code in this file is adapted from rpmcruz/autoaugment
# https://github.com/rpmcruz/autoaugment/blob/master/transformations.py
# This code is a modified version of ildoonet's RandAugment, used for FixMatch-style augmentation.
#
# Compatibility tweaks for torch==1.8.1 (+cu11) environments:
# - Make torch an optional dependency (this file does not require torch unless Tensor inputs are provided)
# - Be robust to PIL/Pillow API variations (AFFINE constant fallback)
# - Accept PIL.Image inputs (recommended) and optionally torch.Tensor / numpy.ndarray inputs.

import random

import PIL
import PIL.ImageOps
import PIL.ImageEnhance
import PIL.ImageDraw
import numpy as np
from PIL import Image

# torch is optional here; importing it unconditionally can break lightweight CPU-only setups
# or environments where torch is installed differently.
try:
    import torch  # noqa: F401
except Exception:
    torch = None


def _get_affine_const():
    """Return a Pillow affine transform constant across Pillow versions."""
    # Older Pillow exposes Image.AFFINE; newer also supports Image.Transform.AFFINE.
    if hasattr(PIL.Image, "AFFINE"):
        return PIL.Image.AFFINE
    # Fallback for some Pillow builds
    return getattr(getattr(PIL.Image, "Transform", PIL.Image), "AFFINE")


_AFFINE = _get_affine_const()


def _to_pil(img):
    """Ensure input is a PIL.Image.Image. Supports PIL, numpy array, and torch tensor (optional)."""
    if isinstance(img, Image.Image):
        return img

    # torch Tensor: expect CHW or HWC, uint8 or float in [0,1]
    if torch is not None and hasattr(torch, "Tensor") and isinstance(img, torch.Tensor):
        x = img.detach().cpu()
        if x.ndim == 3 and x.shape[0] in (1, 3):  # CHW
            x = x.permute(1, 2, 0)
        x = x.numpy()
        img = x  # fall through to numpy handling

    if isinstance(img, np.ndarray):
        arr = img
        if arr.ndim == 2:  # grayscale
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            return Image.fromarray(arr, mode="L")

        if arr.ndim == 3:
            # If float, assume [0,1] or [0,255]
            if arr.dtype != np.uint8:
                if arr.max() <= 1.0:
                    arr = (arr * 255.0)
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            # If last dim is 1, squeeze to L
            if arr.shape[2] == 1:
                return Image.fromarray(arr[:, :, 0], mode="L")
            return Image.fromarray(arr)

    raise TypeError(f"RandAugment expects PIL.Image (recommended), numpy.ndarray, or torch.Tensor; got {type(img)}")


def AutoContrast(img, _):
    return PIL.ImageOps.autocontrast(img)


def Brightness(img, v):
    assert v >= 0.0
    return PIL.ImageEnhance.Brightness(img).enhance(v)


def Color(img, v):
    assert v >= 0.0
    return PIL.ImageEnhance.Color(img).enhance(v)


def Contrast(img, v):
    assert v >= 0.0
    return PIL.ImageEnhance.Contrast(img).enhance(v)


def Equalize(img, _):
    return PIL.ImageOps.equalize(img)


def Invert(img, _):
    return PIL.ImageOps.invert(img)


def Identity(img, _):
    return img


def Posterize(img, v):  # [4, 8]
    v = int(v)
    v = max(1, v)
    return PIL.ImageOps.posterize(img, v)


def Rotate(img, v):  # [-30, 30]
    return img.rotate(v)


def Sharpness(img, v):  # [0.1, 1.9]
    assert v >= 0.0
    return PIL.ImageEnhance.Sharpness(img).enhance(v)


def ShearX(img, v):  # [-0.3, 0.3]
    return img.transform(img.size, _AFFINE, (1, v, 0, 0, 1, 0))


def ShearY(img, v):  # [-0.3, 0.3]
    return img.transform(img.size, _AFFINE, (1, 0, 0, v, 1, 0))


def TranslateX(img, v):  # percentage: [-0.3, 0.3]
    v = v * img.size[0]
    return img.transform(img.size, _AFFINE, (1, 0, v, 0, 1, 0))


def TranslateXabs(img, v):  # pixels
    return img.transform(img.size, _AFFINE, (1, 0, v, 0, 1, 0))


def TranslateY(img, v):  # percentage: [-0.3, 0.3]
    v = v * img.size[1]
    return img.transform(img.size, _AFFINE, (1, 0, 0, 0, 1, v))


def TranslateYabs(img, v):  # pixels
    return img.transform(img.size, _AFFINE, (1, 0, 0, 0, 1, v))


def Solarize(img, v):  # [0, 256]
    assert 0 <= v <= 256
    return PIL.ImageOps.solarize(img, v)


def Cutout(img, v):  # percentage: [0, 0.5]
    assert 0.0 <= v <= 0.5
    if v <= 0.0:
        return img
    v = v * img.size[0]
    return CutoutAbs(img, v)


def CutoutAbs(img, v):
    if v < 0:
        return img
    w, h = img.size
    x0 = np.random.uniform(w)
    y0 = np.random.uniform(h)

    x0 = int(max(0, x0 - v / 2.0))
    y0 = int(max(0, y0 - v / 2.0))
    x1 = min(w, x0 + v)
    y1 = min(h, y0 + v)

    xy = (x0, y0, x1, y1)
    color = (125, 123, 114)
    img = img.copy()
    PIL.ImageDraw.Draw(img).rectangle(xy, color)
    return img


def augment_list():
    return [
        (AutoContrast, 0, 1),
        (Brightness, 0.05, 0.95),
        (Color, 0.05, 0.95),
        (Contrast, 0.05, 0.95),
        (Equalize, 0, 1),
        (Identity, 0, 1),
        (Posterize, 4, 8),
        (Rotate, -30, 30),
        (Sharpness, 0.05, 0.95),
        (ShearX, -0.3, 0.3),
        (ShearY, -0.3, 0.3),
        (Solarize, 0, 256),
        (TranslateX, -0.3, 0.3),
        (TranslateY, -0.3, 0.3),
    ]


class RandAugment:
    def __init__(self, n, m):
        self.n = int(n)
        self.m = m  # kept for API compatibility; not used (FixMatch legacy)
        self.augment_list = augment_list()

    def __call__(self, img):
        img = _to_pil(img)
        ops = random.choices(self.augment_list, k=self.n)
        for op, min_val, max_val in ops:
            val = min_val + float(max_val - min_val) * random.random()
            img = op(img, val)
        cutout_val = random.random() * 0.5
        img = Cutout(img, cutout_val)  # FixMatch-style cutout
        return img


if __name__ == "__main__":
    randaug = RandAugment(3, 5)
    print(randaug)
    for item in randaug.augment_list:
        print(item)
