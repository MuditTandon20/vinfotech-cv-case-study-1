"""Appearance measures used by the component checks.

Three measures, each chosen for a specific kind of part:

* ``rot_similarity`` - rotation-invariant, illumination-normalised correlation.
  Gears, circlips, nuts and hex screw heads can sit at ANY rotation, so a
  circular patch is unwrapped into polar coordinates (rows = angle,
  columns = radius).  Rotating the part becomes a circular shift along the
  angle axis, so we correlate against the reference for every shift at once
  with an FFT and keep the best.  Each patch is normalised to zero mean / unit
  variance, which cancels brightness and contrast changes.

* ``fixed_similarity`` - ordinary normalised cross-correlation for parts whose
  orientation is fixed relative to the plate (cable connector).

* ``plate_fraction`` - fraction of pixels in a region that look like bare base
  plate (blue).  Used where a part is mostly hidden under rotating gears
  (bearing blocks, motor body): what matters is that *something* grey covers
  the plate there.
"""
from __future__ import annotations

import cv2
import numpy as np

N_ANGLES = 128
B_SCALE = 8.0      # b* (yellow-blue) is mixed in with a fixed scale so flat grey parts don't amplify noise
B_WEIGHT = 0.5


def to_lab(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)


def crop_safe(img: np.ndarray, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    H, W = img.shape[:2]
    if x0 >= 0 and y0 >= 0 and x0 + w <= W and y0 + h <= H:
        return img[y0:y0 + h, x0:x0 + w]
    pad = max(-x0, -y0, x0 + w - W, y0 + h - H, 0) + 1
    big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    return big[y0 + pad:y0 + pad + h, x0 + pad:x0 + pad + w]


# --------------------------------------------------------------------------- #
# Rotation-invariant polar correlation
# --------------------------------------------------------------------------- #
def angle_keep_mask(angles) -> np.ndarray | None:
    """Rows of the polar image to keep, for an angular window [from, to] in degrees
    (0 = +x / right, increasing clockwise as image y points down)."""
    if not angles:
        return None
    a0, a1 = angles
    deg = np.arange(N_ANGLES) * 360.0 / N_ANGLES
    rel = (deg - a0) % 360.0
    return rel <= ((a1 - a0) % 360.0)


def polar_patch(lab: np.ndarray, cx: float, cy: float, r_in: int, r_out: int, keep=None):
    """Polar unwrap of an annulus.

    Returns (patch, profile):
      patch   - (N_ANGLES, 2*(r_out-r_in)) zero-mean / unit-norm L* and b* image
      profile - mean L* and b* per radius (the part's radial "signature")
    `keep` (bool per angle row) excludes angular sectors that are known to be
    occluded by other, independently rotating parts."""
    R = int(r_out)
    x0, y0 = int(round(cx)) - R - 1, int(round(cy)) - R - 1
    crop = crop_safe(lab, x0, y0, 2 * R + 3, 2 * R + 3)
    pol = cv2.warpPolar(crop, (R, N_ANGLES), (cx - x0, cy - y0), R, cv2.WARP_POLAR_LINEAR)
    pol = pol[:, int(r_in):R]
    L = pol[:, :, 0]
    b = pol[:, :, 2]
    sel = keep if keep is not None else slice(None)
    profile = np.concatenate([L[sel].mean(0), B_WEIGHT * b[sel].mean(0)]).astype(np.float32)
    L = (L - L[sel].mean()) / (L[sel].std() + 1e-3)
    b = B_WEIGHT * (b - b[sel].mean()) / max(float(b[sel].std()), B_SCALE)
    out = np.concatenate([L, b], axis=1)
    if keep is not None:
        out[~keep] = 0.0
    return (out / (np.linalg.norm(out) + 1e-6)).astype(np.float32), profile


def profile_similarity(prof: np.ndarray, ref: np.ndarray) -> float:
    """Correlation of radial profiles, penalised if contrast collapses or explodes.

    Brightness offsets cancel (mean removed).  A missing part usually leaves a
    much flatter profile, so if the candidate has less than half (or more than
    double) the reference's contrast the score is scaled down accordingly."""
    a = prof - prof.mean()
    r = ref - ref.mean()
    na, nr = np.linalg.norm(a), np.linalg.norm(r)
    if na < 1e-6 or nr < 1e-6:
        return 0.0
    ncc = float(a @ r) / (na * nr)
    ratio = na / nr
    return ncc * min(1.0, ratio / 0.5, 2.0 / ratio)


def polar_fft(patch: np.ndarray) -> np.ndarray:
    return np.conj(np.fft.rfft(patch, axis=0)).astype(np.complex64)


def rot_similarity(patch: np.ndarray, ref_fft: np.ndarray, max_rot_deg: float = 180.0) -> float:
    """Max normalised correlation over rotations up to +-max_rot_deg (1 = identical).

    Freely rotating parts (gears, hex heads) use 180 (= any rotation); parts with
    a fixed orientation on the plate use a small value."""
    F = np.fft.rfft(patch, axis=0) * ref_fft
    corr = np.fft.irfft(F, n=N_ANGLES, axis=0).sum(1)
    if max_rot_deg < 180.0:
        k = int(np.ceil(max_rot_deg * N_ANGLES / 360.0))
        corr = np.concatenate([corr[:k + 1], corr[-k:]]) if k > 0 else corr[:1]
    return float(corr.max())


# --------------------------------------------------------------------------- #
# Fixed-orientation template correlation
# --------------------------------------------------------------------------- #
def gray(lab: np.ndarray) -> np.ndarray:
    return lab[:, :, 0]


def fixed_similarity_map(lab: np.ndarray, rect, template: np.ndarray, radius: int):
    """TM_CCOEFF_NORMED of `template` over the rect shifted by up to `radius` px.

    Returns (score_map, origin) where score_map[j, i] is the score for offset
    (i - radius, j - radius)."""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    search = crop_safe(gray(lab), x0 - radius, y0 - radius, w + 2 * radius, h + 2 * radius)
    return cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)


# --------------------------------------------------------------------------- #
# Plate coverage
# --------------------------------------------------------------------------- #
def plate_mask(bgr: np.ndarray) -> np.ndarray:
    """Pixels that look like bare (possibly shadowed) blue base plate."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (97, 45, 40), (118, 255, 255))


def annulus_mask(shape, cx, cy, r_in, r_out) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    cv2.circle(m, (int(round(cx)), int(round(cy))), int(r_out), 255, -1)
    if r_in > 0:
        cv2.circle(m, (int(round(cx)), int(round(cy))), int(r_in), 0, -1)
    return m
