"""Synthetic labelled images made from a good reference.

No labelled faults are provided, so to measure whether each component can be
caught (and to set its decision threshold) we fabricate them:

  missing_<part>  - the part's footprint is removed: in-painted from its
                    surroundings, or for flat parts lying on the plate (bearing
                    blocks) filled with bare-plate colour.  This is a proxy for
                    a real missing part, not ground truth.
  moved_<part>    - the part's pixels are cut out and pasted ~0.8 x its
                    misplace-search radius away (so a 'misplaced' case).
  good_*          - the good image rotated +-4 deg + shifted, globally
                    brightened / darkened, or lit with a gradient (directional
                    light).  These must still be judged OK.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import checks as K

# Concentric parts that physically leave with their parent.
CHILDREN = {
    "Idler gear": ["Circlip on idler gear"],
    "Compound gear": ["Circlip on compound gear"],
    "Large brass output gear": ["Washer + nut on output gear"],
    "Motor on mounting plate": ["Pinion gear on motor"],
    "Bearing block (compound gear)": ["Bearing-block screw (compound, top)", "Bearing-block screw (compound, bottom)"],
    "Bearing block (idler gear)": ["Bearing-block screw (idler, top)", "Bearing-block screw (idler, bottom)"],
}


def part_mask(c: K.Component, shape, Minv, dx=0.0, dy=0.0, grow=4) -> np.ndarray:
    """Footprint of a component (canonical geometry) drawn in ORIGINAL image coordinates."""
    from .align import CANVAS_H, CANVAS_W
    canon = np.zeros((CANVAS_H, CANVAS_W), np.uint8)
    for kind, g in c.shapes(dx, dy):
        if kind == "circle":
            cx, cy, r = g
            cv2.circle(canon, (int(round(cx)), int(round(cy))), int(r + grow), 255, -1)
        else:
            x0, y0, x1, y1 = g
            cv2.rectangle(canon, (int(x0 - grow), int(y0 - grow)), (int(x1 + grow), int(y1 + grow)), 255, -1)
    return cv2.warpAffine(canon, Minv, (shape[1], shape[0]), flags=cv2.INTER_NEAREST)


def inpaint(img, mask):
    small = cv2.resize(img, None, fx=0.5, fy=0.5)
    msmall = cv2.resize(mask, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)
    filled = cv2.resize(cv2.inpaint(small, msmall, 7, cv2.INPAINT_TELEA), (img.shape[1], img.shape[0]))
    out = img.copy()
    out[mask > 0] = filled[mask > 0]
    return out


def fill_plate(img, mask):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    plate = cv2.inRange(hsv, (97, 45, 40), (118, 255, 255))
    colour = np.median(img[plate > 0], axis=0).astype(np.uint8)
    out = img.copy()
    out[mask > 0] = colour
    return out


def move(img, mask, shift):
    T = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    moved_px = cv2.warpAffine(img, T, (img.shape[1], img.shape[0]))
    moved_mask = cv2.warpAffine(mask, T, (img.shape[1], img.shape[0]), flags=cv2.INTER_NEAREST)
    out = inpaint(img, mask)
    out[moved_mask > 0] = moved_px[moved_mask > 0]
    return out


def good_variants(img):
    h, w = img.shape[:2]
    out = []
    for ang, sh in ((-4, (12, -9)), (4, (-10, 7))):
        R = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        R[:, 2] += sh
        out.append((f"good_rot{ang:+d}", cv2.warpAffine(img, R, (w, h), borderMode=cv2.BORDER_REPLICATE)))
    for gain, bias in ((0.85, -5), (1.12, 8)):
        out.append((f"good_light{gain}", cv2.convertScaleAbs(img, alpha=gain, beta=bias)))
    ramp = np.linspace(0.82, 1.15, w, dtype=np.float32)[None, :, None]
    out.append(("good_gradient", np.clip(img.astype(np.float32) * ramp, 0, 255).astype(np.uint8)))
    return out


def make_faults(img, comps: list[K.Component], prepared: K.Prepared | None = None):
    """Yield (tag, image, expected_failing_component_names)."""
    p = prepared or K.prepare(img)
    Minv = cv2.invertAffineTransform(p.M)
    by_name = {c.name: c for c in comps}
    for c in comps:
        if c.kind == "plate":
            continue
        kids = [k for k in CHILDREN.get(c.name, []) if k in by_name]
        mask = part_mask(c, img.shape, Minv)
        if c.kind != "coverage":
            for k in kids:
                mask |= part_mask(by_name[k], img.shape, Minv)
        removed = fill_plate(img, mask) if c.kind == "coverage" else inpaint(img, mask)
        tag = c.name.replace(" ", "_").replace("/", "-")
        yield "missing_" + tag, removed, [c.name] + kids
        if c.kind in ("rot", "fixed") and c.misplace_search >= 30:
            d = int(0.8 * c.misplace_search)
            m = part_mask(c, img.shape, Minv, grow=2)
            for k in kids:
                m |= part_mask(by_name[k], img.shape, Minv, grow=2)
            yield "moved_" + tag, move(img, m, (d, d // 2)), [c.name] + kids
    for tag, im in good_variants(img):
        yield tag, im, []
