"""Registration: map any input image into a canonical, plate-aligned frame.

The blue base plate is a large, high-contrast rectangle of known size, so it is
the most reliable anchor available: it does not depend on any other component
being present.  We find it by colour, fit a rotated rectangle and compute the
rigid transform (rotation + translation) that maps it onto a fixed canonical
rectangle.  Scale is fixed (the camera is fixed), so the plate size is also a
sanity check: a plate of the wrong size means alignment cannot be trusted.
"""
from __future__ import annotations

import cv2
import numpy as np

# Canonical frame: plate (approx. 1287 x 895 px) centred in a 1400 x 1000 canvas.
CANVAS_W, CANVAS_H = 1400, 1000
PLATE_W, PLATE_H = 1287.0, 895.3
CANON_CENTER = (CANVAS_W / 2.0, CANVAS_H / 2.0)

# HSV range of the blue-grey anodised plate.
PLATE_HSV_LO = (95, 40, 60)
PLATE_HSV_HI = (120, 255, 255)


class AlignmentError(RuntimeError):
    pass


def find_plate(img: np.ndarray):
    """Return (center, (w, h), angle_deg, area) of the base plate, w >= h, |angle| <= 45."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, PLATE_HSV_LO, PLATE_HSV_HI)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise AlignmentError("base plate not found (no blue region)")
    c = max(contours, key=cv2.contourArea)
    (cx, cy), (w, h), ang = cv2.minAreaRect(c)
    if w < h:  # normalise so that w is the long side
        w, h = h, w
        ang -= 90.0
    while ang > 45:
        ang -= 90
    while ang < -45:
        ang += 90
    return (cx, cy), (w, h), ang, cv2.contourArea(c)


def plate_transform(img: np.ndarray) -> tuple[np.ndarray, dict]:
    """2x3 matrix mapping image -> canonical frame, plus diagnostics."""
    (cx, cy), (w, h), ang, area = find_plate(img)
    info = {"plate_center": (cx, cy), "plate_size": (w, h), "plate_angle": ang, "plate_area": area}
    # Plate must be roughly the expected size, otherwise it is missing / occluded / wrong part.
    if abs(w - PLATE_W) > 0.06 * PLATE_W or abs(h - PLATE_H) > 0.06 * PLATE_H:
        raise AlignmentError(f"base plate has unexpected size {w:.0f}x{h:.0f} px")
    # Rotate about plate centre by -ang, then translate plate centre to canvas centre.
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    M[0, 2] += CANON_CENTER[0] - cx
    M[1, 2] += CANON_CENTER[1] - cy
    return M, info


def warp(img: np.ndarray, M: np.ndarray) -> np.ndarray:
    return cv2.warpAffine(img, M, (CANVAS_W, CANVAS_H), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def plate_rect_canonical():
    """Axis-aligned plate rectangle in canonical coordinates (x0, y0, x1, y1)."""
    return (CANON_CENTER[0] - PLATE_W / 2, CANON_CENTER[1] - PLATE_H / 2,
            CANON_CENTER[0] + PLATE_W / 2, CANON_CENTER[1] + PLATE_H / 2)


def align(img: np.ndarray):
    """Warp `img` into the canonical frame.  Returns (aligned, M, info)."""
    M, info = plate_transform(img)
    return warp(img, M), M, info
