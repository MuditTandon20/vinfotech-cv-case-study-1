"""Draw inspection results on the ORIGINAL image."""
from __future__ import annotations

import cv2
import numpy as np

from . import checks as K

GREEN = (60, 200, 60)
RED = (40, 40, 235)
ORANGE = (0, 165, 255)
WHITE = (255, 255, 255)
DARK = (30, 30, 30)


def _to_orig(Minv, x, y):
    return Minv @ np.array([x, y, 1.0])


def _draw_shape(img, Minv, comp: K.Component, dx, dy, colour, thick):
    for kind, g in comp.shapes(dx, dy):
        if kind == "circle":
            cx, cy, r = g
            ox, oy = _to_orig(Minv, cx, cy)
            cv2.circle(img, (int(round(ox)), int(round(oy))), int(round(r)), colour, thick, cv2.LINE_AA)
        else:
            x0, y0, x1, y1 = g
            pts = np.array([_to_orig(Minv, x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
            cv2.polylines(img, [pts.astype(np.int32)], True, colour, thick, cv2.LINE_AA)


def _anchor(Minv, comp: K.Component, dx, dy):
    kind, g = comp.shapes(dx, dy)[0]
    if kind == "circle":
        cx, cy, r = g
        return _to_orig(Minv, cx + 0.71 * r, cy - 0.71 * r)
    x0, y0, x1, _ = g
    return _to_orig(Minv, x1, y0)


def annotate(img: np.ndarray, p: K.Prepared, results: list[K.Result], title: str) -> np.ndarray:
    Minv = cv2.invertAffineTransform(p.M)
    canvas = img.copy()
    h, w = canvas.shape[:2]
    ok = all(r.status == K.PRESENT for r in results)

    # Base plate outline
    from .align import plate_rect_canonical
    x0, y0, x1, y1 = plate_rect_canonical()
    pts = np.array([_to_orig(Minv, x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
    plate_res = next((r for r in results if r.component and r.component.kind == "plate"), None)
    cv2.polylines(canvas, [pts.astype(np.int32)], True,
                  GREEN if plate_res is None or plate_res.status == K.PRESENT else RED, 2, cv2.LINE_AA)

    # Components: draw big parts first so small ones stay visible on top
    order = sorted([r for r in results if r.component and r.component.kind != "plate"],
                   key=lambda r: -max(g[-1] if k == "circle" else 30 for k, g in r.component.shapes()))
    numbered = {id(r): i + 1 for i, r in enumerate(r for r in results if r.component and r.component.kind != "plate")}
    for r in order:
        c = r.component
        if r.status == K.PRESENT:
            _draw_shape(canvas, Minv, c, *r.found_at, GREEN, 3)
        elif r.status == K.MISSING:
            _draw_shape(canvas, Minv, c, *r.found_at, RED, 4)
        else:  # misplaced: red where it should be, orange where it was found, arrow between
            ex, ey = c.expected
            _draw_shape(canvas, Minv, c, ex, ey, RED, 4)
            _draw_shape(canvas, Minv, c, *r.found_at, ORANGE, 3)
            a = _anchor(Minv, c, ex, ey)
            b = _anchor(Minv, c, *r.found_at)
            cv2.arrowedLine(canvas, tuple(int(v) for v in a), tuple(int(v) for v in b), ORANGE, 2, cv2.LINE_AA)
    for r in order:  # number tags on top of everything
        ax, ay = _anchor(Minv, r.component, *r.found_at)
        col = GREEN if r.status == K.PRESENT else RED
        _tag(canvas, str(numbered[id(r)]), int(ax), int(ay), col)

    # Side panel with the checklist
    panel_w = 560
    panel = np.full((h, panel_w, 3), 245, np.uint8)
    verdict = "OK" if ok else "NOT OK"
    cv2.rectangle(panel, (0, 0), (panel_w, 70), GREEN if ok else RED, -1)
    cv2.putText(panel, verdict, (20, 52), cv2.FONT_HERSHEY_DUPLEX, 1.6, WHITE, 3, cv2.LINE_AA)
    cv2.putText(panel, title[:34], (220, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
    y = 100
    line_h = max(22, min(44, (h - 140) // max(1, len(results))))
    for r in results:
        if r.component and r.component.kind == "plate":
            label, n = r.name, "-"
        else:
            label, n = r.name, str(numbered[id(r)])
        col = GREEN if r.status == K.PRESENT else (ORANGE if r.status == K.MISPLACED else RED)
        cv2.circle(panel, (22, y - 6), 8, col, -1, cv2.LINE_AA)
        cv2.putText(panel, f"{n:>2} {label}", (38, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, DARK, 1, cv2.LINE_AA)
        if r.status != K.PRESENT:
            cv2.putText(panel, r.status, (panel_w - 115, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)
        y += line_h
    cv2.putText(panel, "green = present   red = missing / misplaced", (14, h - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, DARK, 1, cv2.LINE_AA)
    cv2.putText(panel, "orange = where a misplaced part was found", (14, h - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, DARK, 1, cv2.LINE_AA)
    return np.hstack([canvas, panel])


def _tag(img, text, x, y, colour):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    x = int(np.clip(x, 0, img.shape[1] - tw - 8))
    y = int(np.clip(y, th + 8, img.shape[0] - 2))
    cv2.rectangle(img, (x, y - th - 8), (x + tw + 8, y), colour, -1)
    cv2.putText(img, text, (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 2, cv2.LINE_AA)
