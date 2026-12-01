"""Per-component presence / placement checks against a model built from good images.

Pipeline for one image:
    align to the canonical plate frame  ->  for every component:
        look for it inside its assembly tolerance ("search" px)
            found            -> PRESENT
            not found -> look in a wider window ("misplace_search" px)
                found        -> MISPLACED
                not found    -> MISSING
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import align as A
from . import features as F

PRESENT, MISPLACED, MISSING = "PRESENT", "MISPLACED", "MISSING"


# --------------------------------------------------------------------------- #
# Image preparation
# --------------------------------------------------------------------------- #
@dataclass
class Prepared:
    bgr: np.ndarray          # aligned BGR (canonical frame)
    lab: np.ndarray          # aligned Lab, float32
    plate: np.ndarray        # mask of bare-plate pixels
    M: np.ndarray            # 2x3 original -> canonical
    info: dict


def prepare(img_bgr: np.ndarray) -> Prepared:
    aligned, M, info = A.align(img_bgr)
    return Prepared(aligned, F.to_lab(aligned), F.plate_mask(aligned), M, info)


# --------------------------------------------------------------------------- #
# Component definition + learned model
# --------------------------------------------------------------------------- #
@dataclass
class Component:
    name: str
    group: str
    kind: str                       # rot | fixed | coverage | plate
    probes: list = field(default_factory=list)   # rot/coverage: [[cx, cy, r_in, r_out], ...]
    rect: list = field(default_factory=list)     # fixed: [x0, y0, x1, y1]
    search: int = 0
    misplace_search: int = 0
    max_rot: float = 180.0          # rot: allowed rotation of the part (deg); 180 = any
    angles: list = field(default_factory=list)   # rot: angular window [from, to] deg to compare (occlusion)
    # learned
    ref_offsets: list = field(default_factory=list)
    ref_patches: list = field(default_factory=list)   # rot: per ref, per probe FFT; fixed: per ref template
    good_scores: list = field(default_factory=list)
    threshold: float = 0.0

    @property
    def expected(self):
        if not self.ref_offsets:
            return (0.0, 0.0)
        o = np.mean(self.ref_offsets, axis=0)
        return float(o[0]), float(o[1])

    def shapes(self, dx=0.0, dy=0.0):
        """Geometry for drawing, shifted by (dx, dy)."""
        if self.kind == "fixed":
            x0, y0, x1, y1 = self.rect
            return [("rect", (x0 + dx, y0 + dy, x1 + dx, y1 + dy))]
        return [("circle", (cx + dx, cy + dy, r)) for cx, cy, _, r in self.probes]


def load_components(path: Path) -> list[Component]:
    data = json.loads(Path(path).read_text())
    keys = {"name", "group", "kind", "probes", "rect", "search", "misplace_search", "max_rot", "angles"}
    return [Component(**{k: v for k, v in c.items() if k in keys}) for c in data["components"]]


# --------------------------------------------------------------------------- #
# Scoring one component at one offset  (higher = more like the good part)
# --------------------------------------------------------------------------- #
def _rot_score(c: Component, p: Prepared, dx: float, dy: float, refs) -> float:
    keep = F.angle_keep_mask(c.angles)
    descs = [F.polar_patch(p.lab, cx + dx, cy + dy, a, b, keep) for cx, cy, a, b in c.probes]
    # A probe matches a reference only if BOTH its 2-D structure (any rotation)
    # and its radial profile agree.  Every probe must match; for each probe the
    # best good reference counts.
    return min(max(min(F.rot_similarity(patch, ref[i][0], c.max_rot), F.profile_similarity(prof, ref[i][1]))
                   for ref in refs)
               for i, (patch, prof) in enumerate(descs))


def _coverage_score(c: Component, p: Prepared, dx: float, dy: float) -> float:
    """1 - fraction of bare plate visible in the part's footprint (per probe, worst)."""
    worst = 1.0
    for cx, cy, a, b in c.probes:
        m = F.annulus_mask(p.plate.shape, cx + dx, cy + dy, a, b)
        frac = float((p.plate[m > 0] > 0).mean())
        worst = min(worst, 1.0 - frac)
    return worst


def best_offset(c: Component, p: Prepared, centre, radius: int, refs=None, step: int = 2):
    """Search offsets within `radius` px of `centre`; return (score, dx, dy)."""
    refs = refs if refs is not None else c.ref_patches
    cx0, cy0 = centre
    if c.kind == "fixed":
        best = (-1.0, cx0, cy0)
        for tmpl in refs:
            x0, y0, x1, y1 = c.rect
            rect = (int(round(x0 + cx0)), int(round(y0 + cy0)), int(round(x1 + cx0)), int(round(y1 + cy0)))
            res = F.fixed_similarity_map(p.lab, rect, tmpl, radius)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if mx > best[0]:
                best = (float(mx), cx0 + loc[0] - radius, cy0 + loc[1] - radius)
        return best
    if c.kind == "coverage":
        best = (-1.0, cx0, cy0)
        for dy in range(-radius, radius + 1, max(step, 2)):
            for dx in range(-radius, radius + 1, max(step, 2)):
                if dx * dx + dy * dy <= radius * radius:
                    s = _coverage_score(c, p, cx0 + dx, cy0 + dy)
                    if s > best[0]:
                        best = (s, cx0 + dx, cy0 + dy)
        return best
    # rot: coarse grid then 1-px refinement
    best = (-1.0, cx0, cy0)
    for dy in range(-radius, radius + 1, step):
        for dx in range(-radius, radius + 1, step):
            if dx * dx + dy * dy <= radius * radius:
                s = _rot_score(c, p, cx0 + dx, cy0 + dy, refs)
                if s > best[0]:
                    best = (s, cx0 + dx, cy0 + dy)
    if step > 1:
        _, bx, by = best
        for dy in range(-step + 1, step):
            for dx in range(-step + 1, step):
                s = _rot_score(c, p, bx + dx, by + dy, refs)
                if s > best[0]:
                    best = (s, bx + dx, by + dy)
    return best


def _extract(c: Component, p: Prepared, dx: float, dy: float):
    if c.kind == "rot":
        keep = F.angle_keep_mask(c.angles)
        out = []
        for cx, cy, a, b in c.probes:
            patch, prof = F.polar_patch(p.lab, cx + dx, cy + dy, a, b, keep)
            out.append((F.polar_fft(patch), prof))
        return out
    if c.kind == "fixed":
        x0, y0, x1, y1 = c.rect
        return F.crop_safe(F.gray(p.lab), int(round(x0 + dx)), int(round(y0 + dy)), x1 - x0, y1 - y0).copy()
    return None


# --------------------------------------------------------------------------- #
# Calibration from good references
# --------------------------------------------------------------------------- #
def build_model(comps: list[Component], refs: list[Prepared], log=print) -> list[Component]:
    for c in comps:
        if c.kind == "plate":
            continue
        # 1) locate the part in each good image (sub-assemblies drift a little)
        seed = [_extract(c, refs[0], 0, 0)]
        offs = []
        for r in refs:
            if c.kind == "coverage":
                offs.append((0.0, 0.0))
                continue
            _, dx, dy = best_offset(c, r, (0, 0), max(2 * c.search, 10), refs=seed)
            offs.append((dx, dy))
        c.ref_offsets = offs
        c.ref_patches = [_extract(c, r, dx, dy) for r, (dx, dy) in zip(refs, offs)]
        # 2) leave-one-out score of each good image against the other good ones
        c.good_scores = []
        for i, r in enumerate(refs):
            others = [x for j, x in enumerate(c.ref_patches) if j != i]
            s, _, _ = best_offset(c, r, offs[i], c.search, refs=others)
            c.good_scores.append(s)
        log(f"  {c.name:42s} good={['%.2f' % v for v in c.good_scores]} offs={[(round(a), round(b)) for a, b in offs]}")
    return comps


def save_model(comps: list[Component], path: Path):
    arrays, meta = {}, []
    for i, c in enumerate(comps):
        meta.append(dict(name=c.name, threshold=c.threshold, good_scores=c.good_scores,
                         ref_offsets=[list(o) for o in c.ref_offsets]))
        for k, ref in enumerate(c.ref_patches):
            if c.kind == "rot":
                for j, (fft, prof) in enumerate(ref):
                    arrays[f"c{i}_r{k}_p{j}"] = fft
                    arrays[f"c{i}_r{k}_p{j}_prof"] = prof
            elif c.kind == "fixed":
                arrays[f"c{i}_r{k}_p0"] = ref
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)


def load_model(comps: list[Component], path: Path) -> list[Component]:
    z = np.load(path, allow_pickle=False)
    meta = {m["name"]: (i, m) for i, m in enumerate(json.loads(str(z["meta"])))}
    for c in comps:
        if c.kind == "plate":
            continue
        if c.name not in meta:
            raise RuntimeError(f"model has no entry for '{c.name}' - re-run with --calibrate")
        i, m = meta[c.name]
        c.threshold, c.good_scores = m["threshold"], m["good_scores"]
        c.ref_offsets = [tuple(o) for o in m["ref_offsets"]]
        c.ref_patches = []
        k = 0
        while f"c{i}_r{k}_p0" in z:
            if c.kind == "rot":
                c.ref_patches.append([(z[f"c{i}_r{k}_p{j}"], z[f"c{i}_r{k}_p{j}_prof"])
                                      for j in range(len(c.probes))])
            else:
                c.ref_patches.append(z[f"c{i}_r{k}_p0"])
            k += 1
    return comps


# --------------------------------------------------------------------------- #
# Inspection
# --------------------------------------------------------------------------- #
@dataclass
class Result:
    name: str
    group: str
    status: str
    score: float
    threshold: float
    found_at: tuple       # offset where the part was found (or expected, if missing)
    component: Component | None = None


def misplace_threshold(c: Component) -> float:
    return 0.5 * (c.threshold + 1.0)


def inspect_component(c: Component, p: Prepared) -> Result:
    exp = c.expected
    s_near, nx, ny = best_offset(c, p, exp, c.search)
    if s_near >= c.threshold:
        return Result(c.name, c.group, PRESENT, s_near, c.threshold, (nx, ny), c)
    if c.misplace_search > c.search:
        s_far, fx, fy = best_offset(c, p, exp, c.misplace_search, step=max(3, c.misplace_search // 20))
        moved = np.hypot(fx - exp[0], fy - exp[1])
        # Calling a part "misplaced" claims we SAW it elsewhere, so demand a
        # clearly better-than-threshold match; a merely passable look-alike in a
        # wider window must not turn "missing" into "misplaced".
        if s_far >= misplace_threshold(c) and moved > c.search:
            return Result(c.name, c.group, MISPLACED, s_far, c.threshold, (fx, fy), c)
    return Result(c.name, c.group, MISSING, s_near, c.threshold, exp, c)


def inspect_prepared(comps: list[Component], p: Prepared) -> list[Result]:
    out = []
    for c in comps:
        if c.kind == "plate":
            out.append(Result(c.name, c.group, PRESENT, 1.0, 0.0, (0, 0), c))
        else:
            out.append(inspect_component(c, p))
    return out
