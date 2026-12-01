"""Build the inspection model and choose a decision threshold per component.

Only the good reference images are used.

For each reference i (3-fold, leave-one-out):
  * build a model from the OTHER references
  * score reference i and its good variants (rotated/shifted/re-lit)  -> "good" scores
  * score synthetic faults made from reference i (part removed / moved) -> "bad" scores

threshold = max( worst_bad + ALPHA * (worst_good - worst_bad),
                 worst_good - LIGHTING_ALLOWANCE )

ALPHA < 0.5 puts the threshold closer to the faults than to the good parts,
because real-world nuisance (directional lighting, shadows) lowers good scores
more than our synthetic variants do.  But a good part should never need more
than LIGHTING_ALLOWANCE of slack below the worst good case: that is the
largest drop observed when the light direction changed (corner bolts in
test_03), so for very consistent parts (circlips, pinion) the threshold is
raised to stay sensitive even when the synthetic faults were easy.

The final model is then built from all references with these thresholds.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import checks as K
from .synth import make_faults

ALPHA = 0.4
LIGHTING_ALLOWANCE = 0.25


def calibrate(comps: list[K.Component], ref_paths: list[Path], log=print) -> tuple[list[K.Component], dict]:
    t0 = time.time()
    raws = [cv2.imread(str(p)) for p in ref_paths]
    refs = [K.prepare(r) for r in raws]
    good = {c.name: [] for c in comps}
    bad = {c.name: [] for c in comps}

    for i in range(len(refs)):
        log(f"[calibrate] fold {i + 1}/{len(refs)}: model without {Path(ref_paths[i]).name}")
        fold = copy.deepcopy(comps)
        K.build_model(fold, [r for j, r in enumerate(refs) if j != i], log=lambda *_: None)
        scored = [("held_out", refs[i], [])]
        for tag, im, expect in make_faults(raws[i], comps, refs[i]):
            scored.append((tag, K.prepare(im), expect))
        for tag, p, expect in scored:
            for c in fold:
                if c.kind == "plate":
                    continue
                s = K.best_offset(c, p, c.expected, c.search)[0]
                if c.name in expect:
                    bad[c.name].append((s, tag))
                elif not expect:  # a fully good image
                    good[c.name].append((s, tag))
                # parts damaged as a side effect of a crude synthetic edit are ignored

    K.build_model(comps, refs, log=lambda *_: None)
    report = {}
    for c in comps:
        if c.kind == "plate":
            continue
        g_min, g_tag = min(good[c.name])
        b_max, b_tag = max(bad[c.name]) if bad[c.name] else (0.0, "-")
        if g_min > b_max:
            thr = max(b_max + ALPHA * (g_min - b_max), g_min - LIGHTING_ALLOWANCE)
            note = ""
        else:  # overlap: the component cannot be verified reliably from these references
            thr = 0.5 * (g_min + b_max)
            note = "OVERLAP"
        c.threshold = float(thr)
        report[c.name] = dict(threshold=round(thr, 3), worst_good=round(g_min, 3), worst_good_case=g_tag,
                              worst_bad=round(b_max, 3), worst_bad_case=b_tag,
                              margin=round(g_min - b_max, 3), note=note)
        log(f"  {c.name:42s} worst good {g_min:5.2f} ({g_tag:16s}) worst bad {b_max:5.2f} "
            f"({b_tag[:28]:28s}) -> thr {thr:4.2f} {note}")
    log(f"[calibrate] done in {time.time() - t0:.0f}s")
    return comps, report


def save_report(report: dict, path: Path):
    Path(path).write_text(json.dumps(report, indent=1))
