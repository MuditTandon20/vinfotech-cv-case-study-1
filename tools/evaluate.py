"""Held-out evaluation on synthetic faults.

For each good reference i: build the model from the OTHER references (using the
calibrated thresholds), make synthetic faults + good variants from reference i,
and check that
  * good variants are judged OK,
  * every removed part is reported MISSING (or at least flagged),
  * every moved part is reported MISPLACED (or at least flagged),
  * no other part is flagged (false alarms; note that a crude synthetic edit of
    a big gear can damage its neighbours, so some 'extra' flags are expected).

    python tools/evaluate.py            # writes outputs/synthetic_eval.csv
"""
from __future__ import annotations

import copy
import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))  # append: keep stdlib `inspect` ahead of ../inspect.py

from assembly import checks as K  # noqa: E402
from assembly.synth import make_faults  # noqa: E402


def main():
    refs_dir = ROOT / "data" / "candidate_pack" / "reference_good"
    paths = sorted(refs_dir.glob("*.png"))
    final = K.load_model(K.load_components(ROOT / "components.json"), ROOT / "model" / "model.npz")
    thr = {c.name: c.threshold for c in final}
    raws = [cv2.imread(str(p)) for p in paths]
    preps = [K.prepare(r) for r in raws]

    rows = []
    for i, path in enumerate(paths):
        comps = copy.deepcopy(final)
        K.build_model(comps, [p for j, p in enumerate(preps) if j != i], log=lambda *_: None)
        for c in comps:
            c.threshold = thr[c.name]
        for tag, im, expect in make_faults(raws[i], comps, preps[i]):
            res = K.inspect_prepared(comps, K.prepare(im))
            flagged = {r.name: r.status for r in res if r.status != K.PRESENT}
            primary = expect[0] if expect else None
            want = "MISPLACED" if tag.startswith("moved") else "MISSING"
            rows.append(dict(
                ref=path.stem, case=tag,
                expected="; ".join(expect) or "-",
                verdict_ok=(not flagged) == (not expect),
                primary_caught=(primary in flagged) if primary else "",
                primary_status_ok=(flagged.get(primary) == want) if primary else "",
                missed="; ".join(e for e in expect if e not in flagged),
                extra="; ".join(f"{n} ({s.lower()})" for n, s in flagged.items() if n not in expect),
            ))
            r = rows[-1]
            print(f"{path.stem:12s} {tag[:52]:52s} verdict_ok={r['verdict_ok']!s:5s} "
                  f"caught={r['primary_caught']!s:5s} status_ok={r['primary_status_ok']!s:5s} "
                  f"missed=[{r['missed']}] extra=[{r['extra']}]", flush=True)

    out = ROOT / "outputs" / "synthetic_eval.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    faults = [r for r in rows if r["expected"] != "-"]
    goods = [r for r in rows if r["expected"] == "-"]
    miss = [r for r in faults if r["case"].startswith("missing")]
    moved = [r for r in faults if r["case"].startswith("moved")]
    print("\n==== summary ====")
    print(f"good variants judged OK      : {sum(r['verdict_ok'] for r in goods)}/{len(goods)}")
    print(f"faulty images judged NOT OK  : {sum(r['verdict_ok'] for r in faults)}/{len(faults)}")
    print(f"removed part flagged         : {sum(r['primary_caught'] for r in miss)}/{len(miss)}"
          f"   (as MISSING: {sum(r['primary_status_ok'] for r in miss)})")
    print(f"moved part flagged           : {sum(r['primary_caught'] for r in moved)}/{len(moved)}"
          f"   (as MISPLACED: {sum(r['primary_status_ok'] for r in moved)})")
    print(f"images with extra flags      : {sum(bool(r['extra']) for r in faults)}/{len(faults)}")
    print(f"details: {out}")


if __name__ == "__main__":
    main()
