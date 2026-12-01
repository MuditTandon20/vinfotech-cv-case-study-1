"""Write synthetic labelled faults made from one good image (for inspection / demos).

    python tools/make_synthetic_faults.py --ref data/candidate_pack/reference_good/good_ref_02.png --out data/synthetic

Writes the images plus labels.json {filename: [component names expected to fail]}.
See assembly/synth.py for how each fault is made.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))  # append: keep stdlib `inspect` ahead of ../inspect.py

from assembly import checks as K  # noqa: E402
from assembly.synth import make_faults  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", default=str(ROOT / "data" / "synthetic"))
    ap.add_argument("--components", default=str(ROOT / "components.json"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(args.ref)
    comps = K.load_components(Path(args.components))
    labels = {}
    for tag, im, expect in make_faults(img, comps):
        fn = f"{Path(args.ref).stem}__{tag}.png"
        cv2.imwrite(str(out / fn), im)
        labels[fn] = expect
    (out / "labels.json").write_text(json.dumps(labels, indent=1))
    print(f"wrote {len(labels)} images to {out}")


if __name__ == "__main__":
    main()
