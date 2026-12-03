"""Command-line interface (entry point: inspect.py).

    python inspect.py --image path/to/image.png
    python inspect.py --folder path/to/folder
    python inspect.py --calibrate                # rebuild the model from the good references

Prints OK / NOT OK, lists every missing or misplaced component, and saves an
annotated image (green = present, red = missing / misplaced) to --out.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import checks as K
from .align import AlignmentError
from .annotate import annotate

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFS = ROOT / "data" / "candidate_pack" / "reference_good"
DEFAULT_MODEL = ROOT / "model" / "model.npz"
DEFAULT_COMPONENTS = ROOT / "components.json"
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def get_model(args, force=False):
    comps = K.load_components(args.components)
    model = Path(args.model)
    if model.exists() and not force:
        return K.load_model(comps, model)
    from .calibrate import calibrate, save_report
    refs = sorted(p for p in Path(args.refs).iterdir() if p.suffix.lower() in IMG_EXT)
    if not refs:
        sys.exit(f"no reference images in {args.refs}")
    print(f"Building model from {len(refs)} good references in {args.refs} (one-off, ~3-4 min)...")
    comps, report = calibrate(comps, refs)
    model.parent.mkdir(parents=True, exist_ok=True)
    K.save_model(comps, model)
    save_report(report, model.with_name("calibration_report.json"))
    print(f"Model saved to {model}")
    return comps


def read_image(path: Path):
    """Read a colour image, or return None if the file is missing or not a readable image.

    np.fromfile + imdecode instead of cv2.imread so non-ASCII Windows paths also work.
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def inspect_one(path: Path, comps, out_dir: Path, verbose=True):
    t0 = time.time()
    img = read_image(path)
    if img is None:
        # Report and carry on: one bad file must not stop a whole folder run.
        if verbose:
            print(f"\n{path.name}: ERROR  (cannot read image: missing, empty or not an image file)")
        return dict(image=path.name, verdict="ERROR", failed=[("cannot read image", "ERROR")],
                    seconds=time.time() - t0)
    try:
        p = K.prepare(img)
    except AlignmentError as e:
        # Without a recognisable base plate nothing else can be located.
        failed = [("Base plate", "MISSING")]
        if verbose:
            print(f"\n{path.name}: NOT OK  ({e})")
        out_img = img.copy()
        cv2.putText(out_img, f"NOT OK - {e}", (20, 50), cv2.FONT_HERSHEY_DUPLEX, 1.2, (40, 40, 235), 3)
        cv2.imwrite(str(out_dir / f"{path.stem}_annotated.png"), out_img)
        return dict(image=path.name, verdict="NOT OK", failed=failed, seconds=time.time() - t0)

    results = K.inspect_prepared(comps, p)
    failed = [(r.name, r.status) for r in results if r.status != K.PRESENT]
    verdict = "OK" if not failed else "NOT OK"
    out_img = annotate(img, p, results, path.name)
    out_path = out_dir / f"{path.stem}_annotated.png"
    cv2.imwrite(str(out_path), out_img)
    dt = time.time() - t0
    if verbose:
        print(f"\n{path.name}: {verdict}")
        for name, status in failed:
            print(f"   - {status.lower():9s} {name}")
        print(f"   annotated image: {out_path}   ({dt:.1f}s)")
    return dict(image=path.name, verdict=verdict, failed=failed, seconds=dt, results=results)


def print_table(rows):
    w_img = max(len("Image"), *(len(r["image"]) for r in rows))
    print("\n" + "=" * 100)
    print(f"{'Image':{w_img}s}  {'Verdict':7s}  {'Time':>5s}  Missing / misplaced components")
    print("-" * 100)
    for r in rows:
        problems = "; ".join(f"{n} ({s.lower()})" for n, s in r["failed"]) or "-"
        print(f"{r['image']:{w_img}s}  {r['verdict']:7s}  {r['seconds']:4.1f}s  {problems}")
    print("-" * 100)
    n_ok = sum(r["verdict"] == "OK" for r in rows)
    n_err = sum(r["verdict"] == "ERROR" for r in rows)
    line = f"{len(rows)} images: {n_ok} OK, {len(rows) - n_ok - n_err} NOT OK"
    print(line + (f", {n_err} unreadable" if n_err else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--image", type=Path, help="inspect a single image")
    g.add_argument("--folder", type=Path, help="inspect every image in a folder")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs", help="where annotated images go")
    ap.add_argument("--calibrate", action="store_true", help="(re)build the model from --refs")
    ap.add_argument("--refs", type=Path, default=DEFAULT_REFS, help="folder of good reference images")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--components", type=Path, default=DEFAULT_COMPONENTS)
    args = ap.parse_args()

    if not (args.image or args.folder or args.calibrate):
        ap.error("give --image, --folder or --calibrate")
    comps = get_model(args, force=args.calibrate)
    if not (args.image or args.folder):
        return
    args.out.mkdir(parents=True, exist_ok=True)

    if args.image:
        r = inspect_one(args.image, comps, args.out)
        sys.exit({"OK": 0, "NOT OK": 1}.get(r["verdict"], 2))

    if not args.folder.is_dir():
        sys.exit(f"folder not found: {args.folder}")
    files =sorted(p for p in args.folder.iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        sys.exit(f"no images in {args.folder}")
    rows = [inspect_one(p, comps, args.out) for p in files]
    print_table(rows)
    csv_path = args.out / "summary.csv"
    with open(csv_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "verdict", "missing_or_misplaced", "seconds"])
        for r in rows:
            wr.writerow([r["image"], r["verdict"], "; ".join(f"{n} ({s.lower()})" for n, s in r["failed"]),
                         f"{r['seconds']:.2f}"])
    print(f"Summary CSV: {csv_path}")


