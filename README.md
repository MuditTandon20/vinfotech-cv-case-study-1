# Vinfotech CV case study 1: gear assembly verification

Checks a top-down image of the gear assembly and decides **OK / NOT OK**. It names every missing or misplaced component and saves an annotated image: green = present, red = missing or misplaced, orange = where a misplaced part was found.

Classical OpenCV + NumPy only. No training, no GPU, about 1.5–3 s per image on a laptop CPU.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Put the images under `data/candidate_pack/` (`reference_good/`, `test_images/`), as in the supplied zip. A trained model is already in `model/`.

## Run

```powershell
# one image  (exit code 0 = OK, 1 = NOT OK, 2 = file missing or not a readable image)
python inspect.py --image data/candidate_pack/test_images/test_01.png

# a whole folder: per-image verdicts, summary table, outputs/summary.csv
python inspect.py --folder data/candidate_pack/test_images

# rebuild the model + thresholds from the good references (~3–4 min, one-off)
python inspect.py --calibrate

# optional: held-out evaluation on synthetic faults -> outputs/synthetic_eval.csv
python tools/evaluate.py
```

Options: `--out DIR` (where annotated images go, default `outputs/`), `--refs DIR` (good images for calibration), `--model PATH`.

Example output:

```
test_06.png: NOT OK
   - missing   Idler gear
   - missing   Circlip on idler gear
   annotated image: outputs\test_06_annotated.png   (3.2s)
```

## Results on the supplied test images

| Image | Verdict | Missing / misplaced |
|---|---|---|
| test_01 | NOT OK | Washer + nut on output gear |
| test_02 | OK | - |
| test_03 | OK | - (different lighting direction) |
| test_04 | NOT OK | Circlip on idler gear |
| test_05 | OK | - |
| test_06 | NOT OK | Idler gear; circlip on idler gear |

All three `reference_good` images are judged OK. Annotated images and `summary.csv` are in `outputs/`. I checked these verdicts by eye against the images; there are no official labels.

### Held-out evaluation on synthetic faults (`python tools/evaluate.py`)

Each good reference is held out in turn and the model is built from the other two. Faults are generated from the held-out image: every one of the 21 parts is removed in turn, and every part that can move is moved. Good copies (±4° rotation + shift, brighter, darker, lighting gradient) are also scored.

| Check | Result |
|---|---|
| Good variants judged OK | 15 / 15 |
| Faulty images judged NOT OK | 120 / 120 |
| Removed part flagged | 63 / 63 (61 labelled *missing*, 2 labelled *misplaced*) |
| Moved part flagged | 57 / 57 (52 labelled *misplaced*, 5 labelled *missing*) |
| Faulty images with an extra part flagged | 12 / 120 (mostly neighbours damaged by the crude in-painting of a large gear) |

Per-case details are in `outputs/synthetic_eval.csv`.

## How it works

1. **Align** (`assembly/align.py`). The blue base plate is found by colour and fitted with a rotated rectangle. The image is rotated and shifted into a canonical "plate frame" (1400×1000). If the plate is missing or the wrong size, the verdict is NOT OK.
2. **Component map** (`components.json`). Each of the 21 checked parts is listed with its position in the plate frame, as one or more circular probes (or a box). Each entry has a positional tolerance (`search`) and a wider radius (`misplace_search`).
3. **Check each part** (`assembly/checks.py`, `assembly/features.py`). Each part type gets the measure that suits it:
   - **Freely rotating parts** (gears, circlips, nut, bolts, screws, pinion). The probe is unwrapped into polar coordinates, so a rotation becomes a circular shift along the angle axis. An FFT correlation against each good reference covers every rotation at once. Each patch is normalised to zero mean and unit variance, which cancels brightness and contrast changes. The radial brightness profile must also correlate, with a penalty if the contrast collapses, so a missing part is not mistaken for a gradient or shadow.
   - **Motor body.** The same polar comparison, but restricted to the side the compound gear does not cover, and to ±10° of rotation (the motor does not spin on the plate).
   - **Bearing blocks.** These lie mostly under the gears. The check is that no bare blue plate is visible at the block ends.
   - **Cable connector.** Fixed orientation, so plain normalised template matching.
4. **Decide.** The best score inside `search` px of the expected position must reach the part's threshold, and then the part is PRESENT. Otherwise a wider area is searched: a good match there means MISPLACED, no match means MISSING. Any non-present part makes the verdict NOT OK.
5. **Calibrate** (`assembly/calibrate.py`, `assembly/synth.py`). There are no labelled faults, so each good reference is held out in turn. A model is built from the other two. The held-out image, plus re-lit and rotated copies, gives the "good" scores. Synthetic faults made from it (part in-painted away, or cut and pasted ~0.8 × `misplace_search` away) give the "bad" scores. Each threshold is

   `max(worst_bad + 0.4·(worst_good − worst_bad), worst_good − 0.25)`.

   The per-part numbers are in `model/calibration_report.json`.

## Assumptions

- **A1 Fixed camera.** The camera is fixed and looks straight down, so between images there is only rotation and translation, with no perspective or zoom change. The plate's size in pixels is constant (checked to within 6%).
- **A2 Plate as anchor.** The blue base plate is always visible enough to be segmented by colour, and it is the alignment anchor. If it cannot be found, the image is NOT OK ("base plate missing / cannot align").
- **A3 Plate orientation.** The plate is never rotated by more than about 45°. The brief says ±5°; larger angles would be confused with a 90° turn.
- **A4 Positional tolerance.** Sub-assemblies may drift slightly relative to the plate (seen in the references). A part counts as *in place* within its `search` radius: 8 px for bolts and screws, 12 px for gears (about 1 px ≈ 0.2–0.3 mm, estimated from the plate size). Further away but within `misplace_search` counts as *misplaced*. Beyond that, it counts as *missing*.
- **A5 One item per part.** Each physical item is checked separately: 4 corner bolts, 4 bearing-block screws, 2 motor screws, and so on, giving 21 checks plus the base plate. "Corner bolt with washer" and "washer + nut" are each one item. A bolt without its washer would be reported as that item missing or misplaced.
- **A6 Children of a missing parent.** If a gear is missing, its circlip or nut is reported missing too, because it is physically absent from its expected place.
- **A7 Motor plate.** The motor mounting plate itself is not a separate item in the brief. It is covered by the "Motor on its mounting plate" and motor-screw checks.
- **A8 Top-left motor screw.** This screw is usually half hidden under the compound gear's teeth. It is checked from the part that is visible.
- **A9 Lighting.** Lighting changes are moderate: global brightness changes or a change of light direction like the one in test_03. Bright glare or very hard shadows are out of scope.
- **A10 Same product.** Every input image shows the same product variant as the references.
- **A11 Image size.** Images are about the same resolution as the references (1600×1200).

## Known limitations

- **Screws under gear teeth.** Some screws are partly covered by gear teeth that rotate from image to image. For the two worst cases (compound-bottom and idler-bottom) only the half facing away from the gear is compared. Two screws still have thin calibration margins between good and synthetic-missing scores: the compound-top bearing screw (0.52 vs 0.49) and the bottom-right motor screw (0.65 vs 0.64). These are the most likely sources of a wrong call. A screw that is completely covered cannot be seen by any camera-based method.
- **Synthetic faults are proxies.** Real missing parts (bare thread holes, bare shafts) look different from in-painted regions. The thresholds are only as good as that proxy, and three references is a very small sample.
- **Same type at the right place.** A wrong part of the same type in the right place (for example a slightly different screw) would pass. The method checks presence and placement, not the part number.
- **Sizes are fixed.** Probe positions and radii are fixed in `components.json`. A different product revision needs a new map.
- **Strong lighting changes.** The lowest good score in the test set (a corner bolt in test_03, 0.76 against a threshold of about 0.71) shows the margin is modest. Strong lighting changes could cause false NOT OKs.

## What I would improve with more time

- Collect real faulty examples (even 10–20) to replace the synthetic proxies, and fit thresholds on them.
- Use more good references, under varied lighting, to widen the "good" model. Calibration takes any number of references.
- Mask gear teeth out of the screw probes before comparing, which helps the occluded screws.
- Use a small learned anomaly model (for example PatchCore on pretrained CNN features, still CPU-friendly) as a second opinion next to the per-part checks.
- Build a small GUI or a `--debug` mode that shows each probe's score heat-map, to make tuning easier.

## Repository layout

```
inspect.py                 entry point (thin launcher, see note inside about the stdlib name clash)
components.json            component map in the plate frame
assembly/align.py          plate detection + alignment
assembly/features.py       polar FFT correlation, radial profile, template and plate-coverage measures
assembly/checks.py         model, search, present / misplaced / missing logic
assembly/calibrate.py      leave-one-out thresholds from good images
assembly/synth.py          synthetic fault generator used by calibration and evaluation
assembly/annotate.py       annotated output image
assembly/cli.py            command-line interface
tools/evaluate.py          held-out synthetic evaluation
tools/make_synthetic_faults.py   write synthetic faults to disk to look at them
model/                     model.npz + calibration_report.json
outputs/                   annotated test images + summary.csv
APPROACH.md                200-word write-up
```
