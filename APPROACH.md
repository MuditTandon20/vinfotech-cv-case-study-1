# Approach (Case Study 1: assembly verification)

**What I built.** A training-free CPU OpenCV pipeline. It first **aligns** each image: it finds the blue base plate by colour, fits a rotated rectangle, and maps the image into a fixed "plate frame". Each of the 21 checked parts has a known position in that frame (`components.json`).

**How a part is checked.** Gears and hex heads sit at any angle, so each part's region is unwrapped into polar coordinates, where a rotation becomes a slide along the angle axis. An FFT correlation compares it with the good references at every rotation at once. The comparison is brightness-normalised and also needs the radial profile to agree. Bearing blocks hide under gears, so for them I check that no bare plate shows. The connector uses plain template matching.

Matched within tolerance means **present**, matched only further away means **misplaced**, otherwise **missing**.

**Thresholds.** There are no fault labels, so I hold out each good image in turn, create synthetic faults (parts removed or moved) and re-lit copies from it, and set each threshold between the good and faulty scores.

**Where it breaks.** Strong lighting changes, and screws hidden under gear teeth. The synthetic faults are only proxies for real ones.
