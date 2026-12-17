# Brain shape and region contrast: design

**Date:** 2026-12-17. **Builds on:** `2026-12-17-brain-view-design.md` (M7).

## Intent

User feedback on the live M7 brain view:
- "This doesn't look like a brain."
- "There's not enough contrast between regions."

Asked which "regions" they meant, they said both:
- telling blocks apart;
- telling active areas from quiet ones.

The cloud is an egg of stacked discs. From most angles, all blocks overlap into one uniform amber speckle.

## Goals

- **Shape.** At a glance, from the default camera, the shape reads as a stylised brain:
  - two hemispheres with a visible midline split;
  - a flattened base;
  - a tapered front and back;
  - temporal bulges on the sides;
  - a cerebellum under the back;
  - shallow folds.
- **Blocks.** Blocks are visibly separate regions, divided by dark grooves.
- **Values.** Bright (active) neurons stand out against quiet ones.
- **Hover.** Hovering a neuron or a block label brightens that block's whole band. M7 specified this but never built it.

## Non-goals and anti-goals

- **No anatomy claims.**
  - Blocks are not mapped to real brain areas.
  - The copy still says "Illustrative shape".
  - The docs must say plainly that the shape is decoration and that the band order is just block order.
- **No hue tinting per block.**
  - Point colour stays byte-identical to the Neurons tiles.
  - Contrast comes from geometry (grooves, shell), depth, size and opacity, never from re-colouring.
- **No new dependencies, and no CSP change.**
- **Behaviour stays as M7 shipped it:** layout maths, controller, picking, hover/select and keys are unchanged.

## Approach

### Shell, not volume

Neurons sit on a thin cortical shell, 0–6% inward from the surface. A filled volume always reads as a blob.

### Bands

- Block `l` of `L` occupies a band of the cerebrum along the front→back axis. Block 0 is at the front.
- **Cerebellum.** The last `C = max(1, round(L·0.12))` blocks go on the cerebellum instead. With L = 26 that is 3 blocks, as bands across a smaller, flatter ellipsoid tucked under the back.
- **Groove.** Each band leaves a groove of 15% of its length empty on each side, so neighbouring bands are separated by visible dark lines.
- With L = 1, the single band covers the whole cerebrum and there is no cerebellum.

### Within a band

- The PCA disc coordinates (u, v) are mapped to the band's rectangle by the inverse Shirley–Chiu concentric map, disc → square, which is continuous and area-preserving.
- Square `a` (−1..1) wraps around the coronal cross-section, from the left hemisphere's lower edge, over the top, to the right hemisphere's lower edge. Square `b` (−1..1) runs along the band's length.
- Neurons that were close on the disc stay close on the band, so "dots close together behaved alike" still holds within a band.

### Surface

The surface is a deformed ellipsoid around the M7 envelope, rx 1.0, ry 0.75, rz 1.35:
- tapered toward the front and back;
- flattened below `y = −0.35·ry`;
- with temporal bulges at the lower sides of the middle third.

The two hemispheres are separated by a midline gap: each hemisphere's points are offset ±0.05 in x, and no points lie within the gap. Folds are a radial displacement of about 0.03 from a deterministic sum of sines over (angle, z).

### Brainstem

No brainstem. Points are neurons, and there are no neurons to put there.

## Contrast (renderer)

- **Smaller points.** The size clamp is [1.0, 4.0] CSS px × dpr, replacing [1.5, 6] (the M7 ruling).
- **Value-weighted points.**
  - Size and opacity scale with point brightness (the luminance of its RGBA).
  - At brightness 0: 0.55× size and 0.35× alpha. At brightness 1: 1.0× size and 1.0× alpha. Use a smoothstep in between.
  - RGB is unchanged, so colour parity holds.
  - Grey (unrecorded) points keep their M7 look.
- **Depth fade.** Points on the far side of the shell are dimmed by depth, down to 0.35× at the far side. Hemisphere and band edges then read in 3D.
  - The legend note becomes: "Colours match the Neurons view; quiet and far-side dots are fainter."
- **Band highlight.**
  - The hovered block's points get 1.0× alpha and +25% size, and all other blocks fall to 0.6× alpha.
  - This applies when hovering a neuron or focusing or hovering a block label.
  - It is removed on leave.

## Labels and camera

- Labels anchor on each band's silhouette side point. The existing stride and clash logic stays.
- Camera fit uses the new bounds.
- The default camera keeps the M7 yaw and pitch unless the shape reads better rotated. The builder may tune these by eye, and must record any change.

## Left to the builder

- Exact fold frequencies.
- Taper and bulge profiles.
- The cerebellum size.

Any of these can be tuned, provided:
- tests pin the structural properties: bands disjoint with grooves, the midline gap, the shell thickness, determinism and continuity;
- screenshots show the result.
