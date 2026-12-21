# Install LandFuse NAIP-only v0.2.0 into your GitHub checkout

This package upgrades the existing `dbeeking/landfuse` v0.1.0 checkout to a new
**feature branch** named `feature/naip-only-v0.2.0`.

It preserves `.git`, the current `main` history, and all unrelated repository
files. It stops if the repo is dirty, has a different origin or package version,
or if tests fail. There is **no automatic merge into main**.

```bash
cd ~/Downloads
unzip -oq LandFuse_v0.2.0_NAIP_ONLY_SOURCE.zip
bash LandFuse_v0.2.0_NAIP_ONLY_SOURCE/APPLY_TO_GITHUB.command --push
```

The installer will create or use `<repo>/.venv`, install open-source Python
dependencies, run pytest, commit to the new branch and, with `--push`, push that
branch to GitHub (subject to your Git credentials). Omit `--push` to keep it
local. The standard checkout location is `~/Documents/GitHub/landfuse`;
optionally supply a different checkout path as a final argument.

Once pushed, review and merge a pull request into `main`:
`https://github.com/dbeeking/landfuse/compare/main...feature/naip-only-v0.2.0`

## New workflow

```bash
landfuse train --imagery naip.tif --labels training_labels.tif --output-model naip_only.joblib
landfuse classify --imagery naip.tif --model naip_only.joblib \
  --trust-local-model --output classified.tif
```

A **trained model and quality-assured class labels are required**; the package
contains no model. Imagery-only classification cannot measure canopy height.
NAIP RGB and RGB-NIR, raw 8-bit projected metric GeoTIFFs are accepted. The
existing four-band DEM and LiDAR-derived CHM routes remain available, using
`--terrain ... --terrain-mode dem|chm`.

## Local verification

- 53 passed, 1 optional PDAL test skipped in this development environment.
- 0.1.0-to-0.2.0 branch creation, tests, and local commit simulated successfully
  using a clean Git checkout derived from the archived LandFuse source.
- The GitHub repository source/API was inspected, but remote cloning/pushing
  from this execution environment was unavailable.
- Real NAIP model accuracy has **not** been validated.
