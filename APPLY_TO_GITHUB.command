#!/bin/bash
# Applies LandFuse v0.2.0 NAIP-only changes to the owner's existing checkout.
# Usage: bash APPLY_TO_GITHUB.command [--push] [--no-install] [path/to/landfuse]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TARGET="$HOME/Documents/GitHub/landfuse"
PUSH=0
NO_INSTALL=0
for arg in "$@"; do
  case "$arg" in
    --push) PUSH=1 ;;
    --no-install) NO_INSTALL=1 ;;
    -*) echo "Unknown option: $arg" >&2; exit 2 ;;
    *) TARGET="$arg" ;;
  esac
done

if ! git -C "$TARGET" rev-parse --show-toplevel >/dev/null 2>&1; then
  echo "STOP: Git checkout not found at $TARGET" >&2; exit 2
fi
ROOT="$(git -C "$TARGET" rev-parse --show-toplevel)"
if [[ "$ROOT" != "$(cd "$TARGET" && pwd)" ]]; then
  echo "STOP: Target must be the root of the landfuse Git checkout." >&2; exit 2
fi
origin="$(git -C "$ROOT" remote get-url origin 2>/dev/null || true)"
case "$origin" in
  https://github.com/dbeeking/landfuse|https://github.com/dbeeking/landfuse.git|git@github.com:dbeeking/landfuse.git|ssh://git@github.com/dbeeking/landfuse.git) ;;
  *) echo "STOP: origin is not dbeeking/landfuse: $origin" >&2; exit 2 ;;
esac

if [[ -n "$(git -C "$ROOT" status --porcelain)" ]]; then
  echo "STOP: Checkout has uncommitted or untracked changes. Commit or stash them first." >&2
  git -C "$ROOT" status --short
  exit 2
fi
if ! grep -qE '^version = "0\.1\.0"$' "$ROOT/pyproject.toml"; then
  echo "STOP: Expected GitHub 0.1.0 in pyproject.toml. No changes made." >&2; exit 2
fi
if git -C "$ROOT" show-ref --verify --quiet refs/heads/feature/naip-only-v0.2.0; then
  echo "STOP: feature/naip-only-v0.2.0 already exists. No changes made." >&2; exit 2
fi

for file in src/landfuse/__init__.py src/landfuse/cli.py src/landfuse/contract.py \
            src/landfuse/raster_ops.py src/landfuse/model.py src/landfuse/crossval.py \
            tests/test_imagery_only.py; do
  test -f "$SCRIPT_DIR/$file" || { echo "Missing package file: $file" >&2; exit 2; }
done

# Switch branches before changing tracked files; never edit production/main in place.
git -C "$ROOT" switch -c feature/naip-only-v0.2.0
for file in src/landfuse/__init__.py src/landfuse/cli.py src/landfuse/contract.py \
            src/landfuse/raster_ops.py src/landfuse/model.py src/landfuse/crossval.py \
            tests/test_imagery_only.py; do
  mkdir -p "$(dirname "$ROOT/$file")"
  cp "$SCRIPT_DIR/$file" "$ROOT/$file"
done

# Preserve README and changelog history from the actual GitHub checkout.
python3 - "$ROOT" "$SCRIPT_DIR" <<'PY'
from pathlib import Path
import sys
root, package = (Path(path) for path in sys.argv[1:])

pyproject = root/'pyproject.toml'
text = pyproject.read_text()
assert text.count('version = "0.1.0"') == 1
text = text.replace('version = "0.1.0"', 'version = "0.2.0"', 1)
text = text.replace('description = "Land-cover classification from NAIP imagery and terrain or LiDAR data"',
                    'description = "Land-cover classification from NAIP imagery, optionally fused with terrain or LiDAR"')
pyproject.write_text(text)

readme = root/'README.md'
text = readme.read_text()
source = (package/'README.md').read_text()
section = source.split('## NAIP-only classification (no DEM or LiDAR)\n', 1)[1].split('## Workflows\n', 1)[0]
assert '## Workflows\n' in text, 'README workflow section missing; stop for manual review'
assert '## NAIP-only classification (no DEM or LiDAR)' not in text
text = text.replace('## Workflows\n', '## NAIP-only classification (no DEM or LiDAR)\n' + section + '## Workflows\n', 1)
old = 'LandFuse classifies land cover by combining four-band aerial imagery with either a bare-earth DEM or a LiDAR-derived canopy height model.'
new = 'LandFuse classifies land cover from high-resolution aerial imagery alone (NAIP-only mode), or combines four-band aerial imagery with either a bare-earth DEM or a LiDAR-derived canopy height model.'
text = text.replace(old, new, 1)
readme.write_text(text)

changelog = root/'CHANGELOG.md'
text = changelog.read_text()
new_intro = (package/'CHANGELOG.md').read_text().split('## v0.1.0 (previous GitHub baseline)', 1)[0]
assert text.startswith('# Changelog\n'), 'CHANGELOG format changed; stop for manual review'
assert '## 0.2.0' not in text, 'CHANGELOG already contains v0.2.0'
text = text.replace('# Changelog\n', new_intro, 1)
changelog.write_text(text)
PY

cd "$ROOT"
if [[ -x .venv/bin/python ]]; then
  PYTHON=.venv/bin/python
else
  if [[ "$NO_INSTALL" -eq 1 ]]; then
    PYTHON=python3
  else
    python3 -m venv .venv
    PYTHON=.venv/bin/python
  fi
fi
if [[ "$NO_INSTALL" -eq 0 ]]; then
  "$PYTHON" -m pip install -e '.[test]'
fi
PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -m pytest -q

git add pyproject.toml README.md CHANGELOG.md \
  src/landfuse/__init__.py src/landfuse/cli.py src/landfuse/contract.py \
  src/landfuse/model.py src/landfuse/raster_ops.py src/landfuse/crossval.py \
  tests/test_imagery_only.py

git commit -m "feat: add NAIP-only land-cover classification (v0.2.0)"
echo "LANDFUSE_V0_2_0_LOCAL_TESTS=PASS"
echo "LANDFUSE_V0_2_0_BRANCH=feature/naip-only-v0.2.0"
if [[ "$PUSH" -eq 1 ]]; then
  git push -u origin feature/naip-only-v0.2.0
  echo "LANDFUSE_V0_2_0_BRANCH_PUSH=COMPLETE"
else
  echo "Branch committed locally. Push with: git push -u origin feature/naip-only-v0.2.0"
fi
