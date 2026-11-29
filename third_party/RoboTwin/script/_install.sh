#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"

"${PYTHON}" -m pip install -r "${ROOT}/script/requirements.txt"
"${PYTHON}" -m pip install --no-build-isolation \
    'git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9' \
    'git+https://github.com/NVlabs/curobo.git@v0.7.8'
