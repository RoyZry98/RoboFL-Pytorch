#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"

cd "${ROOT}/assets"
"${PYTHON}" _download.py
for archive in background_texture.zip embodiments.zip objects.zip; do
    unzip -n "${archive}"
    rm -- "${archive}"
done
cd "${ROOT}"
"${PYTHON}" script/update_embodiment_config_path.py
