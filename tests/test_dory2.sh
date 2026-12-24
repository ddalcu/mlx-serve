#!/bin/bash
# Exercise the in-tree Dory plugin with the published 8-bit MLX weights.
set -euo pipefail
cd "$(dirname "$0")/.."
source tests/_lib_models.sh
pack="${DORY2_MODEL:-$(find_model netprojects/Nemotron-Labs-Dory2.0-4B-MLX-8bit || true)}"
if [[ -z "$pack" ]] || ! model_fits "$pack"; then
    echo "SKIP: Dory 2.0 4B 8-bit pack missing or does not fit"
    exit 0
fi
exec python3 tests/dory2_parity.py "$pack"
