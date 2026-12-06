#!/usr/bin/env bash
# Rewrite src/kernels/digests.txt's lines for the GGUF CUDA kernels. Run after editing any of them:
# `mlx.kernels` hashes every embedded kernel file at test time and fails on a mismatch.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../src"
files=(sdk/quant/gguf/cuda/*.cu kernels/mlp/swiglu_joined.cu)
grep -v -E "sdk/quant/gguf/cuda/|kernels/mlp/swiglu_joined.cu" kernels/digests.txt > /tmp/digests.$$
for f in "${files[@]}"; do printf "%s  %s\n" "$(sha256sum "$f" | cut -d' ' -f1)" "$f" >> /tmp/digests.$$; done
sort -k2 /tmp/digests.$$ > kernels/digests.txt
rm -f /tmp/digests.$$
echo "digests refreshed for ${#files[@]} files"
