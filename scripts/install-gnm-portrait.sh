#!/bin/bash
# Add the v4 neutral template and Stella's native vertex stage to a local avatar pack.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "usage: $0 <gnm_head.npz> <face-talk/mac/build/Metal>" >&2
    exit 2
fi
pack="$HOME/.mlx-serve/gnm"
shader="$2/face.vertex-71e620d98f12b7b2.metallib"
[[ -f "$pack/gnm.bin" ]] || { echo "Install the avatar pack first." >&2; exit 1; }
[[ ! -e "$pack/portrait" ]] || { echo "Portrait pack already installed." >&2; exit 1; }
check() {
    local hash
    hash=$(shasum -a 256 "$1")
    [[ ${hash%% *} == "$2" ]] || { echo "Unexpected asset: $1" >&2; exit 1; }
}
check "$1" 89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44
check "$shader" 10e4e6007dbcc2c0706b80cc49781dcd631e438309269c9a5d2316a3261b16d3
stage=$(mktemp -d "$pack/portrait.XXXXXXXX")
# The pinned .npy entries have a 128-byte header.
for key in template_vertex_positions template_joint_positions; do
    unzip -p "$1" "$key.npy" | tail -c +129 >> "$stage/neutral.bin"
done
[[ $(stat -f%z "$stage/neutral.bin") == 213900 ]]
unzip -p "$1" triangle_uvs.npy | tail -c +129 > "$stage/uv.bin"
[[ $(stat -f%z "$stage/uv.bin") == 847776 ]]
cp "$shader" "$stage/face.metallib"
mv "$stage" "$pack/portrait"
echo "$pack/portrait"
