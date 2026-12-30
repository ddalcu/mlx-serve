#!/bin/bash
# Stage a local Face Talk avatar pack. Never overwrite an existing installation.
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "usage: $0 <v4_0 directory> <ai_edge_litert directory> <Stella gnm.bin>" >&2
    exit 2
fi
dest="$HOME/.mlx-serve/gnm"
if [[ -e "$dest" ]]; then
    echo "Already installed at $dest" >&2
    exit 1
fi
for file in "$1"/tflite/{glr_head_small,gmr_head}/{model.tflite,metadata.json} "$2/libLiteRt.dylib" "$3"; do
    test -f "$file" || { echo "Missing $file" >&2; exit 1; }
done
mkdir -p "$HOME/.mlx-serve"
stage="$(mktemp -d "$HOME/.mlx-serve/gnm.XXXXXXXX")"
mkdir -p "$stage/tflite/"{glr_head_small,gmr_head}
for name in glr_head_small gmr_head; do
    cp "$1/tflite/$name/model.tflite" "$stage/tflite/$name/"
    cp "$1/tflite/$name/metadata.json" "$stage/tflite/$name/"
done
cp "$2/libLiteRt.dylib" "$stage/"
cp "$3" "$stage/gnm.bin"
mv "$stage" "$dest"
echo "$dest"
