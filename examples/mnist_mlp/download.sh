#!/usr/bin/env bash
# Fetches MNIST into a cache directory outside the repository and leaves the
# IDX files uncompressed, which is the form the reader expects.
set -euo pipefail

target="${1:-${TENSORA_MNIST_DIR:-$HOME/.cache/tensora/mnist}}"
base="https://storage.googleapis.com/cvdf-datasets/mnist"

files=(
    train-images-idx3-ubyte
    train-labels-idx1-ubyte
    t10k-images-idx3-ubyte
    t10k-labels-idx1-ubyte
)

mkdir -p "$target"
for file in "${files[@]}"; do
    if [[ -f "$target/$file" ]]; then
        echo "have $file"
        continue
    fi
    echo "fetching $file"
    curl -fsSL "$base/$file.gz" -o "$target/$file.gz"
    gunzip -f "$target/$file.gz"
done

echo "MNIST ready in $target"
