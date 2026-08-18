#!/usr/bin/env bash
# Fetches the tiny-shakespeare corpus into a cache directory outside the repository.
set -euo pipefail

target="${1:-${TENSORA_TEXT_DIR:-$HOME/.cache/tensora/text}}"
url="https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

mkdir -p "$target"
if [[ -f "$target/shakespeare.txt" ]]; then
    echo "have shakespeare.txt"
else
    curl -fsSL "$url" -o "$target/shakespeare.txt"
fi

echo "corpus ready in $target/shakespeare.txt"
