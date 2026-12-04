#!/usr/bin/env bash
# Kaggle needs the file name 2025320061_final.csv: submit any CSV under that name without renaming the local file.
# Usage: bash submit.sh outputs/fused_top10.csv ["message"]   (message defaults to the local file name)
set -euo pipefail
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT
cp "$1" "$tmp_dir/2025320061_final.csv"
kaggle competitions submit -c big-data-analysis-final-project-1 -f "$tmp_dir/2025320061_final.csv" \
    -m "${2:-$(basename "$1")}"
