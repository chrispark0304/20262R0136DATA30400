#!/usr/bin/env bash
# Runs the full pipeline. Data must be in data/ (see README.md).
set -euo pipefail
cd "$(dirname "$0")"

python3 src/bm25.py
