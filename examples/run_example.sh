#!/usr/bin/env bash
set -euo pipefail

# Run this script from anywhere inside the cloned EvoPAG repository.
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

# Extra command-line arguments are passed through.
# Example CPU fallback: bash examples/run_example.sh --allow-cpu
evopag design \
  --input examples/seed_peptides.csv \
  --out example_output \
  --num-peptides 5 \
  "$@"

echo
echo "Generated peptides:"
cat example_output/generated.fasta
