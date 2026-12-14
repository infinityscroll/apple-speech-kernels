#!/bin/bash
set -euo pipefail
mkdir -p results
bench() {
  local file="$1" folder="$2"
  shift 2
  echo "Running $file"
  PYTHONPATH="$PWD/$folder" .venv/bin/python "$folder/scripts/bench_mlx_ttfa.py" --model "$PWD/weights" \
      --runs 10 --warmup 2 --out "results/$file.json" "$@"
}
bench base-stock drift --vocoder bigvgan-base-ft
bench base-before drift --vocoder bigvgan-base-ft --fused-activations
bench base-tiled pinned --vocoder bigvgan-base-ft --fused-activations
bench vocos drift --vocoder vocos-ft
bench v2-tiled pinned --fused-activations
bench v2-before drift --fused-activations
bench v2-stock drift

