#!/bin/bash
# Run from an extracted kit in a fresh directory on Apple silicon.
set -euo pipefail
rev=bd04a1d927dd2f4c8f57856c6f320abd65371fbf
model=0906c46992410a2032c6f5777b887f8f1780a6fd
if [[ ! -x .venv/bin/python ]]; then uv venv --python 3.12 .venv; fi
uv pip install --python .venv/bin/python mlx==0.32.5 numpy==2.5.5 huggingface-hub==2.7.0
if [[ ! -d drift ]]; then
  git init -q drift
  git -C drift fetch --depth 1 https://github.com/kadirnar/drifting-tts.git "$rev"
  git -C drift checkout --detach -q FETCH_HEAD
fi
test "$(git -C drift rev-parse HEAD)" = "$rev"
test -z "$(git -C drift status --porcelain)"
git -C drift apply --check ../drifting-metal.patch
if [[ ! -d pinned ]]; then
  git clone --no-hardlinks --quiet drift pinned
  git -C pinned apply ../drifting-metal.patch
fi
test "$(git -C pinned rev-parse HEAD)" = "$rev"
git -C pinned apply -R --check ../drifting-metal.patch
cmp <(git -C pinned diff --minimal) drifting-metal.patch
mkdir -p weights
while read -r hash file; do
  if [[ ! -f "$file" ]]; then
    curl -fSL --retry 3 -o "$file.part" "https://huggingface.co/Vyvo/drifting-tts-tr/resolve/$model/mlx/${file##*/}"
    mv "$file.part" "$file"
  fi
done < weights.sha256
shasum -a 256 -c weights.sha256
PYTHONPATH=pinned .venv/bin/python check_activation.py

