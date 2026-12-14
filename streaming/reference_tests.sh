#!/bin/bash
set -euo pipefail
uv pip install --python .venv/bin/python -r test-requirements.txt
export HF_HOME="$PWD/test-hub" MPLCONFIGDIR="$PWD/mpl-data"
.venv/bin/python - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download

revision = "c329ede9e9bbc100ddf5c91e2330a61921262370"
location = Path(snapshot_download("nvidia/bigvgan_v2_24khz_100band_256x", revision=revision,
                allow_patterns=["*.py","config.json","LICENSE","alias_free_activation/**"]))
assert location.name == revision and (location/"bigvgan.py").exists()
# Drifting's test helper resolves its reference from the default branch.
# This private test directory pins that lookup to the downloaded revision.
ref = location.parent.parent/"refs"/"main"
ref.parent.mkdir(exist_ok=True)
ref.write_text(revision)
PY
export HF_HUB_OFFLINE=1
cd pinned
../.venv/bin/python -m pytest -q -rs tests/test_mlx_bigvgan.py tests/test_bench_mlx_ttfa.py
