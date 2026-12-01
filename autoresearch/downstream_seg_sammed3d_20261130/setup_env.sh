#!/bin/bash
# setup_env.sh -- private venv + weights for SAM-Med3D-turbo on amax. Touches no shared environment:
#   * venv /home/congcongliu/.venvs/sammed3d, built from nvgen's python with --system-site-packages
#     (same recipe as the earlier MedSAM venv); torch / numpy / scipy / monai are pinned to the versions
#     nvgen already has, so pip cannot upgrade them;
#   * weights from hf-mirror (huggingface.co is not reachable from amax), resumable download, sha256 printed;
#   * reference code: /home/congcongliu/src/SAM-Med3D (cloned read-only, commit printed).
# Run: gpu.py run --cpu -- /bin/bash autoresearch/downstream_seg_sammed3d_20261130/setup_env.sh
set -euo pipefail
BASE=/home/congcongliu/anaconda3/envs/nvgen/bin/python
VENV=/home/congcongliu/.venvs/sammed3d
W=/home/congcongliu/models/sam-med3d
URL=https://hf-mirror.com/blueyo0/SAM-Med3D/resolve/main/sam_med3d_turbo.pth

if [ ! -x "$VENV/bin/python" ]; then
  "$BASE" -m venv --system-site-packages "$VENV"
fi
CON=$(mktemp)
"$BASE" - > "$CON" <<'EOF'
import importlib
for m, n in [("torch", "torch"), ("numpy", "numpy"), ("scipy", "scipy"), ("monai", "monai"),
             ("nibabel", "nibabel"), ("SimpleITK", "SimpleITK"), ("huggingface_hub", "huggingface_hub")]:
    print(f"{n}=={importlib.import_module(m).__version__.split('+')[0]}")
EOF
echo "## constraints"; cat "$CON"
"$VENV/bin/python" -m pip install -q -c "$CON" torchio medim
rm -f "$CON"

mkdir -p "$W"
curl -sS -L --fail -C - --retry 30 --retry-delay 5 --retry-all-errors -o "$W/sam_med3d_turbo.pth" "$URL"
echo "## weights"; sha256sum "$W/sam_med3d_turbo.pth"; stat -c "%s bytes" "$W/sam_med3d_turbo.pth"

echo "## versions"
PYTHONNOUSERSITE=1 "$VENV/bin/python" - <<'EOF'
import torch, numpy, torchio, medim, sys
print("python", sys.version.split()[0], "torch", torch.__version__, "numpy", numpy.__version__,
      "torchio", torchio.__version__, "medim", getattr(medim, "__version__", "?"))
EOF
echo "## SAM-Med3D commit"; git -C /home/congcongliu/src/SAM-Med3D rev-parse HEAD
echo SETUP_OK
