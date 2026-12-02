#!/bin/bash
# setup_bundle.sh -- MONAI bundle brats_mri_segmentation (weights + configs) from hf-mirror into a private folder on amax.
#   * nothing is installed: inference runs in the existing private venv /home/congcongliu/.venvs/sammed3d
#     (nvgen python with system site packages: monai, torch, nibabel are nvgen's own versions);
#   * huggingface.co is not reachable from amax, hf-mirror is; files are fetched at a fixed revision (the repo's
#     current commit, recorded in REVISION) and model.pt is checked against the LFS sha256 the hub publishes.
# Run: gpu.py run --cpu -- /bin/bash autoresearch/downstream_seg_brats_segresnet_20261201/setup_bundle.sh
set -euo pipefail
REPO=MONAI/brats_mri_segmentation
M=https://hf-mirror.com
W=/home/congcongliu/models/monai-brats-segresnet
PY=/home/congcongliu/.venvs/sammed3d/bin/python
mkdir -p "$W/models" "$W/configs" "$W/docs"

curl -sS -L --fail --retry 10 --retry-delay 5 -o "$W/api.json" "$M/api/models/$REPO?blobs=true"
REV=$("$PY" -s -c 'import json,sys; print(json.load(open(sys.argv[1]))["sha"])' "$W/api.json")
echo "$REV" > "$W/REVISION"
echo "## revision $REV"

for f in models/model.pt configs/inference.json configs/train.json configs/metadata.json docs/README.md LICENSE; do
  curl -sS -L --fail --retry 30 --retry-delay 5 --retry-all-errors -o "$W/$f" "$M/$REPO/resolve/$REV/$f"
done

echo "## files"
( cd "$W" && sha256sum models/model.pt configs/*.json docs/README.md LICENSE && stat -c "%s bytes %n" models/model.pt )

echo "## LFS check"
"$PY" -s - "$W" <<'EOF'
import hashlib, json, sys
w = sys.argv[1]
api = json.load(open(f"{w}/api.json"))
lfs = {s["rfilename"]: (s.get("lfs") or {}).get("sha256") for s in api.get("siblings", [])}
h = hashlib.sha256(open(f"{w}/models/model.pt", "rb").read()).hexdigest()
want = lfs.get("models/model.pt")
print("model.pt sha256", h)
print("hub lfs sha256 ", want)
if want is None:
    print("LFS_SHA_NOT_PUBLISHED_BY_MIRROR")
elif want != h:
    sys.exit("LFS_SHA_MISMATCH")
else:
    print("LFS_SHA_MATCH")
EOF

echo "## load check"
"$PY" -s - "$W" <<'EOF'
import sys, torch, monai
from monai.networks.nets import SegResNet
w = sys.argv[1]
sd = torch.load(f"{w}/models/model.pt", map_location="cpu", weights_only=True)
if isinstance(sd, dict) and isinstance(sd.get("model"), dict):
    sd = sd["model"]
net = SegResNet(blocks_down=[1, 2, 2, 4], blocks_up=[1, 1, 1], init_filters=16, in_channels=4, out_channels=3,
                dropout_prob=0.2)
net.load_state_dict(sd, strict=True)
print("strict load ok:", len(sd), "tensors; monai", monai.__version__, "torch", torch.__version__)
EOF
echo SETUP_OK
