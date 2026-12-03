#!/usr/bin/env python3
"""fix_record_settings.py -- one correction of recon_data/training_settings.json of the record edition (2026-12-02):
promote_record.py first wrote the tuning ledger's "primary_margins" under the name head_psnr_margins_over_gs_joint_p5,
but these are margins over the best OTHER arm (the topic's score_candidate.py: best value of any other arm in
logs/rescore.json, every GS-single run counted, joint GS arms excluded), not over gs_joint_p5. The values are kept;
the key is renamed, the run's own head scores and a note are added (as promote_record.py now writes them), and
recon_data/MANIFEST.json gets the new size and SHA-256. Nothing else changes. CPU only, no server time stamp.

  gpu.py run --cpu -- @python autoresearch/peds_af12_optimal_20261128/fix_record_settings.py --src NEW_FOLDER
"""
import argparse
import hashlib
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--ledger", default="/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_peds_af12_tune_20261130/experiments.jsonl")
a = ap.parse_args()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
d = Path(a.src) / "recon_data"
f, m = d / "training_settings.json", d / "MANIFEST.json"
man = json.loads(m.read_text())
assert sha(f) == man["files"]["training_settings.json"]["sha256"], "training_settings.json differs from MANIFEST.json"
s = json.loads(f.read_text())
assert "head_psnr_margins_over_gs_joint_p5" in s, "already corrected"
row = [r for r in map(json.loads, open(a.ledger)) if r.get("exp") == s["run"]]
assert len(row) == 1
row = row[0]
assert s["head_psnr_margins_over_gs_joint_p5"] == row["primary_margins"]
out = {}
for k, v in s.items():
    if k == "head_psnr_margins_over_gs_joint_p5":
        out["head_scores"] = row["primary"]
        out["head_margins_over_best_other_arm"] = v
        out["margins_note"] = ("the topic's scripts/score_candidate.py: this run minus the best value any other arm "
                               "reaches in logs/rescore.json (every GS-single run counted, joint GS arms excluded); "
                               "positive = MC-GS better")
    else:
        out[k] = v
f.write_text(json.dumps(out, indent=2))
man["files"]["training_settings.json"].update(bytes=f.stat().st_size, sha256=sha(f))
m.write_text(json.dumps(man, indent=2))
assert sha(f) == json.loads(m.read_text())["files"]["training_settings.json"]["sha256"]
print("training_settings.json corrected:", sha(f), "; MANIFEST.json:", sha(m), flush=True)
print("DONE", flush=True)
