#!/usr/bin/env python3
"""tune2.py -- one candidate of the second knee MC-GS tuning loop (autoresearch, 2026-12-02; program.md).

A round is rounds/<round>.json: {"keeper": [trainer args appended to the brain recipe], "candidates": {"<name>":
[the change of this candidate, as trainer args]}}. This script trains ONE candidate (--cand) of one round through
../uih_knee_t1t2_20261125/run_knee.py (S06, seed 42 unless --seed, no volumes unless --volumes), experiment tag
<round>_<name>, and writes the scores to MCGS_ARTIFACT_DIR/<round>_<name>[_seedN][_sNN]_<row>.json.
Nothing is overwritten (run_knee.py claims its experiment names). No clock value is read or written.

  gpu.py run --gpu N -- @python autoresearch/uih_knee_tune2_20261202/tune2.py --round k2r1 --cand priv120k
  gpu.py run --gpu N -- @python autoresearch/uih_knee_tune2_20261202/tune2.py --round k2r1 --cand X --row single_T2
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "uih_knee_t1t2_20261125/run_knee.py"
OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_uih_knee_t1t2_20261125")
ap = argparse.ArgumentParser()
ap.add_argument("--round", required=True)
ap.add_argument("--cand", required=True)
ap.add_argument("--subject", type=int, default=6)
ap.add_argument("--row", default="full", choices=["full", "single_T1", "single_T2"])
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--volumes", action="store_true")
ap.add_argument("--trainer_dir", default="trainer", help="run_knee.py --trainer_dir (a patched copy, e.g. trainer_k2t1)")
ap.add_argument("--dry", action="store_true", help="print the run_knee.py command and stop")
ap.add_argument("--smoke", action="store_true", help="run_knee.py --smoke: 30 iterations, into <OUT>/smoke")
ap.add_argument("--tag_suffix", default="", help="appended to the experiment tag (e.g. to run the same candidate twice)")
a = ap.parse_args()
R = json.load(open(HERE / "rounds" / f"{a.round}.json"))
assert a.cand in R["candidates"], f"{a.cand} not in round {a.round}: {sorted(R['candidates'])}"
change = R["candidates"][a.cand]
tag = f"{a.round}_{a.cand}{a.tag_suffix}"
SD = "" if a.seed == 42 else f"_seed{a.seed}"          # run_knee.py puts the same suffix into its experiment names
SUBJ = "" if a.subject == 6 else f"_s{a.subject:02d}"
TD = R.get("trainer_dir", a.trainer_dir)              # a round may name its trainer copy
cmd = [sys.executable, "-u", str(RUN), "--subject", str(a.subject), "--rows", a.row, "--tag", tag, "--seed", str(a.seed),
       *([] if a.volumes else ["--no_volumes"]), *([] if TD == "trainer" else ["--trainer_dir", TD]),
       *(["--smoke"] if a.smoke else []),
       "--extra", *R["keeper"], *change]
print("cmd:", " ".join(cmd[2:]), flush=True)
if a.dry:
    sys.exit(0)
rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
p = OUT / ("smoke/" if a.smoke else "") / f"{TD}/results_arc/knee_s{a.subject:02d}{SD}_{tag}_{a.row}_score.json"
row = dict(round=a.round, name=a.cand, row=a.row, seed=a.seed, subject=a.subject, change=change, keeper=R["keeper"], rc=rc,
           trainer_dir=TD,
           score_file=p.name, score_found=p.exists())
if p.exists():
    s = json.load(open(p))
    for k, blk in (("T1", "plain"), ("T2", "contrast")):
        if s.get(blk):
            key = k if a.row == "full" else a.row.split("_")[1]
            row[key] = {m: s[blk][m] for m in ("head_psnr", "head_ssim", "head_hfen", "nmse")}
    row.update(npts=s.get("npts"), vram_gb=s.get("vram_gb"))
print(json.dumps(row), flush=True)
art = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
(art / f"{tag}{SD}{SUBJ}_{a.row}{'_smoke' if a.smoke else ''}.json").write_text(json.dumps(row) + "\n")
print("CAND_DONE", tag, "rc", rc, flush=True)
