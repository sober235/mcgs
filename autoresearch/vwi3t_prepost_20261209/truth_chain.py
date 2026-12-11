#!/usr/bin/env python3
"""truth_chain.py -- one card, one job: truth_vwi.py (CS-SENSE truth, pre and post) for several subjects in turn.

  gpu_claim.py run --allow-share --mem-mib 42000 -- @python autoresearch/vwi3t_prepost_20261209/truth_chain.py \
      --subjects V02,V04,... --gpu {gpu}
Before each subject it waits until that subject's preparation is complete (work_pre/prep.json and work_post/prep.json,
written by prep_vwi.py from cpu_chain.py); it polls every 60 s for at most --wait_h hours per subject. A subject whose
truth already exists (truth_crop0.8/truth_selection.json) is skipped. A failing truth is reported and the chain goes
on to the next subject; exit 1 at the end if any failed. truth_vwi.py sets CUDA_VISIBLE_DEVICES itself, so --gpu is the
physical card. No clock value is printed.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path("/data2/congcong/code/codex_artifacts/mcgs_vwi3t_prepost_20261209")
ap = argparse.ArgumentParser()
ap.add_argument("--subjects", required=True)
ap.add_argument("--gpu", type=int, required=True)
ap.add_argument("--csm_crop", default="0.8")
ap.add_argument("--wait_h", type=float, default=12.0)
a = ap.parse_args()
subs = [s for s in a.subjects.split(",") if s]
assert "V13" not in subs, "V13 is excluded (post scan aborted)"
rcs = {}
for s in subs:
    S = OUT / "subjects" / s
    if (S / f"truth_crop{a.csm_crop}" / "truth_selection.json").exists():
        print(f"CHAIN truth {s} exists, skipped", flush=True)
        continue
    ready = lambda: all((S / f"work_{sc}" / "prep.json").exists() for sc in ("pre", "post"))
    n = 0
    while not ready() and n < a.wait_h * 60:
        time.sleep(60)
        n += 1
    if not ready():
        print(f"CHAIN truth {s} rc=NOPREP (preparation not complete after {a.wait_h} h)", flush=True)
        rcs[s] = "noprep"
        continue
    rc = subprocess.run([sys.executable, "-u", str(HERE / "truth_vwi.py"), "--subject", s, "--gpu", str(a.gpu),
                         "--csm_crop", a.csm_crop]).returncode
    print(f"CHAIN truth {s} rc={rc}", flush=True)
    rcs[s] = rc
print(f"CHAIN DONE {rcs}", flush=True)
sys.exit(1 if any(v not in (0,) for v in rcs.values()) else 0)
