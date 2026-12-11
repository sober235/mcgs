#!/usr/bin/env python3
"""cpu_chain.py -- CPU only, one job: for each subject, probe_vwi.py then prep_vwi.py (k-space, mask, coil maps).

  gpu.py run --cpu -- @python autoresearch/vwi3t_prepost_20261209/cpu_chain.py --subjects V02,V03,...
A failing probe skips that subject's preparation; the chain goes on to the next subject and exits 1 at the end if any
step failed. Both scripts skip work that is already complete (prep_vwi.py: prep.json present). No clock value is printed.
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--subjects", required=True)
a = ap.parse_args()
subs = [s for s in a.subjects.split(",") if s]
assert "V13" not in subs, "V13 is excluded (post scan aborted)"
rcs = {}
for s in subs:
    rc = subprocess.run([sys.executable, "-u", str(HERE / "probe_vwi.py"), "--subjects", s]).returncode
    print(f"CHAIN probe {s} rc={rc}", flush=True)
    rcs[f"probe_{s}"] = rc
    if rc:
        continue
    rc = subprocess.run([sys.executable, "-u", str(HERE / "prep_vwi.py"), "--subjects", s]).returncode
    print(f"CHAIN prep {s} rc={rc}", flush=True)
    rcs[f"prep_{s}"] = rc
print(f"CHAIN DONE {rcs}", flush=True)
sys.exit(1 if any(rcs.values()) else 0)
