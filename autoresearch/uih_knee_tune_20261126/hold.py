#!/usr/bin/env python3
"""hold.py -- placeholder claims that make a running chain skip rows, so it ends at the next row boundary (CPU).

run_knee.py skips a row whose claim directory exists. `make` creates the claim directories of the named
experiments with a HOLD marker file inside; `release` removes them again, and only those that carry the marker and
have no output at all, so a real claim or a started row is never touched. Used to hand a card to another study
without stopping a training (GPU rule: a job over the share ends at the next row boundary).

  gpu.py run --cpu -- @python autoresearch/uih_knee_tune_20261126/hold.py make    EXP [EXP ...]
  gpu.py run --cpu -- @python autoresearch/uih_knee_tune_20261126/hold.py release EXP [EXP ...]
"""
import sys
from pathlib import Path

OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_uih_knee_t1t2_20261125")
RES = OUT / "trainer/results_arc"
mode, exps = sys.argv[1], sys.argv[2:]
assert mode in ("make", "release") and exps
for e in exps:
    c = OUT / "claims" / e
    outs = [RES / f"{e}.log", RES / f"{e}_score.json", RES / e, RES / f"{e}_volumes.npz"]
    if mode == "make":
        try:
            c.mkdir()
        except FileExistsError:
            print("ALREADY CLAIMED, not held:", e, flush=True)
            continue
        (c / "HOLD").write_text("placeholder of hold.py\n")
        print("HELD", e, flush=True)
    else:
        if not (c / "HOLD").is_file():
            print("NO HOLD MARKER, left alone:", e, flush=True)
            continue
        assert [p.name for p in c.iterdir()] == ["HOLD"] and not any(p.exists() for p in outs), f"{e}: not an untouched placeholder"
        (c / "HOLD").unlink()
        c.rmdir()
        print("RELEASED", e, flush=True)
print("HOLD_DONE", mode, flush=True)
