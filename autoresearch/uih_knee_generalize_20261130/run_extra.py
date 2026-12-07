#!/usr/bin/env python3
"""run_extra.py -- the three further comparison methods (recon_extra.py) for several subjects and settings, one card.

Row tokens "<subject>:<method>:<value>[:<contrast>]":
  <method>    l1wav | llr | pnpbm4d       <value> = lambda (l1wav, llr) or BM4D sigma (pnpbm4d)
  <contrast>  T1 | T2 (l1wav, pnpbm4d only; default both one after another; llr always reconstructs both together)
Each row is its own recon_extra.py process; --parallel N runs up to N rows at the same time on this card (the BM4D
denoiser of pnpbm4d runs on the CPU with --threads threads each). A row is claimed atomically in
<KOUT>/arms_extra/claims and skipped when claimed; recon_extra.py itself never overwrites. Before a row starts the files
<KOUT>/arms_extra/STOP and STOP_gpu<N> are looked for; with one of them no further row starts (the running ones finish).
Every row's full output goes to <KOUT>/arms_extra/run_logs/<row>.log on the server; the scored lines are echoed.
No clock value or duration is read or written (time rule).

  gpu.py run --gpu N -- @python autoresearch/uih_knee_generalize_20261130/run_extra.py 6:l1wav:1e-3 6:llr:0.1 ...
  gpu.py run --gpu N -- @python autoresearch/uih_knee_generalize_20261130/run_extra.py --parallel 4 --threads 16 6:pnpbm4d:0.02:T1 ...
  gpu.py run --gpu N -- @python autoresearch/uih_knee_generalize_20261130/run_extra.py --smoke 6:l1wav:1e-3:T1 ...
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
KOUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_uih_knee_t1t2_20261125")
EX = KOUT / "arms_extra"
ap = argparse.ArgumentParser()
ap.add_argument("rows", nargs="+")
ap.add_argument("--parallel", type=int, default=1)
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
assert vis.isdigit(), f"needs exactly one GPU from gpu.py --gpu, got CUDA_VISIBLE_DEVICES={vis!r}"
log = lambda *x: print(*x, flush=True)  # noqa: E731


def parse(tok):
    p = tok.split(":")
    assert len(p) in (3, 4), tok
    si, method, val = int(p[0]), p[1], float(p[2])
    assert method in ("l1wav", "llr", "pnpbm4d") and val > 0, tok
    con = p[3] if len(p) == 4 else None
    assert con in (None, "T1", "T2") and not (method == "llr" and con), tok
    cs = "T1,FLAIR" if con is None else {"T1": "T1", "T2": "FLAIR"}[con]
    key = "lam" if method != "pnpbm4d" else "sigma"
    suffix = f"_{'lam' if key == 'lam' else 'sig'}{val:g}"
    name = f"knee_s{si:02d}_{method}{suffix}" + (f"_{con}" if con else "") + ("_SMOKE" if a.smoke else "")
    topic = KOUT / f"arms/topics/knee_s{si:02d}_af12"
    assert (topic / "scripts/t1t2_common.py").is_file(), f"{tok}: comparator clone {topic} missing"
    out = EX / ("smoke" if a.smoke else "") / f"knee_s{si:02d}_af12"       # smoke outputs stay apart
    cmd = [sys.executable, "-u", str(HERE / "recon_extra.py"), "--topic", str(topic), "--out", str(out),
           "--method", method, f"--{key}", repr(val), "--suffix", suffix, "--contrasts", cs, "--threads", str(a.threads)]
    return name, cmd + (["--smoke"] if a.smoke else [])


plan = [parse(t) for t in a.rows]
assert len({n for n, _ in plan}) == len(plan), "a row is listed twice"
for d in ("claims", "run_logs"):
    (EX / d).mkdir(parents=True, exist_ok=True)
env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH="", CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONDONTWRITEBYTECODE="1",
           OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
running, failed, done = {}, [], []


def stopped():
    return [p.name for p in (EX / "STOP", EX / f"STOP_gpu{vis}") if p.exists()]


def reap(block):
    while running:
        for name, (proc, lf) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            lf.close()
            del running[name]
            text = (EX / "run_logs" / f"{name}.log").read_text()
            for line in text.splitlines():
                if "head PSNR" in line or "Lipschitz" in line or "round trip" in line or "identity error" in line:
                    log(f"   {name}: {line.strip()}")
            ok = rc == 0 and "EXTRA_DONE" in text
            (done if ok else failed).append(name)
            log(f"EXTRA_ROW {name} {'ok' if ok else f'FAILED rc={rc}'}")
            if not ok:
                log("\n".join(text.splitlines()[-15:]))
        if not block or not running:
            return
        time.sleep(5)                                       # poll interval only; nothing is measured or written


for name, cmd in plan:
    while len(running) >= a.parallel:
        reap(False)
        if len(running) >= a.parallel:
            time.sleep(5)
    s = stopped()
    if s:
        log(f"EXTRA_STOPPED before {name} ({s[0]})")
        break
    try:
        (EX / "claims" / name).mkdir()
    except FileExistsError:
        log(f"-- {name}: already claimed, skipped")
        continue
    lf = open(EX / "run_logs" / f"{name}.log", "w")
    log(f"EXTRA_START {name}")
    running[name] = (subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT), lf)
reap(True)
log(f"EXTRA_DONE_ALL ok {len(done)}, failed {failed or 'none'}")
sys.exit(1 if failed else 0)
