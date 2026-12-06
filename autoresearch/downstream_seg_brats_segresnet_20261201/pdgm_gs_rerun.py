#!/usr/bin/env python3
"""pdgm_gs_rerun.py -- round 2 of README.md: the two GS arms of the PDGM AF16 line with the paper's current method.

The September GS arms of this line (T/recon/<case>/gs_joint, gs_single_*) were trained with the early `ce` recipe of
T/scripts/gs_recipe.py: 600 000 Gaussians, edge-weighted TV only (no wavelet prior, no phase TV, no cross-contrast
guide), raw render without data consistency. That is not the method the paper describes. This script trains, per
case, the commands of the three RECORDED runs of the framework ablation on the UIH pre/post AF16 pair:

  full         tn_ce_fin_full_vol    MC-GS with the tuned coupling (the framework-ablation record, 2026-12-03)
  single_pre   fw_ce_nojoint_pre     independent single-contrast GS: same priors, same number of Gaussians per scan
  single_post  fw_ce_nojoint_post

The command of a row is the recorded run's own argv (read from its *_score.json), with ONLY --exp, --gpu and
--base_cfg replaced. The base config is the recorded one (CE_retro_cssense_af16/configs/ce_retro_af16.yaml) with ONLY
the six data paths replaced. Nothing is tuned on these cases; one run per case and row, seed 42; an existing output
is never overwritten and never rerun.

Data = the same simulated acquisition every other arm of this line read: the noisy k-space of
T/sim/<case>/work_<scan>/ksp_full.npy in the trainer's layout (coil, x, z, y), the coil maps and the mask of
T/sim/<case>/gs_<scan>/. --prep checks that the new file, masked, equals gs_<scan>/ksp.h5 on every sampled point.
CORRECTION (2026-12-05 23:51 PST, found after the first row, before any downstream score): ksp_full.npy is ALREADY
undersampled (zero energy on every unsampled point; "full" is only its array size). The trainer still takes the
path of the paper's retrospective experiments (presampled: false) and applies the mask itself (a no-op here), so
its "fully sampled image" is the zero-filled image. Consequences: (1) no fully sampled data and no truth reaches
the training in any form; (2) the intensity scale is the 99.9th percentile of the zero-filled image (case 0004:
1.148 / 1.898, i.e. 0.87 / 0.75 of the same percentile of the truth image), not of a fully sampled image as in the
paper's retrospective runs; (3) every score the trainer prints (PSNR, SSIM, ...) is against the zero-filled image
and is NOT a reconstruction score. Output = the hard-data-consistency image (the paper's output), exported to
OUT/recon/<case>/gs_{joint,single}_v2_{pre,post}_complex.npy in the trainer's layout (transpose (0, 2, 1) to truth).

Trainer = a copy of arc/, paired_gs/, diag_artefact/ of the source worktree at 54f8a2a, checked file by file against
that worktree (same procedure as ce_af16_ablation_20261110/abl_framework.py). Nothing is written outside OUT.
Two workers (one per GPU) can share the row list: a row with a claim directory is skipped.

  gpu.py run --cpu   -- @python .../pdgm_gs_rerun.py --prep                 data files, configs, all checks
  gpu.py run --cpu   -- @python .../pdgm_gs_rerun.py --dry                  print the commands
  gpu.py run --gpu N -- @python .../pdgm_gs_rerun.py --smoke --rows 0004:full 0004:single_post
  gpu.py run --gpu N -- @python .../pdgm_gs_rerun.py [--rows ...]
  gpu.py run --cpu   -- @python .../pdgm_gs_rerun.py --table
  gpu.py run --cpu   -- @python .../pdgm_gs_rerun.py --check [--smoke]      orientation / validity of the exports

No clock value and no measured duration is written to the record or the log (times are taken on the launching machine).
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

SRC = Path("/data0/congcong/code/GS/mcgs_sg2x2_wt")
SRC_HEAD = "54f8a2a3bef402e785314b748f730a9623ca9d43"
CODE_DIRS = ("arc", "paired_gs", "diag_artefact")
ABL = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_framework_ablation_20261110")
REC = ABL / "trainer/results_arc"
REC_RUN = {"full": "tn_ce_fin_full_vol", "single_pre": "fw_ce_nojoint_pre", "single_post": "fw_ce_nojoint_post"}
REC_CFG = {"single_pre": ABL / "configs/ce_single_pre.yaml", "single_post": ABL / "configs/ce_single_post.yaml"}
SEPT_CFG = Path("/data0/congcong/code/GS/Results_20260908/CE_retro_cssense_af16/configs/ce_retro_af16.yaml")
T = Path("/data0/congcong/code/GS/Results_20260908/CE_retro_af16")
OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_downstream_pdgm_gsrerun_20261205")
CASES = ["UCSF-PDGM-0004", "UCSF-PDGM-0023", "UCSF-PDGM-0031", "UCSF-PDGM-0053"]
KINDS = ("full", "single_pre", "single_post")
ALL_ROWS = [f"{c[-4:]}:{k}" for c in CASES for k in KINDS]
KEYS = ("head_psnr", "head_ssim", "head_hfen", "nmse")
SKIP = ("--exp", "--gpu", "--base_cfg")
log = lambda *a: print(*a, flush=True)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--rows", nargs="+", default=ALL_ROWS, choices=ALL_ROWS)
ap.add_argument("--prep", action="store_true", help="CPU: write and verify the k-space files and the configs")
ap.add_argument("--dry", action="store_true", help="CPU: print the commands of --rows, run nothing")
ap.add_argument("--smoke", action="store_true", help="30 iterations into OUT/smoke")
ap.add_argument("--table", action="store_true", help="CPU: the trainer's own scores of the finished rows")
ap.add_argument("--check", action="store_true", help="CPU: orientation and validity check of the exported volumes")
args = ap.parse_args()
root = OUT / "smoke" if args.smoke else OUT
TR, RES, CFG, DATA = root / "trainer", root / "trainer/results_arc", OUT / "configs", OUT / "data"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    return subprocess.run(["git", "-C", str(SRC), *a], check=True, capture_output=True, text=True).stdout


def ensure_trainer():
    """Copy the three code directories once, then check every git-tracked file of the copy against the source
    worktree, which must be clean at SRC_HEAD for these directories."""
    assert git("rev-parse", "HEAD").strip() == SRC_HEAD, "source worktree moved"
    assert git("status", "--porcelain", "--", *CODE_DIRS).strip() == "", "source worktree has local changes"
    if not TR.exists():
        root.mkdir(parents=True, exist_ok=True)
        tmp = root / f"trainer.tmp{os.getpid()}"
        for d in CODE_DIRS:
            shutil.copytree(SRC / d, tmp / d, ignore=shutil.ignore_patterns("__pycache__", "results_arc"))
        try:
            tmp.rename(TR)
        except OSError:                      # another worker won the race
            shutil.rmtree(tmp)
    tracked = [f for f in git("ls-files", "--", *CODE_DIRS).splitlines() if f]
    bad = [f for f in tracked if not (TR / f).is_file() or sha(TR / f) != sha(SRC / f)]
    assert not bad, f"trainer copy differs from the source worktree: {bad[:10]}"
    RES.mkdir(exist_ok=True)
    return len(tracked)


def recorded(kind):
    """(argv of the recorded run without --exp/--gpu/--base_cfg, its base config path)"""
    argv = json.load(open(REC / f"{REC_RUN[kind]}_score.json"))["argv"]
    out, base, i = [], None, 0
    while i < len(argv):
        if argv[i] in SKIP:
            if argv[i] == "--base_cfg":
                base = Path(argv[i + 1])
            i += 2
            continue
        out.append(argv[i])
        i += 1
    assert base == (SEPT_CFG if kind == "full" else REC_CFG[kind]), f"{kind}: recorded base config is {base}"
    assert "--save_volumes" in out and ("--trainer" in out) == (kind != "full")
    return out


def single_of(cfg, slot):
    """abl_framework.single_cfg: the joint config with the other contrast removed"""
    import copy
    c = copy.deepcopy(cfg)
    c["data"] = {"plain": c["data"][slot]}
    return c


def case_cfgs(case):
    """the three configs of a case, written once (an existing file must have the same content)"""
    import yaml
    sept = yaml.safe_load(open(SEPT_CFG))
    for kind, slot in (("single_pre", "plain"), ("single_post", "contrast")):      # the recorded derivation
        assert yaml.safe_load(open(REC_CFG[kind])) == single_of(sept, slot), f"recorded {kind} config is not derived from {SEPT_CFG}"
    cfg = yaml.safe_load(open(SEPT_CFG))
    for slot, scan in (("plain", "pre"), ("contrast", "post")):
        b = cfg["data"][slot]
        assert b["name"] == scan and b["presampled"] is False and b["mask_type"] == "external"
        b["data_path"] = str(DATA / case / f"{scan}_kspace.h5")
        b["csm_path"] = str(T / "sim" / case / f"gs_{scan}" / "csm.h5")
        b["mask_path"] = str(T / "sim" / case / f"gs_{scan}" / "mask.h5")
    diff = {k for k in sept if k != "data" and sept[k] != cfg[k]}
    assert not diff and set(sept) == set(cfg), diff
    out = {}
    CFG.mkdir(parents=True, exist_ok=True)
    for kind, c in (("full", cfg), ("single_pre", single_of(cfg, "plain")), ("single_post", single_of(cfg, "contrast"))):
        p = CFG / f"{case}_{kind}.yaml"
        text = yaml.safe_dump(c, sort_keys=False)
        if p.exists():
            assert p.read_text() == text, f"{p} exists with different content"
        else:
            tmp = p.with_suffix(f".tmp{os.getpid()}")
            tmp.write_text(text)
            os.replace(tmp, p)
        out[kind] = p
    return out


def prep(case):
    """noisy (already undersampled) k-space in the trainer's layout; proof that it is the acquisition the other arms read"""
    import h5py
    import numpy as np
    for scan in ("pre", "post"):
        w, g = T / "sim" / case / f"work_{scan}", T / "sim" / case / f"gs_{scan}"
        k = np.ascontiguousarray(np.load(w / "ksp_full.npy").transpose(0, 1, 3, 2)).astype(np.complex64)
        with h5py.File(g / "mask.h5", "r") as f:
            mk = f["mask"][:]
        assert bool((mk == mk[:1]).all()), "mask differs between coils"
        m = mk[0] > 0
        assert np.array_equal(m, np.load(w / "mask2d.npy").transpose(0, 2, 1) > 0), "mask.h5 is not mask2d.npy"
        assert bool((m == m[:1]).all()), "mask is not constant along the readout axis"
        with h5py.File(g / "ksp.h5", "r") as f:
            u = f["ksp"][:]
        u = (u["real"] + 1j * u["imag"]).astype(np.complex64)
        assert u.shape == k.shape == mk.shape, (u.shape, k.shape, mk.shape)
        on, off = float(np.abs(k[:, m] - u[:, m]).max()), float(np.abs(u[:, ~m]).max())
        assert on == 0.0 and off == 0.0, f"{case} {scan}: sampled points differ by {on}, unsampled max {off}"
        with h5py.File(g / "csm.h5", "r") as f:
            c = f["csm"][:]
        c = (c["real"] + 1j * c["imag"]).astype(np.complex64)
        dc = float(np.abs(c - np.load(w / "csm.npy").transpose(0, 1, 3, 2)).max())
        assert dc == 0.0, f"{case} {scan}: csm.h5 differs from csm.npy by {dc}"
        dst = DATA / case / f"{scan}_kspace.h5"
        if dst.exists():
            with h5py.File(dst, "r") as f:
                assert np.array_equal(f["kspace"][:], k), f"{dst} exists with different content"
            state = "verified"
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(f".tmp{os.getpid()}")
            with h5py.File(tmp, "w") as f:
                f.create_dataset("kspace", data=k)
            os.replace(tmp, dst)
            state = "written"
        log(f"  {case} {scan}: {k.shape} {k.dtype}, {int(m[0].sum())} of {m[0].size} phase-encode points "
            f"({m[0].size / m[0].sum():.2f}x); sampled points identical to gs_{scan}/ksp.h5, coil maps identical; "
            f"{dst.name} {state}, sha256 {sha(dst)[:16]}")


def row_cmd(row, gpu):
    c4, kind = row.split(":")
    case = f"UCSF-PDGM-{c4}"
    argv = recorded(kind)
    if args.smoke:
        argv[argv.index("--iters") + 1] = "30"
        argv[argv.index("--warmup") + 1] = "10"
    exp = f"pdgm_{c4}_{kind}"
    return exp, case, kind, [sys.executable, "-u", "arc/cycle.py", "--exp", exp, "--gpu", gpu, *argv,
                             "--base_cfg", str(case_cfgs(case)[kind])]


def export(exp, case, kind):
    """hard-DC complex volumes of a finished row -> root/recon/<case>/ ; magnitude correlation with the truth"""
    import numpy as np
    z = np.load(RES / f"{exp}_volumes.npz")
    if kind == "full":
        items = [("gs_joint_v2", "pre", z["recT1_complex"]), ("gs_joint_v2", "post", z["recFL_complex"])]
    else:
        scan = kind.split("_")[1]
        assert str(z["contrast_name"]) == scan, (str(z["contrast_name"]), scan)
        items = [("gs_single_v2", scan, z["rec_complex"])]
    g = np.load(T / "sim" / case / "gt.npz")
    d = root / "recon" / case
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for arm, scan, v in items:
        p = d / f"{arm}_{scan}_complex.npy"
        assert not p.exists(), f"refusing to overwrite {p}"
        np.save(p, v.astype(np.complex64))
        t = np.abs(g[scan])
        a = np.abs(v).transpose(0, 2, 1)
        assert a.shape == t.shape, (a.shape, t.shape)
        s = t > 0
        out[f"corr_{scan}"] = float(np.corrcoef(a[s], t[s])[0, 1])
        out[f"sha_{scan}"] = sha(p)
    return out


def table():
    lines = ["| case | row | pre head PSNR | post head PSNR | Gaussians | GB |", "|---|---|---|---|---|---|"]
    for row in ALL_ROWS:
        c4, kind = row.split(":")
        p = RES / f"pdgm_{c4}_{kind}_score.json"
        if not p.exists():
            lines.append(f"| {c4} | {kind} | (not finished) | | | |")
            continue
        s = json.load(open(p))
        a = f"{s['plain']['head_psnr']:.3f}"
        pre, post = (a, f"{s['contrast']['head_psnr']:.3f}") if kind == "full" else ((a, "") if kind == "single_pre" else ("", a))
        lines.append(f"| {c4} | {kind} | {pre} | {post} | {s['npts'] / 1e6:.1f}M | {s['vram_gb']:.1f} |")
    lines.append("\n(head PSNR as printed by the trainer: hard-DC image against the ZERO-FILLED image, because the k-space file "
                 "is already undersampled; it is not a reconstruction score, only a record that the run finished)")
    log("\n".join(lines))
    return "\n".join(lines)


def check(rows):
    """validity of the exported volumes (README round 2, rule 6), no reconstruction score: magnitude correlation
    with the truth in the layout the scorers use (transpose (0, 2, 1)), and the same after a flip along each axis.
    The unflipped volume must correlate best, and (full runs only) at >= 0.9."""
    import numpy as np
    res, bad = [], []
    for row in rows:
        c4, kind = row.split(":")
        case = f"UCSF-PDGM-{c4}"
        g = np.load(T / "sim" / case / "gt.npz")
        items = [("gs_joint_v2", s) for s in ("pre", "post")] if kind == "full" else [("gs_single_v2", kind.split("_")[1])]
        for arm, scan in items:
            p = root / "recon" / case / f"{arm}_{scan}_complex.npy"
            if not p.exists():
                log(f"  {c4} {arm} {scan}: (not finished)")
                continue
            v = np.load(p)
            t = np.abs(g[scan])
            a = np.abs(v).transpose(0, 2, 1)
            assert a.shape == t.shape, (a.shape, t.shape)
            s = t > 0
            c = lambda x: float(np.corrcoef(x[s], t[s])[0, 1])
            c0, fl = c(a), [c(np.flip(a, ax)) for ax in range(3)]
            ok = bool(np.isfinite(v).all()) and c0 > max(fl) and (args.smoke or c0 >= 0.9)
            res.append(dict(case=c4, arm=arm, scan=scan, corr=c0, corr_flip=fl, ok=ok, sha256=sha(p)))
            if not ok:
                bad.append(f"{c4} {arm} {scan}")
            log(f"  {c4} {arm} {scan}: corr {c0:.4f}; flipped along axis 0/1/2: {fl[0]:.4f} / {fl[1]:.4f} / {fl[2]:.4f}"
                f"  {'ok' if ok else 'NOT OK'}")
    return res, bad


art = Path(os.environ.get("MCGS_ARTIFACT_DIR", root / "artifacts"))
art.mkdir(parents=True, exist_ok=True)

if args.prep:
    for kind in KINDS:
        log(f"recorded {REC_RUN[kind]}: {' '.join(recorded(kind))}")
    for case in CASES:
        prep(case)
        for kind, p in case_cfgs(case).items():
            log(f"  config {p.name} sha256 {sha(p)[:16]}")
            shutil.copy2(p, art / p.name)
    log("PREP OK")
    sys.exit(0)

if args.check:
    res, bad = check(args.rows)
    (art / f"check{'_smoke' if args.smoke else ''}.json").write_text(json.dumps(res, indent=2))
    log(f"CHECK {'OK' if res and not bad else 'FAILED'}: {len(res)} volumes, not ok: {bad or 'none'}")
    sys.exit(1 if bad or not res else 0)

if args.table:
    (art / "table.md").write_text(table() + "\n")
    sys.exit(0)

if args.dry:
    for row in args.rows:
        exp, case, kind, cmd = row_cmd(row, "DRY")
        taken = (root / "claims" / exp).exists() or (RES / f"{exp}.log").exists()
        log(f"DRY {row} -> {exp}{' (TAKEN)' if taken else ''}\n{' '.join(cmd)}")
    sys.exit(0)

vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
assert vis.isdigit(), f"needs exactly one GPU from gpu.py --gpu, got CUDA_VISIBLE_DEVICES={vis!r}"
for case in CASES:
    for scan in ("pre", "post"):
        assert (DATA / case / f"{scan}_kspace.h5").exists(), "run --prep first"
n = ensure_trainer()
(root / "claims").mkdir(exist_ok=True)
log(f"root {root}; trainer copy verified ({n} tracked files, source {SRC_HEAD[:7]}); physical GPU {vis}; rows {args.rows}")
record = dict(root=str(root), source=str(SRC), source_head=SRC_HEAD, gpu=vis, smoke=args.smoke, runs=[])
failed = []
for row in args.rows:
    exp, case, kind, cmd = row_cmd(row, vis)
    try:
        (root / "claims" / exp).mkdir()
    except FileExistsError:
        log(f"-- {exp}: already claimed, skipped")
        continue
    outs = [RES / f"{exp}.log", RES / f"{exp}_score.json", RES / exp, RES / f"{exp}_volumes.npz"]
    assert not any(p.exists() for p in outs), f"refusing to overwrite outputs of {exp}"
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH="", CUDA_DEVICE_ORDER="PCI_BUS_ID")
    log(f"\n===== {exp}\n{' '.join(cmd)}")
    with open(outs[0], "w") as lf:
        rc = subprocess.run(cmd, cwd=TR, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    run = dict(row=row, exp=exp, cmd=cmd, rc=rc)
    if rc == 0 and outs[1].exists() and outs[3].exists():
        s = json.load(open(outs[1]))
        s.pop("elapsed_s", None)                                   # no server-measured duration leaves the server
        run.update(npts=s["npts"], vram_gb=s["vram_gb"], plain={k: s["plain"][k] for k in KEYS},
                   contrast=s["contrast"] and {k: s["contrast"][k] for k in KEYS}, **export(exp, case, kind))
        (art / outs[1].name).write_text(json.dumps(s, indent=2))
        c = f" / {s['contrast']['head_psnr']:.3f}" if s["contrast"] else ""
        corr = ", ".join(f"{k} {v:.4f}" for k, v in run.items() if k.startswith("corr_"))
        log(f"===== {exp} done: trainer head PSNR {s['plain']['head_psnr']:.3f}{c}, N={s['npts']}, "
            f"{s['vram_gb']:.1f} GB; magnitude correlation with the truth: {corr}")
    else:
        failed.append(exp)
        tail = re.sub(r"elapsed_s=\S+", "elapsed_s=<removed>", "".join(open(outs[0]).read().splitlines(True)[-25:]))
        log(f"===== {exp} FAILED rc={rc}; log tail:\n{tail}")
    record["runs"].append(run)
    (art / f"record_gpu{vis}{'_smoke' if args.smoke else ''}.json").write_text(json.dumps(record, indent=2))
log("\n")
table()
log(f"DONE; failed rows: {failed or 'none'}")
sys.exit(1 if failed else 0)
