#!/usr/bin/env python3
"""patch_trainer_s5.py -- (CPU) build the patched trainer copy `trainer_s5rev` for stage five, part B (program.md 13).

Part B tries the mirrored directional TV: the second contrast (FLAIR) guides a directional TV on the first (T1). The
verified trainer copy <OUT>/trainer (source worktree mcgs_sg2x2_wt at 54f8a2a) has only the one-way term (first
contrast guides the second, --lambda_dtv), so the code has to change.

No new patch is written here. The patch is the one the knee study made and smoke-tested on the same source commit
(autoresearch/uih_knee_tune2_20261202/patch_trainer.py, copy trainer_k2t1): this script reads that script's PATCHES
with ast (no second copy of the text), applies them to the same file, and requires the result to be byte-identical
to the knee study's patched file (KNEE_SHA256 below, from its PATCHED.json). All new keys are off by default, so a
run that sets none of them runs the original code path (knee smoke: keys off = original, to 1e-6 dB).

The verified copy <OUT>/trainer is not touched; nothing existing is overwritten. tune.py --trainer_dir trainer_s5rev
checks PATCHED.json and every other file against the source before each run, and of the new keys admits only the
joint-only ones (loss.lambda_dtv_rev, loss.dtv_rev_eta_scale, loss.dtv_rev_w_floor).

  gpu.py run --cpu -- @python autoresearch/ablation_coupling_tune_20261111/patch_trainer_s5.py
"""
import ast
import difflib
import hashlib
import json
import os
import py_compile
import shutil
import subprocess
from pathlib import Path

KNEE = Path(__file__).resolve().parent.parent / "uih_knee_tune2_20261202" / "patch_trainer.py"
KNEE_SHA256 = "89b602a52638ec3956609808fe7267638283a635731e7901f65428cfcb370832"
OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_framework_ablation_20261110")
NAME = "trainer_s5rev"
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))


def knee_constants():
    want = {"SRC", "SRC_HEAD", "CODE_DIRS", "FILE", "PATCHES"}
    out = {}
    for node in ast.parse(KNEE.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", None) in want:
            v = node.value
            if isinstance(v, ast.Call) and getattr(v.func, "id", None) == "Path":      # SRC = Path("...")
                v = v.args[0]
            out[node.targets[0].id] = ast.literal_eval(v)
    assert set(out) == want, f"{KNEE} no longer defines {want - set(out)}"
    return out


K = knee_constants()
SRC, SRC_HEAD, CODE_DIRS, FILE, PATCHES = Path(K["SRC"]), K["SRC_HEAD"], tuple(K["CODE_DIRS"]), K["FILE"], K["PATCHES"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    return subprocess.run(["git", "-C", str(SRC), *a], check=True, capture_output=True, text=True).stdout


def main():
    assert git("rev-parse", "HEAD").strip() == SRC_HEAD, "source worktree moved"
    assert git("status", "--porcelain", "--", *CODE_DIRS).strip() == "", "source worktree has local changes"
    text0 = (SRC / FILE).read_text()
    text = text0
    for old, new in PATCHES:
        assert text.count(old) == 1, f"anchor found {text.count(old)} times: {old[:70]!r}"
        text = text.replace(old, new)
    got = hashlib.sha256(text.encode()).hexdigest()
    assert got == KNEE_SHA256, f"patched file {got} is not the knee study's verified patched file {KNEE_SHA256}"
    ART.mkdir(parents=True, exist_ok=True)
    diff = "".join(difflib.unified_diff(text0.splitlines(True), text.splitlines(True), f"a/{FILE}", f"b/{FILE}"))
    (ART / f"{NAME}.diff").write_text(diff)
    tracked = [f for f in git("ls-files", "--", *CODE_DIRS).splitlines() if f]
    info = None
    for root in (OUT, OUT / "smoke"):
        dst = root / NAME
        assert not dst.exists(), f"{dst} exists; nothing is overwritten"
        tmp = root / f"{NAME}.tmp{os.getpid()}"
        for d in CODE_DIRS:
            shutil.copytree(SRC / d, tmp / d, ignore=shutil.ignore_patterns("__pycache__", "results_arc"))
        (tmp / FILE).write_text(text)
        py_compile.compile(str(tmp / FILE), doraise=True)
        assert sha(tmp / FILE) == KNEE_SHA256
        bad = [f for f in tracked if f != FILE and sha(tmp / f) != sha(SRC / f)]
        assert not bad, f"copy differs from the source outside {FILE}: {bad[:5]}"
        info = {"base_commit": SRC_HEAD, "source": str(SRC), "files": {FILE: sha(tmp / FILE)},
                "original_sha256": {FILE: sha(SRC / FILE)}, "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
                "keys_admitted_by_tune_py": ["loss.lambda_dtv_rev", "loss.dtv_rev_eta_scale", "loss.dtv_rev_w_floor"],
                "note": "same patched file as the knee study's trainer_k2t1 (autoresearch/uih_knee_tune2_20261202/"
                        "patch_trainer.py); all new keys off by default; made by "
                        "autoresearch/ablation_coupling_tune_20261111/patch_trainer_s5.py"}
        (tmp / "PATCHED.json").write_text(json.dumps(info, indent=1) + "\n")
        tmp.rename(dst)
        print(f"made {dst}: {len(tracked)} tracked files, 1 changed ({FILE} sha256 {info['files'][FILE][:16]})")
    (ART / "PATCHED.json").write_text(json.dumps(info, indent=1) + "\n")
    print("PATCH_DONE")


if __name__ == "__main__":
    main()
