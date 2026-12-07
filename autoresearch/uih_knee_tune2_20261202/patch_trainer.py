#!/usr/bin/env python3
"""patch_trainer.py -- (CPU) build the patched trainer copy `trainer_k2t1` for part 2 of knee tuning loop 2.

User, 2026-12-04: "First do 1, then do 2." Part 2 = look for a mechanism that lifts T1 (the frozen check left T1 level
with GS-single on the held-out subjects), e.g. T2-guided directional TV on T1; the trainer has no such term, so the
code has to change.

The verified trainer copy <OUT>/trainer (= source worktree mcgs_sg2x2_wt at 54f8a2a, checked file by file by
run_knee.py) is NOT touched. This script copies the source worktree (same HEAD and clean-tree checks as run_knee.py)
to <OUT>/trainer_k2t1 and <OUT>/smoke/trainer_k2t1, changes ONE file, paired_gs/trainers/joint_trainer.py, by exact
text replacement (each anchor must occur exactly once), compiles it, and writes PATCHED.json (base commit, sha256 of
the changed file) that run_knee.py --trainer_dir trainer_k2t1 checks before every run. The diff goes to the artifact
dir. Nothing existing is overwritten.

Three terms, all off by default, so that a run that sets none of the new keys runs the original code path:
  loss.lambda_dtv_rev (+ dtv_rev_eta_scale, dtv_rev_w_floor)  contrast-guided directional TV on PLAIN: the mirror of
      the existing R_dtv (the contrast render, detached, is the guide; the plain magnitude is regularised). Joint-only.
  loss.lambda_geo_plain / loss.lambda_geo_contrast  per-channel strength of R_geo (edge-preserving TV); both default
      to loss.lambda_geo. Per-contrast; used only at the value GS-single already has (T1 0.00875 = its best on S06).
  loss.geo_grad_scale_contrast  scale of the gradient that reaches the SHARED geometry (positions, scales, rotations)
      through the contrast render; 1 = as before, 0 = geometry driven by the plain channel alone. Joint-only.

  gpu.py run --cpu -- @python autoresearch/uih_knee_tune2_20261202/patch_trainer.py
"""
import difflib
import hashlib
import json
import os
import py_compile
import shutil
import subprocess
from pathlib import Path

SRC = Path("/data0/congcong/code/GS/mcgs_sg2x2_wt")
SRC_HEAD = "54f8a2a3bef402e785314b748f730a9623ca9d43"
CODE_DIRS = ("arc", "paired_gs", "diag_artefact")
OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_uih_knee_t1t2_20261125")
NAME = "trainer_k2t1"
FILE = "paired_gs/trainers/joint_trainer.py"
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))

PATCHES = [
    # 1. configuration of the three terms, right after the existing R_dtv keys
    ('''        dtv_w_floor = float(loss_cfg.get("dtv_w_floor", 0.1))
''',
     '''        dtv_w_floor = float(loss_cfg.get("dtv_w_floor", 0.1))
        # (k2t1, knee tuning loop 2, 2026-12-04) three T1-side terms, all off by default:
        #  R_dtv_rev: contrast-guided directional TV on PLAIN, the mirror of R_dtv (guide = contrast render, detached)
        #  lambda_geo_plain / lambda_geo_contrast: per-channel strength of R_geo (both default to lambda_geo)
        #  geo_grad_scale_contrast: scale of the gradient reaching the SHARED geometry through the contrast render
        lambda_dtv_rev = float(loss_cfg.get("lambda_dtv_rev", 0.0))
        dtv_rev_eta_scale = float(loss_cfg.get("dtv_rev_eta_scale", 1.0))
        dtv_rev_w_floor = float(loss_cfg.get("dtv_rev_w_floor", 0.1))
        geo_split = ("lambda_geo_plain" in loss_cfg) or ("lambda_geo_contrast" in loss_cfg)
        lambda_geo_p = float(loss_cfg.get("lambda_geo_plain", lambda_geo))
        lambda_geo_c = float(loss_cfg.get("lambda_geo_contrast", lambda_geo))
        self._geo_gscale_c = float(loss_cfg.get("geo_grad_scale_contrast", 1.0))
        if lambda_dtv_rev > 0 or geo_split or self._geo_gscale_c != 1.0:
            print(f"[k2t1] lambda_dtv_rev={lambda_dtv_rev} eta_scale={dtv_rev_eta_scale} w_floor={dtv_rev_w_floor} | "
                  f"lambda_geo plain={lambda_geo_p} contrast={lambda_geo_c} split={geo_split} | "
                  f"geo_grad_scale_contrast={self._geo_gscale_c}", flush=True)
'''),
    # 2. per-channel R_geo (only when lambda_geo_plain or lambda_geo_contrast is given; else the original branches)
    ('''            if lambda_geo > 0:
                if self._edge_tv and (gd_p[2] > 0 or gd_c[2] > 0):
''',
     '''            if geo_split:
                # (k2t1) per-channel strengths; the same TV form as below, a channel with weight 0 is not computed
                l_geo = torch.tensor(0.0, device=self.device)
                for _lam, _vol, _kap, _gd in ((lambda_geo_p, vol_p, self._edge_kappa_p, gd_p),
                                              (lambda_geo_c, vol_c, self._edge_kappa_c, gd_c)):
                    if _lam <= 0:
                        continue
                    if self._edge_tv and _gd[2] > 0:
                        _t = edge_preserving_tv(_vol, _kap, self._edge_tv_wfloor, self._tv_eps, self._tv_vector,
                                                guide=_gd[0], guide_kappa=_gd[1], guide_alpha=_gd[2])
                    elif self._edge_tv:
                        _t = edge_preserving_tv(_vol, _kap, self._edge_tv_wfloor, self._tv_eps, self._tv_vector)
                    else:
                        _t = self._tv_loss(_vol)
                    loss = loss + _lam * _t
                    l_geo = l_geo + _t
            elif lambda_geo > 0:
                if self._edge_tv and (gd_p[2] > 0 or gd_c[2] > 0):
'''),
    # 3. R_dtv_rev right after R_dtv
    ('''            else:
                l_dtv = torch.tensor(0.0, device=self.device)
''',
     '''            else:
                l_dtv = torch.tensor(0.0, device=self.device)

            # (k2t1) R_dtv_rev: contrast-guided directional TV on plain (first argument = regularised channel,
            # second = guide, detached inside _dtv_loss_directional)
            if lambda_dtv_rev > 0:
                loss = loss + lambda_dtv_rev * self._dtv_loss_directional(vol_p, vol_c, dtv_rev_eta_scale,
                                                                          dtv_rev_w_floor)
'''),
    # 4. gradient scale of the shared geometry in the contrast render (forward value unchanged)
    ('''        density = self.model.get_density(channel)
        scales = self.model.get_scale_values()
        vol = self.voxelizer(
            positions=self.model.positions,
            scales=scales,
            rotations=self.model.rotations,
            density=density,
        )
''',
     '''        density = self.model.get_density(channel)
        scales = self.model.get_scale_values()
        positions, rotations = self.model.positions, self.model.rotations
        _gs = getattr(self, "_geo_gscale_c", 1.0)
        if channel == "contrast" and _gs != 1.0 and torch.is_grad_enabled():
            # (k2t1) same forward value, gradient into the shared geometry multiplied by _gs
            positions, scales, rotations = (t.detach() + _gs * (t - t.detach()) for t in (positions, scales, rotations))
        vol = self.voxelizer(
            positions=positions,
            scales=scales,
            rotations=rotations,
            density=density,
        )
'''),
]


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
        bad = [f for f in tracked if f != FILE and sha(tmp / f) != sha(SRC / f)]
        assert not bad, f"copy differs from the source outside {FILE}: {bad[:5]}"
        info = {"base_commit": SRC_HEAD, "source": str(SRC), "files": {FILE: sha(tmp / FILE)},
                "original_sha256": {FILE: sha(SRC / FILE)}, "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
                "keys": ["loss.lambda_dtv_rev", "loss.dtv_rev_eta_scale", "loss.dtv_rev_w_floor", "loss.lambda_geo_plain",
                         "loss.lambda_geo_contrast", "loss.geo_grad_scale_contrast"],
                "note": "all new keys off by default; made by autoresearch/uih_knee_tune2_20261202/patch_trainer.py"}
        (tmp / "PATCHED.json").write_text(json.dumps(info, indent=1) + "\n")
        tmp.rename(dst)
        print(f"made {dst}: {len(tracked)} tracked files, 1 changed ({FILE} sha256 {info['files'][FILE][:16]})")
    (ART / "PATCHED.json").write_text(json.dumps(info, indent=1) + "\n")
    print(diff)
    print("PATCH_DONE")


if __name__ == "__main__":
    main()
