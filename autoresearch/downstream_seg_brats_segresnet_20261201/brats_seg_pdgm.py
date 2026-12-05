#!/usr/bin/env python3
"""brats_seg_pdgm.py -- automatic brain-tumour segmentation (MONAI BraTS SegResNet) on the PDGM AF16 line.

WHY. Two prompted general models failed as a measure on this line: MedSAM (Sept 2026, ../../ce_retro_pdgm_af16 on
branch ce-lesion-seg-figure) and SAM-Med3D-turbo (2026-11-30, ../downstream_seg_sammed3d_20261130/README.md). Neither
segments even the truth well (best mean tumour-core Dice 0.69), and degraded truth scores as high as the truth.
Direction 1 of that README is a fully automatic tumour model trained on BraTS, which needs no prompt. This script uses
MONAI's bundle brats_mri_segmentation (SegResNet, Myronenko 2018 recipe, trained on BraTS 2018), fetched by
setup_bundle.sh.

INPUT = the bundle's own inference (configs/inference.json): 4 channels T1c, T1, T2, FLAIR at 1 mm,
NormalizeIntensity(nonzero, channel_wise), SlidingWindowInferer(240x240x160, overlap 0.5), sigmoid > 0.5, output
channels TC / WT / ET. UCSF-PDGM is already in the BraTS layout (240x240x155, 1 mm, skull-stripped, affine
diag(-1,-1,1)), so nothing is resampled or reoriented.
  * T1 and T1c = the magnitude of the image under test (truth, degraded truth, or an arm's pre / post recon);
  * T2 and FLAIR = the original UCSF-PDGM volumes, identical for every image (they are not simulated);
  * every arm is multiplied by the truth's non-zero support (as in the SAM-Med3D pass), so the non-zero
    normalisation sees the same region; the truth itself is unchanged by this.
No label, crop or click: the expert label never reaches the model, it is used only to score.

MODES
  gate   TRUTH ONLY, no arm is read. Dice vs the expert label for tc / wt / et on the truth and on three degraded
         copies (Gaussian blur sigma 1 and 2 voxels, complex noise sigma 0.1 white-matter units), the degradation
         applied to T1 and T1c only. Evaluates the pre-registered criteria 1 and 2 (README.md) and picks the target.
  score  every arm, only after the gate passed, with --target frozen from the gate. Also checks criterion 3
         (truth above zero-filling in every case).

  $PY -s brats_seg_pdgm.py gate
  $PY -s brats_seg_pdgm.py score --target tc
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

T = Path(os.environ.get("PDGM_TOPIC", "/data0/congcong/code/GS/Results_20260908/CE_retro_af16"))
PDGM = Path("/data2/congcong/data/FM_data/UCSF-PDGM_lh/PKG - UCSF-PDGM Version 5/UCSF-PDGM-v5")
W = Path(os.environ.get("BRATS_BUNDLE", "/home/congcongliu/models/monai-brats-segresnet"))
CKPT = W / "models" / "model.pt"
SEG_DIR = T / "seg_brats_segresnet"
# round 2 (README): the two GS arms re-run with the paper's current method by pdgm_gs_rerun.py
GS2 = Path(os.environ.get("PDGM_GS2", "/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/"
                                      "mcgs_downstream_pdgm_gsrerun_20261205"))
ROUND2 = ["gs_single_v2", "gs_joint_v2"]

ORDER = ["zf", "cgsense", "cssense", "jsense", "spirit", "zsssdu", "dip", "inr", "mcinr", "gs_single", "gs_joint"]
LABEL = {"zf": "ZF", "cgsense": "CG-SENSE", "cssense": "CS-SENSE", "jsense": "Joint SENSE", "spirit": "L1-SPIRiT",
         "zsssdu": "ZS-SSDU", "dip": "3D-DIP", "inr": "3D-INR", "mcinr": "MC-INR", "gs_single": "GS-single",
         "gs_joint": "MC-GS", "gs_single_v2": "GS-single v2", "gs_joint_v2": "MC-GS v2"}
REAL_CASES = ["UCSF-PDGM-0004", "UCSF-PDGM-0023", "UCSF-PDGM-0031", "UCSF-PDGM-0053"]
TARGETS = {"tc": (0, (1, 4)), "wt": (1, (1, 2, 4)), "et": (2, (4,))}     # output channel, expert labels
PRIORITY = ["tc", "wt", "et"]
DEGRADE = [("blur1", "blur", 1.0), ("blur2", "blur", 2.0), ("noise0.1", "noise", 0.1)]
ROI = (240, 240, 160)
OVERLAP = 0.5
GATE_MEAN, GATE_MIN = 0.85, 0.75


# ---- metrics (same definitions as sammed3d_seg_pdgm.py / medsam_seg_pdgm.py) --------------------------------------

def dice(a, b):
    s = int(a.sum()) + int(b.sum())
    return float(2 * int((a & b).sum()) / s) if s else float("nan")


def hd95(a, b):
    if not a.any() or not b.any():
        return float("nan")

    def surface(m):
        return m & ~ndi.binary_erosion(m, structure=np.ones((3,) * m.ndim, bool))

    sa, sb = surface(a), surface(b)
    da = ndi.distance_transform_edt(~sb)[sa]
    db = ndi.distance_transform_edt(~sa)[sb]
    return float(max(np.percentile(da, 95), np.percentile(db, 95)))


# ---- arm paths (transcribed unchanged from sammed3d_seg_pdgm.py) ---------------------------------------------------

def more_sel(case):
    f = T / "recon" / case / "more_arms_selection.json"
    return json.load(open(f)) if f.exists() else {}


def cs_lambda(case, scan, default=2e-3):
    f = T / "recon" / case / "cs_lambda.json"
    return json.load(open(f))[scan]["lam"] if f.exists() else default


def paths(arm, case, scan):
    R = T / "recon" / case
    sel = more_sel(case)
    if arm == "jsense":
        lam = sel.get("jsense", {}).get("lam")
        return (R / "tv" / f"jsense_o200_lam{lam:g}_full_{scan}_complex.npy") if lam else Path("/nonexistent"), False
    if arm == "spirit":
        q = sel.get(f"spirit_{scan}")
        return ((R / "spirit" / f"spirit_ks{q['ksize']}_i150_lam{q['lam']:g}_full_{scan}_complex.npy")
                if q else Path("/nonexistent")), False
    if arm == "zsssdu":
        return R / f"zsssdu_{scan}_complex.npy", False
    if arm == "mcinr":
        return R / "mcinr" / f"mcinr_full_{scan}_complex.npy", False
    if arm == "cssense":
        return R / "tv" / f"cssense_o200_lam{cs_lambda(case, scan):g}_full_{scan}_complex.npy", False
    if arm == "gs_single":
        return R / f"gs_single_{scan}" / f"gs_single_{scan}_raw_complex.npy", True
    if arm in ROUND2:                               # hard-DC export, same (x, z, y) layout as the September GS arms
        return GS2 / "recon" / case / f"{arm}_{scan}_complex.npy", True
    if arm == "gs_joint":
        return R / "gs_joint" / f"gs_joint_{scan}_raw_complex.npy", True
    return R / f"{arm}_{scan}_complex.npy", False


def load_arm(arm, case, scan):
    p, gs = paths(arm, case, scan)
    if not p.exists():
        return None, p
    v = np.load(p)
    if gs:
        v = np.transpose(v, (0, 2, 1))
    return np.abs(v).astype(np.float32), p


# ---- model --------------------------------------------------------------------------------------------------------

class BratsNet:
    def __init__(self, threads=16):
        import torch
        from monai.inferers import SlidingWindowInferer
        from monai.networks.nets import SegResNet
        from monai.transforms import NormalizeIntensity
        torch.set_num_threads(threads)
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = SegResNet(blocks_down=[1, 2, 2, 4], blocks_up=[1, 1, 1], init_filters=16, in_channels=4,
                        out_channels=3, dropout_prob=0.2)                 # = network_def of the bundle
        sd = torch.load(CKPT, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and isinstance(sd.get("model"), dict):
            sd = sd["model"]
        net.load_state_dict(sd, strict=True)
        self.n_tensors = len(sd)
        print(f"weights loaded strictly: {self.n_tensors} tensors", flush=True)
        self.net = net.to(self.device).eval()
        self.inferer = SlidingWindowInferer(roi_size=ROI, sw_batch_size=1, overlap=OVERLAP)
        self.norm = NormalizeIntensity(nonzero=True, channel_wise=True)

    def segment(self, t1c, t1, t2, flair):
        """bool (3, X, Y, Z): channels TC, WT, ET of the bundle"""
        torch = self.torch
        x = self.norm(torch.from_numpy(np.stack([t1c, t1, t2, flair]).astype(np.float32)))
        x = x.as_tensor() if hasattr(x, "as_tensor") else x
        with torch.no_grad():
            p = torch.sigmoid(self.inferer(x[None].to(self.device), self.net))
        p = p.as_tensor() if hasattr(p, "as_tensor") else p
        return (p[0] > 0.5).cpu().numpy()


# ---- case data ------------------------------------------------------------------------------------------------------

def case_data(case):
    import nibabel as nib
    g = np.load(T / "sim" / case / "gt.npz")
    d = PDGM / f"{case}_nifti"
    t2 = np.asarray(nib.load(d / f"{case}_T2.nii.gz").dataobj, dtype=np.float32)
    fl = np.asarray(nib.load(d / f"{case}_FLAIR.nii.gz").dataobj, dtype=np.float32)
    assert t2.shape == fl.shape == g["tumor"].shape, (t2.shape, fl.shape, g["tumor"].shape)
    support = (np.abs(g["pre"]) > 0) | (np.abs(g["post"]) > 0)
    return g, t2, fl, support


def degrade(mag, cpx, kind, val, rng):
    if kind == "blur":
        return ndi.gaussian_filter(mag, val).astype(np.float32)
    n = rng.normal(scale=val, size=cpx.shape) + 1j * rng.normal(scale=val, size=cpx.shape)
    return np.abs(cpx + n).astype(np.float32)


def corr(a, b, m):
    return float(np.corrcoef(a[m].astype(np.float64), b[m].astype(np.float64))[0, 1])


def provenance(net):
    import monai
    import torch
    h = hashlib.sha256()
    with open(CKPT, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    rev = (W / "REVISION").read_text().strip() if (W / "REVISION").exists() else ""
    meta = json.load(open(W / "configs" / "metadata.json")) if (W / "configs" / "metadata.json").exists() else {}
    return dict(bundle="MONAI/brats_mri_segmentation", bundle_version=meta.get("version", ""), hf_revision=rev,
                ckpt=str(CKPT), ckpt_sha256=h.hexdigest(), ckpt_tensors=net.n_tensors, monai=monai.__version__,
                torch=torch.__version__, device=str(net.device), roi=list(ROI), overlap=OVERLAP,
                channels="T1c, T1 = image under test (magnitude); T2, FLAIR = original UCSF-PDGM",
                normalisation="NormalizeIntensity(nonzero=True, channel_wise=True)", threshold=0.5,
                support="truth non-zero support applied to every arm and degraded copy", postprocess="none")


def write_json(obj, name):
    out = T / "logs" / name
    json.dump(obj, open(out, "w"), indent=1)
    art = os.environ.get("MCGS_ARTIFACT_DIR")
    if art:
        shutil.copy(out, Path(art) / name)
    print(f"\nwrote {out}", flush=True)


# ---- modes ----------------------------------------------------------------------------------------------------------

def mean_by(rows, target, image):
    return [r["dice_expert"] for r in rows if r["target"] == target and r["image"] == image]


def run_gate(a, net):
    rows, checks = [], []
    rng = np.random.default_rng(0)
    for case in a.cases.split(","):
        g, t2, fl, support = case_data(case)
        cpre, cpost = g["pre"], g["post"]
        mpre, mpost = np.abs(cpre).astype(np.float32), np.abs(cpost).astype(np.float32)
        checks.append(dict(case=case, support_vox=int(support.sum()),
                           t2_nonzero_in_support=float((t2[support] > 0).mean()),
                           flair_nonzero_in_support=float((fl[support] > 0).mean())))
        images = [("truth", mpre, mpost)]
        for dname, kind, val in DEGRADE:
            images.append((dname, degrade(mpre, cpre, kind, val, rng) * support,
                           degrade(mpost, cpost, kind, val, rng) * support))
        line = []
        for name, t1, t1c in images:
            pred = net.segment(t1c, t1, t2, fl)
            if name == "truth":
                (SEG_DIR / case).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(SEG_DIR / case / "truth_pred.npz", tc=pred[0], wt=pred[1], et=pred[2])
            for tname, (ch, labs) in TARGETS.items():
                ref = np.isin(g["tumor"], labs)
                m = pred[ch]
                rows.append(dict(case=case, image=name, target=tname, vox=int(m.sum()), expert_vox=int(ref.sum()),
                                 dice_expert=dice(m, ref), hd95_expert=hd95(m, ref)))
            line.append(f"{name} " + " ".join(f"{r['target']} {r['dice_expert']:.3f}" for r in rows[-3:]))
        print(f"{case}: " + " | ".join(line), flush=True)

    # pre-registered criteria 1 and 2 (README.md), evaluated per target
    verdict = {}
    for tname in PRIORITY:
        tr = mean_by(rows, tname, "truth")
        means = {img: float(np.mean(mean_by(rows, tname, img))) for img in ["truth"] + [d[0] for d in DEGRADE]}
        c1 = bool(means["truth"] >= GATE_MEAN and min(tr) >= GATE_MIN)
        c2 = bool(means["truth"] > means["blur1"] > means["blur2"] and means["truth"] > means["noise0.1"])
        verdict[tname] = dict(means=means, truth_min=float(min(tr)), criterion1=c1, criterion2=c2, passed=c1 and c2)
    chosen = next((t for t in PRIORITY if verdict[t]["passed"]), None)

    print("\nmean Dice vs expert over cases (min over cases in brackets)")
    for tname in PRIORITY:
        vals = []
        for img in ["truth"] + [d[0] for d in DEGRADE]:
            rs = mean_by(rows, tname, img)
            vals.append(f"{img} {np.mean(rs):.3f}({np.min(rs):.3f})")
        v = verdict[tname]
        print(f"  {tname}: " + "  ".join(vals) + f"   criterion1 {'PASS' if v['criterion1'] else 'FAIL'}"
              f"  criterion2 {'PASS' if v['criterion2'] else 'FAIL'}")
    print(f"\nGATE {'PASSED, target = ' + chosen if chosen else 'FAILED: no target meets criteria 1 and 2'}",
          flush=True)
    write_json(dict(mode="gate", degrade=DEGRADE, cases=a.cases.split(","), **provenance(net), checks=checks,
                    verdict=verdict, chosen_target=chosen, rows=rows), "brats_segresnet_gate.json")


def run_score(a, net):
    gate = json.load(open(T / "logs" / "brats_segresnet_gate.json"))
    if gate.get("chosen_target") != a.target:
        if not a.deviation:
            sys.exit(f"score refused: the gate chose {gate.get('chosen_target')!r}, not {a.target!r} "
                     "(a user-approved deviation must be stated with --deviation)")
        print(f"DEVIATION from the pre-registered gate (gate chose {gate.get('chosen_target')!r}): {a.deviation}",
              flush=True)
    rows = []
    seg_dir = SEG_DIR.with_name(f"{SEG_DIR.name}_{a.tag}") if a.tag else SEG_DIR
    for case in a.cases.split(","):
        g, t2, fl, support = case_data(case)
        mpre, mpost = np.abs(g["pre"]).astype(np.float32), np.abs(g["post"]).astype(np.float32)
        refs = {t: np.isin(g["tumor"], labs) for t, (_, labs) in TARGETS.items()}
        tpred = net.segment(mpost, mpre, t2, fl)
        (seg_dir / case).mkdir(parents=True, exist_ok=True)
        for t, (ch, _) in TARGETS.items():
            rows.append(dict(case=case, arm="truth", label="truth", target=t, primary=t == a.target,
                             vox=int(tpred[ch].sum()), expert_vox=int(refs[t].sum()),
                             dice_expert=dice(tpred[ch], refs[t]), hd95_expert=hd95(tpred[ch], refs[t]),
                             dice_truthmask=1.0, hd95_truthmask=0.0))
        print(f"\n{case}: truth {a.target} Dice {dice(tpred[TARGETS[a.target][0]], refs[a.target]):.3f}", flush=True)
        for arm in a.arms.split(","):
            vpre, ppre = load_arm(arm, case, "pre")
            vpost, ppost = load_arm(arm, case, "post")
            if vpre is None or vpost is None:
                print(f"  {LABEL.get(arm, arm):>12}  missing: {ppre if vpre is None else ppost}")
                continue
            cp, cq = corr(vpre, mpre, support), corr(vpost, mpost, support)
            pred = net.segment(vpost * support, vpre * support, t2, fl)
            np.savez_compressed(seg_dir / case / f"{arm}_pred.npz", tc=pred[0], wt=pred[1], et=pred[2])
            for t, (ch, _) in TARGETS.items():
                tv = int(tpred[ch].sum())
                rows.append(dict(case=case, arm=arm, label=LABEL.get(arm, arm), target=t, primary=t == a.target,
                                 vox=int(pred[ch].sum()), expert_vox=int(refs[t].sum()), truth_vox=tv,
                                 vol_err_vs_truth_pct=100.0 * (int(pred[ch].sum()) - tv) / tv if tv else float("nan"),
                                 dice_expert=dice(pred[ch], refs[t]), hd95_expert=hd95(pred[ch], refs[t]),
                                 dice_truthmask=dice(pred[ch], tpred[ch]), hd95_truthmask=hd95(pred[ch], tpred[ch]),
                                 corr_pre=cp, corr_post=cq))
            r = [x for x in rows[-3:] if x["primary"]][0]
            print(f"  {r['label']:>12}  corr pre/post {cp:.3f}/{cq:.3f}  {a.target} vs expert Dice "
                  f"{r['dice_expert']:.3f} HD95 {r['hd95_expert']:5.2f}  vs truth-mask {r['dice_truthmask']:.3f}",
                  flush=True)

    # criterion 3: truth above ZF in every case, on the primary target
    c3 = []
    for case in a.cases.split(","):
        tr = [r["dice_expert"] for r in rows if r["case"] == case and r["arm"] == "truth" and r["primary"]]
        zf = [r["dice_expert"] for r in rows if r["case"] == case and r["arm"] == "zf" and r["primary"]]
        c3.append(dict(case=case, truth=tr[0] if tr else None, zf=zf[0] if zf else None,
                       ok=bool(tr and zf and tr[0] > zf[0])))
    c3_ok = all(x["ok"] for x in c3)

    print(f"\nmean over cases, primary target {a.target}:  Dice vs expert | Dice vs truth-mask")
    agg = []
    for arm in ["truth"] + a.arms.split(","):
        rs = [r for r in rows if r["arm"] == arm and r["primary"]]
        if rs:
            agg.append((arm, float(np.mean([r["dice_expert"] for r in rs])),
                        float(np.mean([r["dice_truthmask"] for r in rs])), len(rs)))
    for arm, de, dt, n in sorted(agg, key=lambda t: -t[1]):
        print(f"{LABEL.get(arm, arm):>12} {de:.3f} | {dt:.3f}  (n={n})")
    print(f"\ncriterion 3 (truth > ZF in every case): {'PASS' if c3_ok else 'FAIL'}  {c3}", flush=True)
    write_json(dict(mode="score", target=a.target, deviation=a.deviation, gate_choice=gate.get("chosen_target"),
                    cases=a.cases.split(","), **provenance(net), criterion3=c3, criterion3_passed=c3_ok, summary=agg,
                    rows=rows), f"brats_segresnet_score_{a.target}{'_' + a.tag if a.tag else ''}.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["gate", "score"])
    ap.add_argument("--cases", default=",".join(REAL_CASES))
    ap.add_argument("--target", choices=sorted(TARGETS), help="score only; must equal the gate's choice")
    ap.add_argument("--arms", default=",".join(ORDER))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--deviation", default="",
                    help="score only: user-approved reason for scoring a target the gate did not choose (logged)")
    ap.add_argument("--tag", default="", help="score only: suffix of the log and of the mask folder, so a later round "
                                              "never overwrites an earlier one (round 2: --tag round2)")
    a = ap.parse_args()
    if a.mode == "score" and not a.target:
        ap.error("score needs --target (the one the gate chose)")
    net = BratsNet(a.threads)
    print(f"device {net.device}, python {sys.version.split()[0]}", flush=True)
    {"gate": run_gate, "score": run_score}[a.mode](a, net)


if __name__ == "__main__":
    main()
