#!/usr/bin/env python3
"""sammed3d_seg_pdgm.py -- SAM-Med3D-turbo with one fixed, label-derived click prompt on every arm of the PDGM AF16 line.

WHY. The MedSAM pass on this line (../ce_retro_pdgm_af16/FINDINGS.md on branch ce-lesion-seg-figure) failed as a
measure: MedSAM under-segments the tumour on the clean truth (Dice 0.52-0.79 against the expert label), so a degraded
image spills the outline outward and RAISES Dice -- zero-filling 0.675 beat MC-GS 0.634. Its option 1 was a stronger
public model whose truth-level Dice reaches 0.85, so that degradation is penalised. This script is that option with
SAM-Med3D-turbo (Wang et al., ECCV 2024; weights blueyo0/SAM-Med3D sam_med3d_turbo.pth).

MODES; score runs only with the protocol the gate fixed, and only if the gate passed:
  gate      TRUTH ONLY, no arm is read. For each case, scan and target (tc = 1|4, wt = 1|2|4, et = 4) it records Dice
            against the expert label after k = 1..K clicks, and the same on three degraded copies of the truth
            (Gaussian blur sigma 1 and 2 voxels, complex noise sigma 0.1 white-matter units), which tests directly the
            failure that sank MedSAM: degradation must LOWER Dice. Writes logs/sammed3d_gate_<scan>.json.
  gate_ref  DIAGNOSTIC, truth only: the repo's own interactive clicks (see predict_ref), the model's best case; never
            used to score arms. Writes logs/sammed3d_gate_ref_<scan>.json.
  score     every arm of the line, with --target and --clicks frozen from the gate. Writes the masks under
            seg_sammed3d/<case>/ and logs/sammed3d_seg_<scan>_<target>_k<k>.json.
            (2026-11-30: the gate failed, so score was never run; see README.md.)

PIPELINE = SAM-Med3D's own reference inference (utils/infer_utils.py of the repo, commit in the log), with two changes
that keep the prompt and the intensity handling identical for every arm:
  * geometry: the arrays are in the voxel order of the original UCSF-PDGM NIfTI (scripts/retro_sim.py loads them with
    nibabel .dataobj), so that file's affine is attached; then torchio Resample(1.5 mm) -> ToCanonical -> CropOrPad
    128^3 centred on the expert label, exactly as the reference;
  * support: every arm is multiplied by the truth's non-zero support (the skull-stripped head of the source image)
    before resampling, so ZNormalization(x > 0) sees the same region for every arm as it does for the truth (the
    truth itself is unchanged by this). Nothing else of the truth reaches an arm's image;
  * clicks: the reference samples clicks at random from the error of the model's previous prediction, which would give
    each arm a different prompt. Here the K clicks are fixed in advance from the EXPERT LABEL ALONE (in ROI space):
    click 1 = the label voxel deepest inside the label (maximum of its distance transform), clicks 2..K = farthest-
    point sampling over the label voxels at least 2 voxels inside it. All positive. They are fed one per iteration
    with the previous low-resolution mask, as in the reference loop, so the result after k clicks is a prefix.
  * no post-processing (the reference has none); prediction mapped back to the 1 mm grid by nearest neighbour.

SCORED TWICE, as the MedSAM pass: vs the expert label (absolute) and vs the model's own mask on the truth
(consistency). Dice and HD95 (mm, 1 mm grid).

  $SAMMED3D_PY sammed3d_seg_pdgm.py gate --scan post
  $SAMMED3D_PY sammed3d_seg_pdgm.py score --scan post --target tc --clicks 3
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

T = Path(os.environ.get("PDGM_TOPIC", "/data0/congcong/code/GS/Results_20260908/CE_retro_af16"))
PDGM = Path("/data2/congcong/data/FM_data/UCSF-PDGM_lh/PKG - UCSF-PDGM Version 5/UCSF-PDGM-v5")
CKPT = Path(os.environ.get("SAMMED3D_CKPT", "/home/congcongliu/models/sam-med3d/sam_med3d_turbo.pth"))
REPO = Path("/home/congcongliu/src/SAM-Med3D")

ORDER = ["zf", "cgsense", "cssense", "jsense", "spirit", "zsssdu", "dip", "inr", "mcinr", "gs_single", "gs_joint"]
LABEL = {"zf": "ZF", "cgsense": "CG-SENSE", "cssense": "CS-SENSE", "jsense": "Joint SENSE", "spirit": "L1-SPIRiT",
         "zsssdu": "ZS-SSDU", "dip": "3D-DIP", "inr": "3D-INR", "mcinr": "MC-INR", "gs_single": "GS-single",
         "gs_joint": "MC-GS"}
REAL_CASES = ["UCSF-PDGM-0004", "UCSF-PDGM-0023", "UCSF-PDGM-0031", "UCSF-PDGM-0053"]
TARGETS = {"tc": (1, 4), "wt": (1, 2, 4), "et": (4,)}
SPACING = 1.5
CROP = 128
K_MAX = 5
INTERIOR = 2.0                      # clicks 2..K come from label voxels at least this deep (voxels, ROI grid)
DEGRADE = [("blur1", "blur", 1.0), ("blur2", "blur", 2.0), ("noise0.1", "noise", 0.1)]


# ---- metrics (same definitions as medsam_seg_pdgm.py) -----------------------------------------------------------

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


# ---- arm paths (transcribed from medsam_seg_pdgm.py, itself from the topic's retro_score.py) ----------------------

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


# ---- clicks from the label alone ----------------------------------------------------------------------------------

def label_clicks(lab, k_max=K_MAX, interior=INTERIOR):
    """K positive clicks (index order of the ROI array) from a binary label: the deepest voxel first, then
    farthest-point sampling over voxels at least `interior` deep (all label voxels if none are that deep)."""
    lab = lab.astype(bool)
    if not lab.any():
        return []
    dt = ndi.distance_transform_edt(np.pad(lab, 1))[1:-1, 1:-1, 1:-1]
    first = np.unravel_index(int(np.argmax(dt)), lab.shape)
    pool = np.argwhere(dt >= min(interior, float(dt.max())))
    pts = [np.array(first)]
    dmin = np.linalg.norm(pool - pts[0], axis=1)
    while len(pts) < k_max and dmin.max() > 0:
        j = int(np.argmax(dmin))
        pts.append(pool[j])
        dmin = np.minimum(dmin, np.linalg.norm(pool - pool[j], axis=1))
    return [tuple(int(c) for c in p) for p in pts]


# ---- SAM-Med3D ------------------------------------------------------------------------------------------------------

class SamMed3D:
    def __init__(self, threads=16):
        import torch
        import medim
        torch.set_num_threads(threads)
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # medim's own loader calls torch.load without map_location (fails on a CPU job) and loads with strict=False,
        # which would hide a key mismatch. Same weights, same 'model_state_dict' key, loaded here and checked.
        model = medim.create_model("SAM-Med3D", pretrained=False)
        sd = torch.load(CKPT, map_location="cpu", weights_only=False)["model_state_dict"]
        res = model.load_state_dict(sd, strict=False)
        assert not res.missing_keys, f"missing keys: {res.missing_keys[:10]}"
        print(f"weights loaded: {len(sd)} tensors, missing 0, unexpected {len(res.unexpected_keys)} "
              f"{res.unexpected_keys[:5]}", flush=True)
        self.model = model.to(self.device).eval()

    def roi(self, vol, ref, affine):
        """reference preprocessing: (1, 1, 128, 128, 128) normalised image, the label in the same ROI, and the
        objects needed to map a prediction back"""
        import torch
        import torchio as tio
        subj = tio.Subject(image=tio.ScalarImage(tensor=torch.from_numpy(vol[None].astype(np.float32)), affine=affine),
                           label=tio.LabelMap(tensor=torch.from_numpy(ref[None].astype(np.uint8)), affine=affine))
        subj = tio.ToCanonical()(tio.Resample(target=SPACING)(subj))
        crop = tio.CropOrPad(mask_name="label", target_shape=(CROP, CROP, CROP))
        sc = crop(subj)
        img = tio.ZNormalization(masking_method=lambda x: x > 0)(sc.image.data.clone())
        return img[None].float(), sc.label.data[0].numpy().astype(bool), sc.image.affine.copy()

    def predict(self, img, clicks):
        """predictions (bool, ROI grid) after 1..len(clicks) clicks, fed one per iteration with the previous
        low-resolution mask, as in the reference sam_model_infer loop"""
        torch, F = self.torch, self.torch.nn.functional
        m = self.model
        outs = []
        with torch.no_grad():
            x = img.to(self.device)
            emb = m.image_encoder(x)
            coords = torch.zeros(1, 0, 3, device=self.device)
            labels = torch.zeros(1, 0, device=self.device)
            prev = torch.zeros(1, 1, CROP // 4, CROP // 4, CROP // 4, device=self.device)
            for c in clicks:
                coords = torch.cat([coords, torch.tensor([[c]], dtype=torch.float32, device=self.device)], dim=1)
                labels = torch.cat([labels, torch.ones(1, 1, device=self.device)], dim=1)
                sp, de = m.prompt_encoder(points=[coords, labels], boxes=None, masks=prev)
                low, _ = m.mask_decoder(image_embeddings=emb, image_pe=m.prompt_encoder.get_dense_pe(),
                                        sparse_prompt_embeddings=sp, dense_prompt_embeddings=de)
                prev = low.detach()
                hr = F.interpolate(low, size=x.shape[-3:], mode="trilinear", align_corners=False)
                outs.append((torch.sigmoid(hr) > 0.5).cpu().numpy()[0, 0])
        return outs

    def predict_ref(self, img, lab_roi, k_max, seed=233):
        """DIAGNOSTIC ONLY (truth): the repo's own interactive protocol -- each click drawn at random from the error
        region of the previous prediction against the label (positive if missed, negative if extra), seeded once per
        image as validate_paired_img_gt does. Uses the label AND the model's own prediction, so it is the model's best
        case; it gives every image a different prompt and is never used to score arms."""
        torch, F = self.torch, self.torch.nn.functional
        m = self.model
        rs = np.random.RandomState(seed)
        gt = lab_roi.astype(bool)
        outs, clicks = [], []
        with torch.no_grad():
            x = img.to(self.device)
            emb = m.image_encoder(x)
            coords = torch.zeros(1, 0, 3, device=self.device)
            labels = torch.zeros(1, 0, device=self.device)
            prev = torch.zeros(1, 1, CROP // 4, CROP // 4, CROP // 4, device=self.device)
            pred = np.zeros_like(gt)
            for _ in range(k_max):
                fn, fp = gt & ~pred, ~gt & pred
                err = fn | fp
                pool = np.argwhere(err) if err.any() else np.argwhere(gt)
                pt = pool[rs.randint(len(pool))]
                pos = bool(fn[tuple(pt)]) if err.any() else True
                clicks.append((tuple(int(c) for c in pt), int(pos)))
                coords = torch.cat([coords, torch.tensor([[pt.tolist()]], dtype=torch.float32, device=self.device)], 1)
                labels = torch.cat([labels, torch.full((1, 1), float(pos), device=self.device)], 1)
                sp, de = m.prompt_encoder(points=[coords, labels], boxes=None, masks=prev)
                low, _ = m.mask_decoder(image_embeddings=emb, image_pe=m.prompt_encoder.get_dense_pe(),
                                        sparse_prompt_embeddings=sp, dense_prompt_embeddings=de)
                prev = low.detach()
                hr = F.interpolate(low, size=x.shape[-3:], mode="trilinear", align_corners=False)
                pred = (torch.sigmoid(hr) > 0.5).cpu().numpy()[0, 0]
                outs.append(pred)
        return outs, clicks


def to_grid(pred_roi, roi_affine, shape, affine):
    """nearest-neighbour map of an ROI prediction back onto the original 1 mm grid (reference data_postprocess)"""
    import torch
    import torchio as tio
    lm = tio.LabelMap(tensor=torch.from_numpy(pred_roi[None].astype(np.float32)), affine=roi_affine)
    ref = tio.ScalarImage(tensor=torch.zeros((1, *shape)), affine=affine)
    out = tio.Resample(target=ref, image_interpolation="nearest")(lm)
    return out.data[0].numpy() > 0.5


# ---- case data ------------------------------------------------------------------------------------------------------

def case_data(case):
    import nibabel as nib
    g = np.load(T / "sim" / case / "gt.npz")
    hdr = nib.load(PDGM / f"{case}_nifti" / f"{case}_T1c.nii.gz")
    assert tuple(hdr.shape) == g["tumor"].shape, (hdr.shape, g["tumor"].shape)
    support = (np.abs(g["pre"]) > 0) | (np.abs(g["post"]) > 0)
    return g, hdr.affine.astype(np.float64), support


def degrade(mag, cpx, kind, val, rng):
    if kind == "blur":
        return ndi.gaussian_filter(mag, val).astype(np.float32)
    n = rng.normal(scale=val, size=cpx.shape) + 1j * rng.normal(scale=val, size=cpx.shape)
    return np.abs(cpx + n).astype(np.float32)


def provenance():
    import hashlib
    h = hashlib.sha256()
    with open(CKPT, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    try:
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = ""
    return dict(ckpt=str(CKPT), ckpt_sha256=h.hexdigest(), sammed3d_repo_commit=commit, spacing=SPACING, crop=CROP,
                k_max=K_MAX, interior=INTERIOR, clicks="label-only: deepest voxel, then farthest-point sampling",
                support="truth non-zero support applied to every arm", postprocess="none")


# ---- modes ----------------------------------------------------------------------------------------------------------

def run_gate(a, net):
    rows = []
    rng = np.random.default_rng(0)
    for case in a.cases.split(","):
        g, aff, support = case_data(case)
        cpx = g[a.scan]
        mag = np.abs(cpx).astype(np.float32)
        for tname in a.targets.split(","):
            ref = np.isin(g["tumor"], TARGETS[tname])
            if not ref.any():
                continue
            img, lab_roi, roi_aff = net.roi(mag, ref, aff)
            clicks = label_clicks(lab_roi)
            preds = net.predict(img, clicks)
            for k, p in enumerate(preds, 1):
                m = to_grid(p, roi_aff, ref.shape, aff)
                rows.append(dict(case=case, target=tname, image="truth", k=k, vox=int(m.sum()),
                                 expert_vox=int(ref.sum()), dice_expert=dice(m, ref), hd95_expert=hd95(m, ref)))
            last = rows[-1]
            print(f"{case} {a.scan} {tname}: expert {last['expert_vox']} vox, clicks {clicks}; truth Dice by k "
                  + " ".join(f"{r['dice_expert']:.3f}" for r in rows[-len(preds):]), flush=True)
            for dname, kind, val in DEGRADE:
                dv = degrade(mag, cpx, kind, val, rng) * support
                img_d, _, _ = net.roi(dv, ref, aff)
                pd = net.predict(img_d, clicks)
                line = []
                for k, p in enumerate(pd, 1):
                    m = to_grid(p, roi_aff, ref.shape, aff)
                    rows.append(dict(case=case, target=tname, image=dname, k=k, vox=int(m.sum()),
                                     expert_vox=int(ref.sum()), dice_expert=dice(m, ref), hd95_expert=hd95(m, ref)))
                    line.append(f"{rows[-1]['dice_expert']:.3f}")
                print(f"    {dname:>9}: " + " ".join(line), flush=True)
    out = T / "logs" / f"sammed3d_gate_{a.scan}.json"
    json.dump(dict(mode="gate", scan=a.scan, degrade=DEGRADE, **provenance(), rows=rows), open(out, "w"), indent=1)
    print("\nmean Dice vs expert over cases (rows: target / image, columns: k = 1..K)")
    for tname in a.targets.split(","):
        for img_name in ["truth"] + [d[0] for d in DEGRADE]:
            vals = []
            for k in range(1, K_MAX + 1):
                rs = [r["dice_expert"] for r in rows if r["target"] == tname and r["image"] == img_name and r["k"] == k]
                vals.append(f"{np.mean(rs):.3f}(min {np.min(rs):.3f})" if rs else "   -   ")
            print(f"  {tname} {img_name:>9}: " + "  ".join(vals))
    print(f"\nwrote {out}")


def run_gate_ref(a, net):
    rows = []
    for case in a.cases.split(","):
        g, aff, _ = case_data(case)
        mag = np.abs(g[a.scan]).astype(np.float32)
        for tname in a.targets.split(","):
            ref = np.isin(g["tumor"], TARGETS[tname])
            if not ref.any():
                continue
            img, lab_roi, roi_aff = net.roi(mag, ref, aff)
            preds, clicks = net.predict_ref(img, lab_roi, a.kref)
            for k, p in enumerate(preds, 1):
                m = to_grid(p, roi_aff, ref.shape, aff)
                rows.append(dict(case=case, target=tname, image="truth", k=k, click=clicks[k - 1], vox=int(m.sum()),
                                 expert_vox=int(ref.sum()), dice_expert=dice(m, ref), hd95_expert=hd95(m, ref)))
            print(f"{case} {a.scan} {tname}: reference clicks, truth Dice by k "
                  + " ".join(f"{r['dice_expert']:.3f}" for r in rows[-len(preds):]), flush=True)
    out = T / "logs" / f"sammed3d_gate_ref_{a.scan}.json"
    json.dump(dict(mode="gate_ref", scan=a.scan, kref=a.kref, seed=233, **provenance(), rows=rows), open(out, "w"),
              indent=1)
    print("\nmean truth Dice vs expert, reference interactive clicks (columns: k = 1..K)")
    for tname in a.targets.split(","):
        vals = []
        for k in range(1, a.kref + 1):
            rs = [r["dice_expert"] for r in rows if r["target"] == tname and r["k"] == k]
            vals.append(f"{np.mean(rs):.3f}(min {np.min(rs):.3f})" if rs else "-")
        print(f"  {tname}: " + "  ".join(vals))
    print(f"\nwrote {out}")


def run_score(a, net):
    rows = []
    k = a.clicks
    for case in a.cases.split(","):
        g, aff, support = case_data(case)
        ref = np.isin(g["tumor"], TARGETS[a.target])
        out_dir = T / "seg_sammed3d" / case
        out_dir.mkdir(parents=True, exist_ok=True)
        mag = np.abs(g[a.scan]).astype(np.float32)
        img, lab_roi, roi_aff = net.roi(mag, ref, aff)
        clicks = label_clicks(lab_roi)[:k]
        tmask = to_grid(net.predict(img, clicks)[-1], roi_aff, ref.shape, aff)
        np.save(out_dir / f"sammed3d_truth_{a.scan}_{a.target}_k{k}.npy", tmask)
        rows.append(dict(case=case, arm="truth", label="truth", vox=int(tmask.sum()), expert_vox=int(ref.sum()),
                         dice_expert=dice(tmask, ref), hd95_expert=hd95(tmask, ref), dice_truthmask=1.0,
                         hd95_truthmask=0.0))
        print(f"\n{case} [{a.scan}, {a.target}, k={k}] clicks {clicks}; truth Dice {rows[-1]['dice_expert']:.3f}",
              flush=True)
        for arm in a.arms.split(","):
            v, p = load_arm(arm, case, a.scan)
            if v is None:
                print(f"  {LABEL.get(arm, arm):>12}  missing: {p}")
                continue
            im, _, _ = net.roi(v * support, ref, aff)
            m = to_grid(net.predict(im, clicks)[-1], roi_aff, ref.shape, aff)
            np.save(out_dir / f"sammed3d_{arm}_{a.scan}_{a.target}_k{k}.npy", m)
            r = dict(case=case, arm=arm, label=LABEL.get(arm, arm), vox=int(m.sum()), expert_vox=int(ref.sum()),
                     dice_expert=dice(m, ref), hd95_expert=hd95(m, ref), dice_truthmask=dice(m, tmask),
                     hd95_truthmask=hd95(m, tmask))
            rows.append(r)
            print(f"  {r['label']:>12}  {r['vox']:6d} vox  vs expert Dice {r['dice_expert']:.3f} HD95 "
                  f"{r['hd95_expert']:5.2f}  vs truth-mask Dice {r['dice_truthmask']:.3f}", flush=True)
    out = T / "logs" / f"sammed3d_seg_{a.scan}_{a.target}_k{k}.json"
    json.dump(dict(mode="score", scan=a.scan, target=a.target, clicks=k, **provenance(), rows=rows),
              open(out, "w"), indent=1)
    arms = [x for x in a.arms.split(",")]
    print(f"\nmean over cases [{a.scan}, {a.target}, k={k}]:  Dice vs expert | Dice vs truth-mask")
    tr = [r["dice_expert"] for r in rows if r["arm"] == "truth"]
    print(f"{'truth':>12} {np.mean(tr):.3f}")
    agg = []
    for arm in arms:
        rs = [r for r in rows if r["arm"] == arm]
        if rs:
            agg.append((arm, np.mean([r["dice_expert"] for r in rs]), np.mean([r["dice_truthmask"] for r in rs]),
                        len(rs)))
    for arm, de, dt, n in sorted(agg, key=lambda t: -t[1]):
        print(f"{LABEL.get(arm, arm):>12} {de:.3f} | {dt:.3f}  (n={n})")
    print(f"\nwrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["gate", "gate_ref", "score"])
    ap.add_argument("--scan", choices=["pre", "post"], default="post")
    ap.add_argument("--cases", default=",".join(REAL_CASES))
    ap.add_argument("--targets", default="tc,wt,et", help="gate only")
    ap.add_argument("--target", choices=sorted(TARGETS), default="tc", help="score only")
    ap.add_argument("--clicks", type=int, default=1, help="score only")
    ap.add_argument("--arms", default=",".join(ORDER))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--kref", type=int, default=10, help="gate_ref only")
    a = ap.parse_args()
    net = SamMed3D(a.threads)
    print(f"device {net.device}, python {sys.version.split()[0]}", flush=True)
    {"gate": run_gate, "gate_ref": run_gate_ref, "score": run_score}[a.mode](a, net)


if __name__ == "__main__":
    main()
