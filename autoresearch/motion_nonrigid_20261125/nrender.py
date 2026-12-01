#!/usr/bin/env python3
"""Follow-up of the third version: is the render of a moved state the reference render moved by the same transform?

A state other than the reference is rendered by moving the Gaussian centres and splatting again. The simulated data
of that state are the reference IMAGE moved by a band-limited resampling. If the two operations differ, the second
state's data cannot be fitted even with the true transform, and the shared Gaussians have to give way.

    nrender.py --cond Nc --pairs MODEL=TRANSFORM [...] --gpu N [--name rchk]      (amax, one GPU, forward only)
    nrender.py --analyse --cond Nc [--name rchk]                                  (amax, CPU)
    nrender.py --operator COND:ARM[:TAG] [...]                                    (amax, CPU)

The last mode checks the remedy's operator (nwarp: the reference IMAGE resampled with a run's fixed transform) on the
ground-truth image: against the simulator's own resampling with the same transform, and against the image moved by
the true field.

MODEL and TRANSFORM are finished runs, COND:ARM[:TAG]: the Gaussians of MODEL (its last checkpoint) are rendered in
the reference state and in state 1 with the adapter set to what TRANSFORM ended with (inter-scan pose, state pose,
state field). The runs may belong to other conditions than --cond: the trainer is only built to render, its data are
not used. For every model the state is also rendered with pure translations of SHIFTS_MM along axis 1 (no
field), where the exact answer is a Fourier shift. No training, no score, nothing of a finished run is changed.

The first mode builds the trainer exactly as a training of the condition's truth arm does (nrun / npatch, frozen
settings), lets arc/cycle.py load the first checkpoint, and stops at the first render after that. The analysis
compares, over the whole volume and inside the head mask,
    R = || render(state) - reference render moved ||^2      with     M = || reference render - reference render moved ||^2
(R / M = 0: the two operations agree; R / M = 1: moving the Gaussians is as far from the moved image as not moving at
all). No clock value is read or printed.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import ncommon
from ncommon import ROOT3

import mrun  # noqa: E402  (second version, on this study's root)
import nrun  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = ROOT3 / "render"
SHIFTS_MM = (0.25, 0.5, 1.0)
log = lambda *a: print(*a, flush=True)


def exp_of(spec):
    cond, arm, *tag = spec.split(":")
    return mrun.exp_name("af12", "il", cond, arm, tag=tag[0] if tag else "")


def ckpt_of(spec):
    e = exp_of(spec)
    return mrun.RES2 / e / e / "checkpoints" / "latest.pth"


# ------------------------------------------------------------------------------------------- GPU side (child)
def set_adapter(ad, final):
    """Put the adapter into the state a run ended with (the record of mpatch.save: `final`)."""
    import torch
    with torch.no_grad():
        ad.theta.copy_(torch.deg2rad(torch.tensor(final["theta_deg"], dtype=torch.float32)))
        ad.t_mm.copy_(torch.tensor(final["t_mm"], dtype=torch.float32))
        ad.seg_theta.zero_()
        ad.seg_t_mm.zero_()
        ad.seg_ctrl.zero_()
        for k, s in enumerate(final["segments"][:ad.n_segments]):
            ad.seg_theta[k].copy_(torch.deg2rad(torch.tensor(s["theta_deg"], dtype=torch.float32)))
            ad.seg_t_mm[k].copy_(torch.tensor(s["t_mm"], dtype=torch.float32))
        f = final.get("field")
        if f:
            assert int(f["grid"]) == ad.field_grid and float(f["u_max_mm"]) == ad.field_max_mm, "another field model"
            for k, c in enumerate(f["ctrl_mm"][:ad.n_segments]):
                x = torch.tensor(np.clip(np.asarray(c) / ad.field_max_mm, -0.999, 0.999), dtype=torch.float32)
                ad.seg_ctrl[k].copy_(torch.atanh(x))
                got = ad.field_ctrl_mm(k).cpu().numpy()
                assert np.abs(got - np.asarray(c)).max() < 1e-4, "the field of the run is not reproduced"


def install_probe(pairs, out):
    """After cycle.py has loaded the first checkpoint, the first render call runs the probe and ends the process."""
    import torch
    import trainers.joint_trainer as JT
    from adapter import render_transformed

    J = JT.JointTrainer
    render0, load0, armed = J._render, torch.load, []

    def load(f, *a, **k):
        if str(f) == pairs[0]["ckpt"]:
            armed.append(1)
        return load0(f, *a, **k)

    @torch.no_grad()
    def probe(tr):
        ad, m, vox = tr.motion, tr.model, tr.voxelizer

        def rend(seg):
            v = render_transformed(vox, m.positions, m.get_scale_values(), m.rotations, m.get_density("contrast"), ad, seg)
            if m.has_private:
                v = v + render_transformed(vox, m.private_positions, m.get_private_scale_values(), m.private_rotations,
                                           m.get_private_density(), ad, seg)
            return v.detach().cpu().numpy().astype(np.complex64)

        arrays = {}
        for i, p in enumerate(pairs):
            m.load_state_dict(load0(p["ckpt"], map_location="cpu", weights_only=False)["model_state"])
            set_adapter(ad, json.loads(Path(p["motion"]).read_text())["final"])
            arrays[f"p{i}_ref"], arrays[f"p{i}_state"] = rend(0), rend(1)
            same = float(np.abs(arrays[f"p{i}_ref"] - render0(tr, "contrast").detach().cpu().numpy()).max())
            print(f"[nrender] pair {i} ({p['model']} = {p['transform']}): {int(m.positions.shape[0])} Gaussians, "
                  f"|reference render| max {float(np.abs(arrays[f'p{i}_ref']).max()):.4f}, difference to the trainer's "
                  f"own render {same:.2e}", flush=True)
            ad.seg_theta.zero_()
            ad.seg_ctrl.zero_()
            for j, d in enumerate(SHIFTS_MM):                     # pure translation of state 1 along axis 1
                ad.seg_t_mm.zero_()
                ad.seg_t_mm[1, 1] = float(d)
                arrays[f"p{i}_shift{j}"] = rend(1)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, **arrays)
        print(f"[nrender] saved {Path(out).name}: {sorted(arrays)}", flush=True)

    def render(self, channel):
        if not armed:
            return render0(self, channel)
        probe(self)
        raise SystemExit(0)

    torch.load, J._render = load, render


def child(argv):
    import runpy
    import npatch
    i = argv.index("--")
    a = dict(zip(argv[1:i:2], argv[2:i:2]))
    cfg = npatch.validate(json.loads(Path(a["--motion"]).read_text()))
    cyc = argv[i + 1:]
    tr_root = Path.cwd()
    assert (tr_root / "arc/cycle.py").is_file(), "run from the trainer copy"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = cyc[cyc.index("--gpu") + 1]
    sys.path.insert(0, str(tr_root / "paired_gs"))
    npatch.install(cfg)
    install_probe(json.loads(Path(a["--pairs-file"]).read_text()), a["--out"])
    sys.argv = [str(tr_root / "arc/cycle.py"), *cyc]
    runpy.run_path(sys.argv[0], run_name="__main__")


# ------------------------------------------------------------------------------------------- launcher
def launch(cond, pair_specs, gpu, name):
    import run as run1
    n = run1.ensure_trainer(tr=mrun.TR2, root=mrun.ROOT2, res=mrun.RES2)
    log(f"trainer copy verified: {n} files")
    settings = json.loads((HERE / "settings_frozen.json").read_text())
    pairs = []
    for s in pair_specs:
        model, transform = s.split("=")
        p = dict(model=model, transform=transform, ckpt=str(ckpt_of(model)),
                 motion=str(mrun.RES2 / f"{exp_of(transform)}_motion.json"))
        assert Path(p["ckpt"]).exists() and Path(p["motion"]).exists(), f"missing files of {s}"
        pairs.append(p)
    cfg = nrun.motion_config("af12", "il", cond, "On", 42, settings, tag=name)      # the truth arm's adapter
    exp = cfg["exp"]
    mfile = mrun.motion_path(exp)
    mfile.parent.mkdir(parents=True, exist_ok=True)
    mfile.write_text(json.dumps(cfg, indent=1))
    pfile = mfile.with_name(f"{exp}_pairs.json")
    pfile.write_text(json.dumps(pairs, indent=1))
    out = OUT / f"{name}_{cond}.npz"
    assert not out.exists(), f"{out.name} exists; finished probes are not overwritten"
    recipe, _ = mrun.recipe_tail("On", 42, False)
    cmd = [sys.executable, "-u", str(HERE / "nrender.py"), "--child", "--motion", str(mfile), "--pairs-file", str(pfile),
           "--out", str(out), "--", "--exp", exp, "--gpu", str(gpu), *recipe,
           "--base_cfg", str(mrun.write_config("af12", "il", cond, "On")), "--from_ckpt", pairs[0]["ckpt"]]
    log(f"===== {exp}: {len(pairs)} pairs")
    p = subprocess.Popen(cmd, cwd=str(mrun.TR2), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        sys.stdout.write(run1.strip_durations(line))
        sys.stdout.flush()
    rc = p.wait()
    assert rc == 0 and out.exists(), f"probe failed (exit {rc})"
    log(f"done: {out.name}")


# ------------------------------------------------------------------------------------------- analysis (CPU)
def analyse(cond, name, procs):
    import nceil
    import warp
    out = OUT / f"{name}_{cond}.npz"
    exp = mrun.exp_name("af12", "il", cond, "On", tag=name)
    pairs = json.loads(mrun.motion_path(exp).with_name(f"{exp}_pairs.json").read_text())
    base = nceil.load_run(exp_of(pairs[0]["transform"]))
    g = nceil.Gauge(base["gt"])
    fields = {}                                             # the true field of the transform's own condition
    res = dict(cond=cond, name=name, shifts_mm=list(SHIFTS_MM), pairs=[])

    def ratio(got, moved, ref):
        r, m = np.abs(got - moved) ** 2, np.abs(ref - moved) ** 2
        return dict(all=float(r.sum() / m.sum()), head=float(r[g.head].sum() / m[g.head].sum()),
                    r_over_signal=float(r.sum() / (np.abs(ref) ** 2).sum()),
                    m_over_signal=float(m.sum() / (np.abs(ref) ** 2).sum()))

    with np.load(out) as z:
        for i, p in enumerate(pairs):
            ref = z[f"p{i}_ref"].astype(np.complex128)
            row = dict(model=p["model"], transform=p["transform"], psnr_ref=g.psnr(ref), shifts={})
            for j, d in enumerate(SHIFTS_MM):
                row["shifts"][str(d)] = ratio(z[f"p{i}_shift{j}"], warp.fourier_shift(ref, (0.0, d, 0.0)), ref)
            final = json.loads(Path(p["motion"]).read_text())["final"]
            c = p["transform"].split(":")[0]
            if c not in fields:
                fields[c] = nceil.true_field(c, ref.shape)[0]
            u = fields[c]
            d, ugrid, inter = nceil.state_model(final, 1, ref.shape)
            dens = None if ugrid is None else nceil.inv_det(ugrid)
            w = nceil.warp_all(ref, {"run": (d, dens, inter), "truth": (u, None, None)}, procs)
            moved, fac = w["run"]
            st = z[f"p{i}_state"]
            row["state"] = ratio(st, moved, ref)
            if fac is not None:
                row["state_with_density"] = ratio(st, moved * fac, ref)
            row["state_vs_truth"] = ratio(st, w["truth"][0], ref)        # M here: the true motion on this image
            row["run_vs_truth"] = ratio(moved, w["truth"][0], ref)       # the transform's own error, no renderer
            res["pairs"].append(row)
            log(f"[nrender {cond}] Gaussians of {p['model']} (reference render {row['psnr_ref']:.3f} dB), transform of "
                f"{p['transform']}:")
            for k, v in row["shifts"].items():
                log(f"  pure translation {k} mm: R / M = {v['all']:.4f} (head {v['head']:.4f}); M = {v['m_over_signal']:.5f}, "
                    f"R = {v['r_over_signal']:.5f} of the image energy")
            v = row["state"]
            log(f"  the run's transform: R / M = {v['all']:.4f} (head {v['head']:.4f}); M = {v['m_over_signal']:.5f}, R = "
                f"{v['r_over_signal']:.5f} of the image energy"
                + (f"; with the density factor of moved centres R / M = {row['state_with_density']['all']:.4f}"
                   if fac is not None else ""))
            log(f"  against the image moved by the TRUE field: render of the state {row['state_vs_truth']['all']:.4f}, the "
                f"run's transform applied exactly {row['run_vs_truth']['all']:.4f} (shares of the true motion's effect "
                f"{row['state_vs_truth']['m_over_signal']:.5f})")
    f = ROOT3 / "eval" / f"nrender_{name}_{cond}.json"
    f.write_text(json.dumps(res, indent=1))
    art = os.environ.get("MCGS_ARTIFACT_DIR")
    if art:
        (Path(art) / f.name).write_text(f.read_text())
    log(f"wrote {f.name}")


def operator(specs, procs):
    import nceil
    import nwarp
    jobs = []
    for spec in specs:                                      # the simulator's resampling first (forked workers)
        cond = spec.split(":")[0]
        run = nceil.load_run(exp_of(spec))
        assert run is not None and run["final"] is not None, f"{spec} is not a finished run with states"
        m = run["gt_complex"].astype(np.complex128)
        d = nwarp.state_model(run["final"], 1, m.shape)[0]
        w = nceil.warp_all(m, {"run": (d, None, None), "truth": (nceil.true_field(cond, m.shape)[0], None, None)}, procs)
        jobs.append((spec, m, d, w["run"][0], w["truth"][0], nceil.Gauge(run["gt"]).head))
    import torch
    res = {}
    for spec, m, d, want, tru, head in jobs:
        op = nwarp.make_image_warp(nwarp.backward_positions(d))
        with torch.no_grad():
            got = op(torch.from_numpy(m.astype(np.complex64))).numpy().astype(np.complex128)
        e = lambda a, b: np.abs(a - b) ** 2
        M = e(m, tru)
        row = dict(n_moved=op.n_moved, voxels=int(m.size), motion_over_signal=float(M.sum() / (np.abs(m) ** 2).sum()))
        for key, a, b in (("operator_vs_simulator", got, want), ("operator_vs_truth", got, tru),
                          ("simulator_vs_truth", want, tru)):
            row[key] = float(e(a, b).sum() / M.sum())
            row[key + "_head"] = float(e(a, b)[head].sum() / M[head].sum())
        res[spec] = row
        log(f"[operator {spec}] {row['n_moved']} of {row['voxels']} voxels resampled; shares of the true motion's "
            f"effect ({row['motion_over_signal']:.5f} of the image energy): image-domain warp against the simulator's "
            f"resampling with the same transform {row['operator_vs_simulator']:.5f} (head "
            f"{row['operator_vs_simulator_head']:.5f}); against the image moved by the true field "
            f"{row['operator_vs_truth']:.4f} (head {row['operator_vs_truth_head']:.4f}); the simulator's resampling "
            f"with the run's transform against the true field {row['simulator_vs_truth']:.4f}")
    f = ROOT3 / "eval" / "nrender_operator.json"
    f.write_text(json.dumps(res, indent=1))
    art = os.environ.get("MCGS_ARTIFACT_DIR")
    if art:
        (Path(art) / f.name).write_text(f.read_text())
    log(f"wrote {f.name}")


if __name__ == "__main__":
    if "--child" in sys.argv[:2]:
        child(sys.argv[1:])
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond")
    ap.add_argument("--operator", nargs="+", metavar="COND:ARM[:TAG]")
    ap.add_argument("--pairs", nargs="*", default=[], metavar="MODEL=TRANSFORM")
    ap.add_argument("--gpu")
    ap.add_argument("--name", default="rchk")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    if args.operator:
        operator(args.operator, args.procs)
    elif args.analyse:
        analyse(args.cond, args.name, args.procs)
    else:
        assert args.cond and args.gpu is not None and args.pairs, "--cond, --gpu and --pairs are required"
        launch(args.cond, args.pairs, args.gpu, args.name)
