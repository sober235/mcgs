#!/usr/bin/env python3
"""recon_extra.py -- three further comparison methods for the UIH knee generalisation study (T1 + T2, AF12).

User, 2026-12-02: the body-part study needs at least 11 comparison methods; zero-filled does not count, GS-single does.
The nine existing ones (CG-SENSE, CS-SENSE (TV), Joint CS-SENSE, L1-SPIRiT, ZS-SSDU, 3D-DIP, 3D-INR, MC-INR, GS-single)
are joined by three methods from families that are not in the set yet:

  l1wav    L1-wavelet SENSE: min_x 1/2 ||M F S x - y||^2 + lam ||W x||_1, W = Daubechies-4, --level levels, zero padding
           (ptwt on the GPU; the formulation of SigPy's L1WaveletRecon). W acts on the real and the imaginary part; the
           detail coefficients get the complex soft threshold (on the joint magnitude), the approximation is kept.
           FISTA, step 1 / L, L from a power iteration of A^H A.
  llr      multi-contrast locally low-rank SENSE: both contrasts together,
           min sum_c 1/2 ||A_c x_c - y_c||^2 + lam sum_b ||[x_T1,b  x_T2,b]||_*  (b = block of B^3 voxels, a B^3 x 2
           matrix per block), singular-value soft threshold, a new random circular block shift in every iteration
           (seeded), FISTA, step 1 / max(L_T1, L_T2).
  pnpbm4d  plug-and-play ADMM with BM4D: x = argmin 1/2 ||A x - y||^2 + rho/2 ||x - (z - u)||^2 (CG, warm start),
           z = BM4D(x + u, sigma) on the real and the imaginary part separately (bm4d 4.2.5 refuses complex input),
           u = u + x - z; initialised with CG-SENSE (Tikhonov 0.01, as the CG-SENSE arm); the output is x.

Data, operators and the scoring gauge are those of the comparator clone (<topic>/scripts/t1t2_common.py: Pair), so the
three land on exactly the gauge of the other comparators. The clone calls the knee T2 "FLAIR". Each contrast is
normalised by the P99.9 of its own reference, as in that gauge. The comparators are not told which k-space lines are
unacquired, nor are these three.

Outputs go to --out (never into the clone): recon/<method><suffix>_<contrast>_complex.npy and
logs/<method><suffix>.json (rows in the format of the other arms). An existing output is never overwritten. No clock
value or duration is read or written (time rule): the 'seconds' field of the gauge's score row is dropped.

  gpu.py run --gpu N -- @python .../recon_extra.py --topic <clone> --out <dir> --method l1wav --lam 1e-3 --suffix _lam1e-3
"""
import argparse
import json
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--topic", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--method", required=True, choices=["l1wav", "llr", "pnpbm4d"])
ap.add_argument("--contrasts", default="T1,FLAIR", help="l1wav / pnpbm4d: each separately; llr: both together")
ap.add_argument("--lam", type=float, help="l1wav, llr")
ap.add_argument("--sigma", type=float, help="pnpbm4d: BM4D noise level in the gauge (image P99.9 = 1)")
ap.add_argument("--rho", type=float, default=1.0)
ap.add_argument("--iters", type=int, help="FISTA iterations (default 100) or ADMM iterations (default 12)")
ap.add_argument("--wavelet", default="db4")
ap.add_argument("--level", type=int, default=4)
ap.add_argument("--block", type=int, default=8)
ap.add_argument("--cg", type=int, default=8, help="pnpbm4d: CG iterations of each data-consistency step")
ap.add_argument("--init_cg", type=int, default=60, help="pnpbm4d: CG-SENSE initialisation (60 iterations, as that arm)")
ap.add_argument("--threads", type=int, default=16, help="pnpbm4d: BM4D threads")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--suffix", default="")
ap.add_argument("--smoke", action="store_true", help="few iterations; outputs carry the suffix _SMOKE")
args = ap.parse_args()
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
assert vis.isdigit(), f"needs exactly one GPU from gpu.py --gpu, got CUDA_VISIBLE_DEVICES={vis!r}"
assert not any(k.startswith("MASK_H5") for k in os.environ), "the default AF12 mask of the clone must be used"
if args.method in ("l1wav", "llr"):
    assert args.lam is not None and args.lam > 0, "--lam is required"
else:
    assert args.sigma is not None and args.sigma > 0, "--sigma is required"
ITERS = args.iters or (100 if args.method != "pnpbm4d" else 12)
SUFFIX = args.suffix + ("_SMOKE" if args.smoke else "")
if args.smoke:
    ITERS = 3

import numpy as np      # noqa: E402
import torch            # noqa: E402

# full float32 precision: cuDNN convolutions (the wavelet filters of ptwt) default to TF32 on this GPU generation, which
# left a relative round-trip error of 7e-4 in the smoke test (4e-6 on the CPU)
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
TOPIC = Path(args.topic)
sys.path.insert(0, str(TOPIC / "scripts"))
import t1t2_common as C  # noqa: E402  (this clone's gauge)

assert Path(C.R).resolve() == TOPIC.resolve(), f"clone gauge points to {C.R}, not to {TOPIC}"
OUT = Path(args.out)
(OUT / "recon").mkdir(parents=True, exist_ok=True)
(OUT / "logs").mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda:0")
log = lambda *a: print(*a, flush=True)  # noqa: E731
CS = args.contrasts.split(",")
assert set(CS) <= {"T1", "FLAIR"} and len(set(CS)) == len(CS), CS
if args.method == "llr":
    assert CS == ["T1", "FLAIR"], "llr reconstructs the two contrasts together"
LOGP = OUT / "logs" / f"{args.method}{SUFFIX}_{'+'.join(CS)}.json"
RECP = {c: OUT / "recon" / f"{args.method}{SUFFIX}_{c}_complex.npy" for c in CS}
assert not LOGP.exists() and not any(p.exists() for p in RECP.values()), f"refusing to overwrite {args.method}{SUFFIX}"


def cg(applyA, b, iters, x0=None):
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - applyA(x) if x0 is not None else b.clone()
    p = r.clone()
    rs = (r.conj() * r).sum().real
    for _ in range(iters):
        Ap = applyA(p)
        a = rs / (p.conj() * Ap).sum().real.clamp_min(1e-30)
        x = x + a * p
        r = r - a * Ap
        rs_new = (r.conj() * r).sum().real
        if rs_new.sqrt() < 1e-10:
            break
        p = r + (rs_new / rs.clamp_min(1e-30)) * p
        rs = rs_new
    return x


def lipschitz(P, n=20):
    g = torch.Generator(device=dev).manual_seed(1234)
    v = torch.randn(P.G, dtype=torch.complex64, device=dev, generator=g)
    v = v / v.norm()
    lam = 0.0
    for _ in range(n):
        w = P.AHA(v)
        lam = float((v.conj() * w).sum().real)
        v = w / w.norm()
    return lam


def fista(grad, prox, x0, step, iters):
    """x0, grad, prox on lists of tensors (one per contrast)"""
    x = [v.clone() for v in x0]
    z = [v.clone() for v in x0]
    t = 1.0
    for k in range(iters):
        g = grad(z)
        x_new = prox([zi - step * gi for zi, gi in zip(z, g)], step, k)
        t_new = (1.0 + (1.0 + 4.0 * t * t) ** 0.5) / 2.0
        z = [xn + ((t - 1.0) / t_new) * (xn - xo) for xn, xo in zip(x_new, x)]
        x, t = x_new, t_new
        if k % 20 == 0 or k == iters - 1:
            log(f"   iteration {k + 1} of {iters}")
    return x


# ---------------------------------------------------------------- L1-wavelet
def make_wavelet_prox(lam, shape):
    import ptwt
    import pywt
    W = pywt.Wavelet(args.wavelet)

    def dec(v):
        return ptwt.wavedec3(v[None].contiguous(), W, mode="zero", level=args.level)

    def rec(c):
        r = ptwt.waverec3(c, W)[0]
        return r[:shape[0], :shape[1], :shape[2]]

    x = torch.randn(shape, device=dev)                      # perfect reconstruction of the transform pair
    e = float((rec(dec(x)) - x).abs().max() / x.abs().max())
    assert e < 1e-4, f"wavelet round trip error {e}"
    log(f"   wavelet {args.wavelet}, {args.level} levels, zero padding: round trip relative error {e:.1e}")

    def prox(vs, step, k):
        out = []
        for v in vs:
            cr, ci = dec(v.real), dec(v.imag)
            nr, ni = [cr[0]], [ci[0]]                        # approximation kept
            for dr, di in zip(cr[1:], ci[1:]):
                a, b = {}, {}
                for key in dr:
                    mag = torch.sqrt(dr[key] ** 2 + di[key] ** 2)
                    s = torch.clamp(1.0 - step * lam / mag.clamp_min(1e-12), min=0.0)
                    a[key], b[key] = dr[key] * s, di[key] * s
                nr.append(a)
                ni.append(b)
            out.append(torch.complex(rec(tuple(nr)), rec(tuple(ni))))
        return out
    return prox


# ---------------------------------------------------------------- locally low rank (both contrasts)
def make_llr_prox(lam, shape):
    B = args.block
    D = [((n + B - 1) // B) * B for n in shape]
    gen = torch.Generator().manual_seed(args.seed)

    def prox(vs, step, k):
        sh = [int(s) for s in torch.randint(0, B, (3,), generator=gen)]
        X = torch.roll(torch.stack(vs, -1), shifts=sh, dims=(0, 1, 2))
        Xp = torch.zeros(D + [len(vs)], dtype=X.dtype, device=X.device)
        Xp[:shape[0], :shape[1], :shape[2]] = X
        nb = [d // B for d in D]
        M = Xp.reshape(nb[0], B, nb[1], B, nb[2], B, len(vs)).permute(0, 2, 4, 1, 3, 5, 6).reshape(-1, B ** 3, len(vs))
        # singular-value soft threshold through the small Gram matrix: with M = U S V^H,
        # M_new = U (S - t)_+ V^H = M V diag((s - t)_+ / s) V^H, and M^H M = V diag(s^2) V^H (batched 2 x 2 eigh)
        e, V = torch.linalg.eigh(M.mH @ M)
        s = torch.sqrt(torch.clamp(e, min=0.0))
        r = torch.clamp(s - step * lam, min=0.0) / torch.clamp(s, min=1e-12)
        M = M @ ((V * r[:, None, :].to(V.dtype)) @ V.mH)
        Xp = M.reshape(nb[0], nb[1], nb[2], B, B, B, len(vs)).permute(0, 3, 1, 4, 2, 5, 6).reshape(D + [len(vs)])
        X = torch.roll(Xp[:shape[0], :shape[1], :shape[2]], shifts=[-s for s in sh], dims=(0, 1, 2))
        return [X[..., i].contiguous() for i in range(len(vs))]

    # check the block bookkeeping: with a zero threshold the prox must return its input
    g = torch.Generator(device=dev).manual_seed(7)
    t = [torch.randn(shape, dtype=torch.complex64, device=dev, generator=g) for _ in range(2)]
    e = max(float((a - b).abs().max()) for a, b in zip(prox(t, 0.0, -1), t))
    assert e < 1e-4, f"llr block bookkeeping error {e}"
    log(f"   llr blocks {B}^3, both contrasts, zero-threshold identity error {e:.1e}")
    gen.manual_seed(args.seed)                              # the check must not move the shift sequence
    return prox


# ---------------------------------------------------------------- PnP-ADMM with BM4D
def pnp_bm4d(P):
    import bm4d
    prof = bm4d.BM4DProfile()                               # the default 'np' profile
    prof.num_threads = args.threads

    def den(v):
        out = []
        for part in (v.real, v.imag):
            a = part.float().cpu().numpy()
            d = np.asarray(bm4d.bm4d(a, args.sigma, prof), dtype=np.float32)
            assert d.shape == a.shape and np.isfinite(d).all(), "BM4D returned a misshaped or nonfinite volume"
            out.append(torch.from_numpy(d))
        return torch.complex(out[0], out[1]).to(dev)

    b = P.sense_adj(P.y)
    x = cg(lambda v: P.AHA(v) + 0.01 * v, b, args.init_cg)
    z, u = x.clone(), torch.zeros_like(x)
    for k in range(ITERS):
        x = cg(lambda v: P.AHA(v) + args.rho * v, b + args.rho * (z - u), args.cg, x0=x)
        z = den(x + u)
        u = u + x - z
        log(f"   ADMM iteration {k + 1} of {ITERS}: relative primal residual {float((x - z).norm() / x.norm()):.4f}")
    return x


# ---------------------------------------------------------------- run
pairs = [C.Pair(c, dev) for c in CS]
for P in pairs:
    log(f"[{P.contrast}] coils {P.NC}, grid {P.G}, acquired fraction {float(P.m3.float().mean()):.5f}")
params = dict(method=args.method, iterations=ITERS, smoke=args.smoke)
if args.method == "l1wav":
    params.update(lam=args.lam, wavelet=args.wavelet, level=args.level)
    xs = []
    for P in pairs:
        L = lipschitz(P)
        log(f"[{P.contrast}] Lipschitz constant of A^H A {L:.4f}")
        b = P.sense_adj(P.y)
        prox = make_wavelet_prox(args.lam, P.G)
        xs += fista(lambda z, P=P, b=b: [P.AHA(z[0]) - b], prox, [torch.zeros_like(b)], 1.0 / L, ITERS)
        params[f"lipschitz_{P.contrast}"] = L
elif args.method == "llr":
    params.update(lam=args.lam, block=args.block, seed=args.seed)
    Ls = [lipschitz(P) for P in pairs]
    log(f"Lipschitz constants {Ls}")
    bs = [P.sense_adj(P.y) for P in pairs]
    prox = make_llr_prox(args.lam, pairs[0].G)
    assert pairs[0].G == pairs[1].G
    xs = fista(lambda z: [P.AHA(zi) - b for P, zi, b in zip(pairs, z, bs)], prox, [torch.zeros_like(b) for b in bs],
               1.0 / max(Ls), ITERS)
    params.update(lipschitz=dict(zip(CS, Ls)))
else:
    params.update(sigma=args.sigma, rho=args.rho, cg=args.cg, init_cg=args.init_cg, bm4d_profile="np",
                  bm4d_parts="real and imaginary separately")
    xs = [pnp_bm4d(P) for P in pairs]

rows = []
for P, x in zip(pairs, xs):
    assert torch.isfinite(x.real).all() and torch.isfinite(x.imag).all(), f"{P.contrast}: nonfinite reconstruction"
    row = P.score(x, args.method + SUFFIX, **{k: v for k, v in params.items() if k != "method" and not isinstance(v, dict)})
    row.pop("seconds", None)
    rows.append(row)
    tmp = RECP[P.contrast].with_name(RECP[P.contrast].name + f".tmp{os.getpid()}.npy")
    np.save(tmp, x.cpu().numpy().astype(np.complex64))
    os.replace(tmp, RECP[P.contrast])
    log(f"[{P.contrast}] {args.method}{SUFFIX}: head PSNR {row['head_psnr']:.3f}, head SSIM {row['head_ssim']:.4f}, "
        f"whole PSNR {row['psnr']:.3f}, NMSE {row['nmse']:.5f}")
tmp = LOGP.with_name(LOGP.name + f".tmp{os.getpid()}")
tmp.write_text(json.dumps({"topic": str(TOPIC), "contrasts": CS, "params": params, "rows": rows}, indent=2))
os.replace(tmp, LOGP)
log(f"WROTE {LOGP}")
log("EXTRA_DONE")
