"""Follow-up of the third version: the image of a state made by moving the reference state's IMAGE.

The third version renders a state by moving the Gaussian centres and splatting again. The voxelizer samples the
Gaussians at the voxel centres, so a sub-voxel move changes the rendered image differently from moving the image
itself (nrender.py measures it), while the simulated data of a state are the reference image moved by a band-limited
resampling. Here the reference state's render x is resampled instead:

    x_k = x o T_k^-1,      T_k(x) = pose_k(inter(inter^-1(x) + u_k(inter^-1(x))))      (the adapter's transform, T2W frame)

with the simulator's kind of interpolation (warp._resample): exact 2x Fourier upsampling of the zero-padded volume,
then a spline on the fine grid. The spline is a cubic B-spline (the simulator's is quintic); its prefilter is applied
in the Fourier domain, and the 64 taps are taken as 8 trilinear look-ups (the B-spline's weights are positive, so two
neighbouring taps of an axis are one linear look-up between them). T_k is fixed (truth arm), so the positions and
weights are computed once. A voxel whose source position is itself keeps its value.

No clock value is read or printed.
"""
import numpy as np

PAD = 16                    # warp.PAD: zero padding (voxels) before the upsampling


def state_model(final, k, shape):
    """What a run's adapter does to state k, in the T2W frame: (forward displacement x -> T(x) - x on the grid,
    the state's field on the canonical grid or None, the inter-scan pose). `final` is the adapter's state record."""
    import geom
    import nadapter
    import warp
    rigid = lambda d: geom.Rigid(geom.rotmat(np.deg2rad(np.asarray(d["theta_deg"], dtype=np.float64))),
                                 np.asarray(d["t_mm"], dtype=np.float64))
    x = geom.grid_mm(shape)
    inter = rigid(final) if final.get("theta_deg") is not None else geom.Rigid.identity()
    r = inter.inverse().apply(x)
    ctrl = (final.get("field") or {}).get("ctrl_mm")
    ugrid = nadapter.dense_field(ctrl[k], shape) if ctrl is not None else None
    q = r if ugrid is None else r + warp._interp_field(ugrid, r)
    return rigid(final["segments"][k]).apply(inter.apply(q)) - x, ugrid, inter


def backward_positions(d, iters=8):
    """r (*shape, 3), mm, with r + d(r) = the grid point: the fixed point of warp.nonrigid_then_rigid, for the
    forward displacement d (*shape, 3) on the grid."""
    import geom
    import warp
    s0 = geom.grid_mm(d.shape[:3])
    r = s0.copy()
    for _ in range(iters):
        r = s0 - warp._interp_field(d, r)
    return r


def bspline3(t):
    """The four cubic B-spline weights of the taps floor-1 .. floor+2 for the fraction t in [0, 1), (..., 4)."""
    t = np.asarray(t, dtype=np.float64)
    return np.stack([(1 - t) ** 3, 3 * t ** 3 - 6 * t ** 2 + 4, -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3], -1) / 6.0


def make_image_warp(r_mm, tol_mm=1e-4, dtype=None, pad=PAD):
    """torch module: forward(x) = x o T^-1 for a complex volume x, where r_mm (*shape, 3) holds, for every voxel,
    the position (mm, centre origin) its value comes from. Voxels whose source is within tol_mm of themselves are
    copied."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dtype = dtype or torch.float32
    r = np.asarray(r_mm, dtype=np.float64)
    shape = tuple(r.shape[:3])
    axes = [np.arange(n, dtype=np.float64) - (n - 1) / 2.0 for n in shape]
    s0 = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    sel = np.flatnonzero((np.abs(r - s0).max(-1) > tol_mm).ravel())
    pshape = tuple(n + 2 * pad for n in shape)
    fshape = tuple(2 * n for n in pshape)
    c = (np.asarray(shape) - 1) / 2.0
    f = 2.0 * (r.reshape(-1, 3)[sel] + c + pad)                     # position on the fine grid (warp._resample)
    base = np.floor(f)
    assert sel.size == 0 or (base.min(0) >= 1).all() and (base.max(0) + 2 <= np.asarray(fshape) - 1).all(), \
        "a source position leaves the padded volume"
    w = bspline3(f - base)                                          # (M, 3, 4)
    g0, g1 = w[..., 0] + w[..., 1], w[..., 2] + w[..., 3]           # two linear look-ups per axis
    h0, h1 = base - 1 + w[..., 1] / g0, base + 1 + w[..., 3] / g1
    scale = 2.0 / (np.asarray(fshape) - 1)                          # grid_sample, align_corners=True
    pos = np.stack([h0 * scale - 1.0, h1 * scale - 1.0], axis=-1)   # (M, 3, 2), normalised
    wt = np.stack([g0, g1], axis=-1)                                # (M, 3, 2)
    # the B-spline's prefilter on the fine grid, for the frequencies the padded volume has (fftshift order)
    pre = [3.0 / (2.0 + np.cos(np.pi * (np.arange(n) - n // 2) / n)) for n in pshape]

    class ImageWarp(nn.Module):
        def __init__(self):
            super().__init__()
            self.shape, self.pshape, self.fshape, self.pad, self.n_moved = shape, pshape, fshape, pad, int(sel.size)
            self.register_buffer("sel", torch.from_numpy(sel.astype(np.int64)), persistent=False)
            self.register_buffer("pos", torch.tensor(pos, dtype=dtype), persistent=False)
            self.register_buffer("wt", torch.tensor(wt, dtype=dtype), persistent=False)
            for a in range(3):
                self.register_buffer(f"pre{a}", torch.tensor(pre[a], dtype=dtype), persistent=False)

        def coefficients(self, x):
            """B-spline coefficients of x on the 2x grid, real view (1, 2, *fshape)."""
            p, n = self.pad, self.pshape
            xp = torch.view_as_complex(F.pad(torch.view_as_real(x), (0, 0, p, p, p, p, p, p)).contiguous())
            k = torch.fft.fftshift(torch.fft.fftn(xp))
            k = k * self.pre0[:, None, None] * self.pre1[None, :, None] * self.pre2[None, None, :]
            big = k.new_zeros(self.fshape)
            lo = [m - m // 2 for m in n]                            # warp._upsample2
            big[lo[0]:lo[0] + n[0], lo[1]:lo[1] + n[1], lo[2]:lo[2] + n[2]] = k
            fine = torch.fft.ifftn(torch.fft.ifftshift(big)) * 8.0
            return torch.view_as_real(fine).permute(3, 0, 1, 2).unsqueeze(0)

        def forward(self, x):
            assert tuple(x.shape) == self.shape and torch.is_complex(x)
            if self.n_moved == 0:
                return x
            coef = self.coefficients(x)
            vals = None
            for a in range(2):
                for b in range(2):
                    for cc in range(2):
                        # grid_sample's x, y, z are the last, middle and first volume axes
                        g = torch.stack([self.pos[:, 2, cc], self.pos[:, 1, b], self.pos[:, 0, a]], dim=-1)
                        s = F.grid_sample(coef, g.view(1, -1, 1, 1, 3).to(coef.dtype), mode="bilinear",
                                          padding_mode="zeros", align_corners=True).view(2, -1)
                        s = s * (self.wt[:, 0, a] * self.wt[:, 1, b] * self.wt[:, 2, cc]).to(coef.dtype)
                        vals = s if vals is None else vals + s
            xr = torch.view_as_real(x).reshape(-1, 2)
            out = xr.index_copy(0, self.sel, vals.t().to(xr.dtype))
            return torch.view_as_complex(out.reshape(*self.shape, 2))

    return ImageWarp()
