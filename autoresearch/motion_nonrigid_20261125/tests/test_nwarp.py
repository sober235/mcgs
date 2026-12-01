import numpy as np
import pytest
import torch

import ncommon  # noqa: F401
import geom
import nadapter
import npatch
import nrun
import nwarp
import warp

SHAPE = (24, 20, 16)


def _smooth_volume(seed=0, cut=0.25):
    """A complex volume with no content above `cut` cycles per voxel and nothing near the border."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(SHAPE) + 1j * rng.standard_normal(SHAPE)
    f = np.stack(np.meshgrid(*[np.fft.fftfreq(n) for n in SHAPE], indexing="ij"), -1)
    v = np.fft.ifftn(np.fft.fftn(v) * (np.abs(f).max(-1) <= cut))
    win = np.ones(SHAPE)
    for ax, n in enumerate(SHAPE):
        w = np.clip((np.minimum(np.arange(n), n - 1 - np.arange(n)) - 2) / 3.0, 0.0, 1.0)
        win = win * w.reshape([-1 if a == ax else 1 for a in range(3)])
    return v * win


def _field(amp=0.6):
    """A smooth forward displacement (mm) that vanishes at the border."""
    r = np.stack(np.meshgrid(*[(np.arange(n) + 0.5) / n for n in SHAPE], indexing="ij"), axis=-1)
    bump = np.prod(np.sin(np.pi * r) ** 2, axis=-1)
    return amp * bump[..., None] * np.array([1.0, -0.7, 0.4])


def _warp_of(d, dtype=torch.float64):
    return nwarp.make_image_warp(nwarp.backward_positions(d), dtype=dtype)


def test_no_motion_returns_the_input():
    x = torch.tensor(_smooth_volume())
    w = _warp_of(np.zeros((*SHAPE, 3)))
    assert w.n_moved == 0 and w(x) is x


def test_a_whole_voxel_shift_is_a_roll():
    x = _smooth_volume(cut=0.5)                                   # any content: grid points are reproduced exactly
    d = np.zeros((*SHAPE, 3))
    d[..., 0] = 1.0                                               # everything moves one voxel along axis 0
    got = _warp_of(d)(torch.tensor(x)).numpy()
    assert np.abs(got - np.roll(x, 1, axis=0)).max() < 1e-10 * np.abs(x).max()


def test_matches_the_simulators_resampling():
    x, d = _smooth_volume(), _field()
    r = nwarp.backward_positions(d)
    want = warp._resample(x, r)                                   # quintic spline on the 2x grid
    w = _warp_of(d)
    got = w(torch.tensor(x)).numpy()
    assert 0 < w.n_moved < x.size
    moved = float((np.abs(x - want) ** 2).sum())
    share = float((np.abs(got - want) ** 2).sum()) / moved        # cubic against quintic: 0.1 % of the motion's effect
    assert share < 1e-3, share
    # single precision, as in the training
    got32 = nwarp.make_image_warp(r)(torch.tensor(x.astype(np.complex64))).numpy()
    share32 = float((np.abs(got32 - want) ** 2).sum()) / moved
    assert share32 < 1e-3, share32


def test_the_warp_is_linear_and_its_gradient_is_the_adjoint():
    w = _warp_of(_field())
    rng = np.random.default_rng(3)
    cplx = lambda: torch.tensor(rng.standard_normal(SHAPE) + 1j * rng.standard_normal(SHAPE))
    x, x2, y = cplx().requires_grad_(True), cplx(), cplx()
    (torch.conj(y) * w(x)).sum().real.backward()                  # L = Re <y, W x>; x.grad = W^H y
    lhs = (torch.conj(y) * w(x2)).sum()
    rhs = (torch.conj(x.grad) * x2).sum()
    assert abs(complex(lhs - rhs)) < 1e-9 * abs(complex(lhs))
    a = 0.3 - 0.8j
    assert torch.allclose(w(a * x2 + y), a * w(x2) + w(y), atol=1e-10)


def _adapter_map(ad, k):
    """(T2W-frame grid x, where the adapter puts the point that the reference state shows at x, state_model's d)."""
    final = ad.state()
    d, ugrid, inter = nwarp.state_model(final, k, SHAPE)
    x = geom.grid_mm(SHAPE)
    p = torch.tensor(inter.inverse().apply(x).reshape(-1, 3), dtype=torch.float32) / ad.half_mm
    with torch.no_grad():
        t = (ad.transform(p, k)[0] * ad.half_mm).numpy().reshape(*SHAPE, 3)
    return x, t, d, ugrid


def test_state_model_is_the_adapters_transform():
    # a curved field, no inter-scan pose: the canonical points are the voxel centres, where state_model's field
    # samples are exact
    ad = nadapter.field_adapter(3, 3.0)(SHAPE, True, False, 3, 0)
    ad.set_field(1, _field(1.2))
    x, t, d, ugrid = _adapter_map(ad, 1)
    assert np.abs(d).max() > 0.3 and ugrid.shape == (*SHAPE, 3)
    assert np.abs(x + d - t).max() < 2e-4
    assert np.abs(_adapter_map(ad, 0)[2]).max() < 1e-9            # the reference state: no field, no pose
    # with an inter-scan pose the canonical points lie between the voxel centres; a linear field has no kinks, so
    # the composition (field in the canonical frame, then the inter-scan pose, then the state's pose) is tested
    ad = nadapter.field_adapter(3, 3.0)(SHAPE, True, False, 3, 0)
    with torch.no_grad():
        ad.theta.copy_(torch.tensor([0.004, -0.003, 0.005]))
        ad.t_mm.copy_(torch.tensor([0.4, -0.3, 0.2]))
    r = np.stack(np.meshgrid(*[(np.arange(n) + 0.5) / n for n in SHAPE], indexing="ij"), axis=-1)
    ad.set_field(1, np.stack([0.8 * r[..., 1] - 0.2, 0.0 * r[..., 0] + 0.3, -0.6 * r[..., 2]], axis=-1))
    x, t, d, _ = _adapter_map(ad, 1)
    err = np.abs(x + d - t)
    assert np.abs(d).max() > 0.3 and err.max() < 0.03 and err.mean() < 2e-3, (err.max(), err.mean())
    x0, t0, d0, _ = _adapter_map(ad, 0)
    assert np.abs(d0).max() < 1e-9 and np.abs(t0 - x0).max() < 2e-4   # the reference state shows the point at x


def test_image_render_is_validated_and_configured():
    base = dict(exp="e", arm="Oi", cond="DNc", order="il", af="af12", seed=42, channel="contrast", out_dir="o",
                schedule_path="s", truth_path="t", brain_path="b", reg=dict(), native_shift_mm=[0, 0, 0],
                m1=dict(reg_path="r", align=None),
                m2=dict(mode="truth", z0=6.0, z1=12.0, cap=0.25, warmup=600, every=100, n_shells=24, stat="median"),
                m3=dict(mode="truth", at=1000, min_frac=0.1, cp_t=8.0, max_states=3, init="reg", stat="shift",
                        lrs=dict(seg_theta=0.0005, seg_t=0.01)),
                m4=dict(mode="truth", grid=5, u_max_mm=3.0, lr=0.02, freeze=300, l2=0.0, smooth=0.001, render="image"))
    npatch.validate(base)
    assert npatch.image_render(base["m4"]) and not npatch.image_render(dict(base["m4"], render="centres"))
    assert not npatch.image_render(None)
    with pytest.raises(AssertionError):
        npatch.validate(dict(base, m4=dict(base["m4"], render="else")))
    learn = dict(base, m3=dict(base["m3"], mode="detect"), m2=dict(base["m2"], mode="adaptive"))
    with pytest.raises(AssertionError):
        npatch.validate(dict(learn, m4=dict(base["m4"], mode="learn")))
    assert ncommon.ARMS3["Oi"]["m4_render"] == "image" and "m4_render" not in ncommon.ARMS3["On"]
    assert {k: v for k, v in ncommon.ARMS3["Oi"].items() if k != "m4_render"} == ncommon.ARMS3["On"]
    assert all("Oi" not in [a for _, _, a in rows] for rows in ncommon.MATRIX3.values())


def test_the_image_render_reaches_the_loss_through_the_reference_render():
    """The factory's hook: the state's image is the warp of the volume handed to the loss, with its graph."""
    m4 = dict(mode="truth", grid=5, u_max_mm=3.0, lr=0.02, freeze=300, l2=0.0, smooth=0.001, render="image")
    seen = {}

    def fake_make(orig, tag, fft, render_state=None, on_detect=None):
        def kl(self, vol, csm, ksp_meas, mask, freq_weight, norm=None):
            seen["state"] = render_state(self, 1)
            return (seen["state"].abs() ** 2).sum() + (vol.abs() ** 2).sum()
        return kl

    class Tr:
        pass

    tr = Tr()
    tr._m4_warp = {1: _warp_of(_field())}
    tr._mm, tr.motion = None, None
    x = torch.tensor(_smooth_volume()).requires_grad_(True)
    kloss = npatch.make_kloss_factory(fake_make, m4, "c")(None, "c", None, render_state=None, on_detect=None)
    loss = kloss(tr, x, None, None, None, None)
    loss.backward()
    assert tr._m4_ref is None                                     # the graph is not kept after the loss
    assert torch.allclose(seen["state"], tr._m4_warp[1](x))
    assert float(x.grad.abs().sum()) > 0
