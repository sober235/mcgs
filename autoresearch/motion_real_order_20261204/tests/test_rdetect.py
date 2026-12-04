"""rdetect.py (part 2: junction rule, rim trains, the two new M3 modes) and the launcher r2b.py. CPU only.

The MMState tests drive the second version's per-train state with synthetic residual-energy maps on the real
order's schedule: the rim trains raised (as the trained models show) must not be down-weighted, a raised pair of
neighbouring trains must open a state at the right train, a raised short block must become an excursion."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import rorder

R = Path(__file__).resolve().parents[1]
E2 = R.parent / "motion_mild_adjust_20261121"
if str(E2) not in sys.path:
    sys.path.insert(0, str(E2))

import rdetect  # noqa: E402

N = 112
RIM_EXPECTED = [0, 1, 2, 3, 107, 108, 109, 110, 111]       # part 1, eval/rim_check.json


def real_schedule():
    y, z, _, _ = rorder.real_positions()
    s = np.zeros((256, 176), bool)
    s[y, z] = True
    return rorder.build_real(s, k_seg=8)


def z_with(peaks, n=N, base=0.0):
    z = np.full(n, base)
    for j, v in peaks.items():
        z[j] = v
    return z


NO_RIM = np.zeros(N, bool)


def test_rim_trains_of_the_real_order():
    s = real_schedule()
    rim = rdetect.rim_trains(s["train_of"], s["n_trains"], 0.95)
    assert np.flatnonzero(rim).tolist() == RIM_EXPECTED
    r = rdetect.train_radius(s["train_of"], s["n_trains"])
    assert abs(r[0] - 0.992) < 1e-3 and abs(r[111] - 0.995) < 1e-3 and r[55] < 0.45


def test_junctions_need_two_neighbours():
    z = z_with({66: 30.0, 67: 20.0, 20: 50.0, 90: 13.0, 92: 13.0})       # lone peaks and a gap do not count
    js, st = rdetect.junctions(z, NO_RIM, 12.0)
    assert js == [67] and st == [20.0]


def test_junctions_skip_the_rim():
    rim = np.zeros(N, bool)
    rim[[110, 111]] = True
    z = z_with({110: 80.0, 111: 90.0, 109: 40.0})
    assert rdetect.junctions(z, rim, 12.0)[0] == []


def test_persistent_shift_opens_one_state():
    out = rdetect.junction_states(z_with({66: 94.0, 67: 111.7}), NO_RIM, 12.0, 12, 3)
    assert out["boundaries"] == [67] and out["excursion"] == [] and not out["degenerate"]


def test_brief_motion_is_an_excursion():
    # part 1, Ta at iteration 1000: 44 / 45 and 49 / 50 high, 46-48 low
    out = rdetect.junction_states(z_with({44: 93.9, 45: 115.6, 46: 4.8, 48: 4.0, 49: 98.0, 50: 86.8}),
                                  NO_RIM, 12.0, 12, 3)
    assert out["junctions"] == [45, 50]
    assert out["excursion"] == [45, 46, 47, 48, 49]
    assert out["boundaries"] == [50]                    # the excursion joins the long segment before it


def test_excursion_at_the_start_joins_the_next_segment():
    out = rdetect.junction_states(z_with({4: 40.0, 5: 40.0}), NO_RIM, 12.0, 12, 3)
    assert out["excursion"] == [0, 1, 2, 3, 4] and out["boundaries"] == []


def test_no_junction_changes_nothing():
    out = rdetect.junction_states(z_with({30: 5.0, 31: 11.9}), NO_RIM, 12.0, 12, 3)
    assert out == dict(junctions=[], kept=[], boundaries=[], excursion=[], degenerate=False)


def test_too_many_states_drop_the_weakest_junction():
    z = z_with({19: 50.0, 20: 50.0, 49: 13.0, 50: 13.0, 79: 40.0, 80: 40.0})
    out = rdetect.junction_states(z, NO_RIM, 12.0, 12, 3)
    assert out["junctions"] == [20, 50, 80] and out["kept"] == [20, 80] and out["boundaries"] == [20, 80]


def test_min_len_is_the_second_versions():
    assert rdetect.min_len_of(dict(min_frac=0.1), 112) == 12


# ------------------------------------------------------------------------------------------- MMState
@pytest.fixture(scope="module")
def mpatch_mod():
    import mpatch
    rdetect.install(mpatch)
    rdetect.install(mpatch)                              # idempotent
    return mpatch


def cfg_of(mode, tmp_path=None, rim=0.95, truth_path="t.json"):
    m2 = dict(mode="adaptive", stat="median", z0=6.0, z1=12.0, cap=0.25, warmup=2, every=1, n_shells=24)
    if rim is not None:
        m2["rim"] = rim
    m3 = dict(mode=mode, at=4, min_frac=0.1, cp_t=8.0, max_states=3, init="zero", zb=12.0,
              lrs=dict(seg_theta=5e-4, seg_t=0.01))
    return dict(exp="t", arm="Bj", cond="Tc", order="rl", af="af12", seed=42, channel="contrast", out_dir=".",
                schedule_path="s.npz", truth_path=truth_path, brain_path="b.npy",
                m1=dict(reg_path="r.json", align=None), m2=m2, m3=m3, reg={}, native_shift_mm=[0, 0, 0])


def energy_map(s, raise_trains=(), factor=30.0, rim_factor=1.6):
    """A smooth residual-energy map that falls with the k-space radius, with chosen trains raised; the rim trains
    raised a little, as the trained models show."""
    n1, n2 = s["train_of"].shape
    ky, kz = np.meshgrid(np.arange(n1) - n1 // 2, np.arange(n2) - n2 // 2, indexing="ij")
    r = np.sqrt((ky / (n1 / 2.0)) ** 2 + (kz / (n2 / 2.0)) ** 2)
    rng = np.random.default_rng(0)
    e = np.exp(-3.0 * r) * rng.lognormal(0.0, 0.05, r.shape)
    rim = rdetect.rim_trains(s["train_of"], s["n_trains"], 0.95)
    e[np.isin(s["train_of"], np.flatnonzero(rim))] *= rim_factor
    for t in raise_trains:
        e[s["train_of"] == t] *= factor
    return e, s["train_of"] >= 0


def run_state(mpatch_mod, mode, raise_trains, truth=None, rim=0.95, iters=8):
    s = real_schedule()
    st = mpatch_mod.MMState(cfg_of(mode, rim=rim), s["train_of"], s["n_trains"], truth, ref_train=s["ref_train"])
    e2d = energy_map(s, raise_trains)
    opened = []
    for _ in range(iters):
        st.step(lambda: e2d)
        if st.detect_due():
            opened = st.detect(lambda: e2d)
    return st, opened


def test_validate_accepts_the_new_modes(mpatch_mod):
    for mode in rdetect.NEW_MODES:
        mpatch_mod.validate(cfg_of(mode))
    with pytest.raises(AssertionError):
        mpatch_mod.validate(cfg_of("junction", rim=None))          # the part-2 arms need m2.rim
    c = cfg_of("junction")
    del c["m3"]["zb"]
    with pytest.raises(AssertionError):
        mpatch_mod.validate(c)


def test_rim_trains_are_not_down_weighted(mpatch_mod):
    st, opened = run_state(mpatch_mod, "junction", raise_trains=())
    assert opened == [] and st.n_states == 1
    assert (st.z[st.rim] == 0).all() and (st.w == 1).all()
    assert st.junction_rec["junctions"] == [] and st.boundaries == []


def test_without_rim_key_the_rim_is_down_weighted(mpatch_mod):
    # the same map with the second version's statistic (no m2.rim): the raised rim trains stand out
    s = real_schedule()
    c = cfg_of("detect", rim=None)
    st = mpatch_mod.MMState(c, s["train_of"], s["n_trains"], None, ref_train=s["ref_train"])
    e2d = energy_map(s)
    for _ in range(3):
        st.step(lambda: e2d)
    assert st.rim.sum() == 0 and (st.w[RIM_EXPECTED] < 1).any()


def test_junction_opens_a_state_and_restarts_the_weights(mpatch_mod):
    st, opened = run_state(mpatch_mod, "junction", raise_trains=(66, 67))
    assert st.junction_rec["junctions"] == [67] and st.boundaries == [67]
    assert opened == [1] and st.n_states == 2
    assert st.state_of_train[55] == 0 and (st.state_of_train[67:] == 1).all() and (st.state_of_train[:67] == 0).all()
    rec = st.record_m3()
    assert rec["junction"]["boundaries"] == [67] and rec["excursion"] == [] and rec["settings"]["zb"] == 12.0


def test_excursion_stays_at_weight_zero(mpatch_mod):
    st, opened = run_state(mpatch_mod, "junction", raise_trains=(44, 45, 49, 50), iters=10)
    assert st.junction_rec["junctions"] == [45, 50]
    assert np.flatnonzero(st.excursion).tolist() == [45, 46, 47, 48, 49]
    assert (st.w[45:50] == 0).all()
    assert st.boundaries == [50] and st.n_states == 2
    assert st.history[-1]["n_down"] >= 5                     # the history counts the excursion
    assert st.record()["rim"] == RIM_EXPECTED


def test_boundary_mode_uses_only_the_truth_boundaries(mpatch_mod):
    sot = [0] * 67 + [1] * 45
    truth = dict(state_of_train=sot, contaminated=[False] * 112, state_poses=[{}, {}])
    st, opened = run_state(mpatch_mod, "boundary", raise_trains=(), truth=truth)
    assert st.boundaries == [67] and opened == [1] and st.n_states == 2
    assert st.truth_poses is None                            # the truth's poses are not taken
    assert (st.w == 1).all()


def test_second_version_modes_unchanged(mpatch_mod):
    # mode "detect" without m2.rim: no rim, no excursion, the second version's detection path
    st, _ = run_state(mpatch_mod, "detect", raise_trains=(66, 67), rim=None)
    assert st.rim.sum() == 0 and st.excursion.sum() == 0 and st.junction_rec is None


# ------------------------------------------------------------------------------------------- launcher
def test_r2b_routes_only_the_new_arms_to_rpatch():
    code = ("import r2b, json; "
            "print(json.dumps({a: r2b.mrun.command('af12', 'rl', 'Tc', a, '0', 42, False)[1][2] "
            "for a in ('Bj', 'Ob', 'B123', 'B0', 'Op')}))")
    out = subprocess.run([sys.executable, "-c", code], cwd=str(R), capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    entry = json.loads(out.stdout.strip().splitlines()[-1])
    assert entry["Bj"].endswith("motion_real_order_20261204/rpatch.py")
    assert entry["Ob"].endswith("motion_real_order_20261204/rpatch.py")
    for a in ("B123", "B0", "Op"):
        assert entry[a].endswith("motion_mild_adjust_20261121/mpatch.py")
