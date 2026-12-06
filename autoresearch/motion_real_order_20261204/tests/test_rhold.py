"""rhold.py (part 3: weights and states from a file), hold_prep.py / hold_reg.py (pure pieces) and the launcher
r2c.py. CPU only. The poses on the adapter and the full training path are exercised by the GPU smoke runs."""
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

import hold_prep  # noqa: E402
import hold_reg  # noqa: E402
import rdetect  # noqa: E402
import rhold  # noqa: E402

N, REF = 112, 55
POSE = dict(theta_deg=[0.0, -0.7, 0.6], t_mm=[0.2, 0.3, 0.5])
ZERO = dict(theta_deg=[0.0, 0.0, 0.0], t_mm=[0.0, 0.0, 0.0])


def real_schedule():
    y, z, _, _ = rorder.real_positions()
    s = np.zeros((256, 176), bool)
    s[y, z] = True
    return rorder.build_real(s, k_seg=8)


@pytest.fixture(scope="module")
def mpatch_mod():
    import mpatch
    rdetect.install(mpatch)
    rhold.install(mpatch)
    rhold.install(mpatch)                                # idempotent
    return mpatch


def scout_given(held=range(0, 50), boundaries=(50,)):
    w = np.ones(N)
    w[list(held)] = 0.0
    return dict(kind="scout", n_trains=N, ref_train=REF, w=w.tolist(), boundaries=list(boundaries), excursion=[],
                held_out=list(held), source=dict(exp="x"))


def cfg_of(tmp_path, given, m3_mode=None, truth_path=""):
    p = tmp_path / "given.json"
    p.write_text(json.dumps(given))
    m2 = dict(mode="hold", stat="median", z0=6.0, z1=12.0, cap=0.25, warmup=2, every=1, n_shells=24, rim=0.95)
    m3 = None if m3_mode is None else dict(mode=m3_mode, at=4, min_frac=0.1, cp_t=8.0, max_states=3, init="zero",
                                           zb=12.0, lrs=dict(seg_theta=5e-4, seg_t=0.01))
    return dict(exp="t", arm="Hs", cond="DTc", order="rl", af="af12", seed=42, channel="contrast", out_dir=".",
                schedule_path="s.npz", truth_path=truth_path, brain_path="b.npy", given_path=str(p),
                m1=dict(reg_path="r.json", align=None), m2=m2, m3=m3, reg={}, native_shift_mm=[0, 0, 0])


def energy_map(s, raise_trains=(), factor=30.0):
    n1, n2 = s["train_of"].shape
    ky, kz = np.meshgrid(np.arange(n1) - n1 // 2, np.arange(n2) - n2 // 2, indexing="ij")
    r = np.sqrt((ky / (n1 / 2.0)) ** 2 + (kz / (n2 / 2.0)) ** 2)
    e = np.exp(-3.0 * r) * np.random.default_rng(0).lognormal(0.0, 0.05, r.shape)
    for t in raise_trains:
        e[s["train_of"] == t] *= factor
    return e, s["train_of"] >= 0


# ------------------------------------------------------------------------------------------- the file
def test_load_given_checks_the_schedule_and_the_reference(tmp_path):
    p = tmp_path / "g.json"
    p.write_text(json.dumps(scout_given()))
    g, w = rhold.load_given(p, N, REF)
    assert g["kind"] == "scout" and w.sum() == 62 and (w[:50] == 0).all()
    with pytest.raises(AssertionError):
        rhold.load_given(p, N, REF + 1)                  # another schedule
    p.write_text(json.dumps(scout_given(held=range(50, 60))))
    with pytest.raises(AssertionError):
        rhold.load_given(p, N, REF)                      # the reference train is held out
    bad = scout_given()
    bad["w"][3] = 0.5
    p.write_text(json.dumps(bad))
    with pytest.raises(AssertionError):
        rhold.load_given(p, N, REF)                      # weights are 0 or 1


def test_given_poses_need_an_identity_reference():
    assert rhold.given_poses(dict(poses=[ZERO, POSE]), 2) == [ZERO, POSE]
    with pytest.raises(AssertionError):
        rhold.given_poses(dict(poses=[POSE, POSE]), 2)
    with pytest.raises(AssertionError):
        rhold.given_poses(dict(poses=[ZERO]), 2)


def test_rigid_of_is_the_probes_convention():
    import geom
    g = rhold.rigid_of(POSE)
    assert np.allclose(np.rad2deg(geom.axis_angle(g.R)), POSE["theta_deg"], atol=1e-9)
    assert np.allclose(g.t, POSE["t_mm"]) and np.allclose(g.R @ g.R.T, np.eye(3), atol=1e-12)


# ------------------------------------------------------------------------------------------- MMState
def test_validate_needs_the_file_and_no_truth(mpatch_mod, tmp_path):
    mpatch_mod.validate(cfg_of(tmp_path, scout_given()))
    mpatch_mod.validate(cfg_of(tmp_path, dict(scout_given(), poses=[ZERO, POSE]), m3_mode="given"))
    with pytest.raises(AssertionError):
        mpatch_mod.validate(cfg_of(tmp_path, scout_given(), truth_path="t.json"))
    c = cfg_of(tmp_path, scout_given())
    c["given_path"] = ""
    with pytest.raises(AssertionError):
        mpatch_mod.validate(c)
    c = cfg_of(tmp_path, dict(scout_given(), poses=[ZERO, POSE]), m3_mode="given")
    c["m2"]["mode"] = "adaptive"                         # given states come with given weights
    with pytest.raises(AssertionError):
        mpatch_mod.validate(c)


def test_hold_weights_are_fixed_from_the_start(mpatch_mod, tmp_path):
    s = real_schedule()
    st = mpatch_mod.MMState(cfg_of(tmp_path, scout_given()), s["train_of"], s["n_trains"], None, ref_train=s["ref_train"])
    assert st.mode == "hold" and (st.w[:50] == 0).all() and (st.w[50:] == 1).all() and st.n_states == 1
    e2d = energy_map(s, raise_trains=(70, 71))           # a raised pair would be down-weighted by the adaptive mode
    for _ in range(6):
        assert st.step(lambda: e2d) is False
        assert not st.detect_due()
    assert (st.w[:50] == 0).all() and (st.w[50:] == 1).all()
    assert len(st.history) > 0 and st.z[70] > 12                     # the statistic is still recorded
    rec = st.record()
    assert rec["mode"] == "hold" and rec["given"]["kind"] == "scout" and rec["rim"] == [0, 1, 2, 3, 107, 108, 109, 110, 111]


def test_given_states_and_poses(mpatch_mod, tmp_path):
    s = real_schedule()
    g = hold_prep.refit_file(scout_given(), [None, POSE], "refit", dict(scout_exp="x"))
    st = mpatch_mod.MMState(cfg_of(tmp_path, g, m3_mode="given"), s["train_of"], s["n_trains"], None,
                            ref_train=s["ref_train"])
    assert (st.w == 1).all() and st.n_states == 2 and st.boundaries == [50]
    assert (st.state_of_train[:50] == 1).all() and (st.state_of_train[50:] == 0).all()      # reference state = 0
    assert st.given_poses == [ZERO, POSE] and st.truth_poses is None
    e2d = energy_map(s)
    for _ in range(6):
        st.step(lambda: e2d)
        assert not st.detect_due()                       # nothing is detected or re-opened
    rec = st.record_m3(final_poses=[ZERO, POSE])
    assert rec["mode"] == "given" and rec["n"] == 2 and rec["given_poses"] == [ZERO, POSE] and rec["init_poses"] == [ZERO, POSE]
    assert rec["truth_poses"] is None and rec["boundaries"] == [50]


def test_a_truth_is_refused(mpatch_mod, tmp_path):
    s = real_schedule()
    with pytest.raises(AssertionError):
        mpatch_mod.MMState(cfg_of(tmp_path, scout_given()), s["train_of"], s["n_trains"],
                           dict(contaminated=[False] * N), ref_train=s["ref_train"])


def test_part2_modes_unchanged(mpatch_mod):
    import test_rdetect as t2
    st, opened = t2.run_state(mpatch_mod, "junction", raise_trains=(66, 67))
    assert st.boundaries == [67] and opened == [1] and st.given is None


# ------------------------------------------------------------------------------------------- hold_prep / hold_reg
def bj_record(boundaries, excursion=()):
    import mpatch
    state = mpatch.relabel_states(N, list(boundaries), REF) if boundaries else np.zeros(N, dtype=np.int64)
    return dict(exp="mm_af12_rl_DTc_Bj", n_trains=N,
                m3=dict(mode="junction", boundaries=list(boundaries), excursion=list(excursion), detected_at=1000,
                        state_of_train=state.tolist(), settings=dict(zb=12.0),
                        junction=dict(junctions=list(boundaries), kept=list(boundaries))))


def test_scout_file_holds_out_the_other_state():
    import mpatch
    g = hold_prep.scout_file(bj_record([50]), N, REF, mpatch.relabel_states)
    assert g["held_out"] == list(range(50)) and g["boundaries"] == [50] and sum(g["w"]) == 62
    assert g["source"]["detected_at"] == 1000 and g["source"]["junctions"] == [50]
    g = hold_prep.scout_file(bj_record([67]), N, REF, mpatch.relabel_states)
    assert g["held_out"] == list(range(67, 112))
    g = hold_prep.scout_file(bj_record([50], excursion=[80, 81]), N, REF, mpatch.relabel_states)
    assert g["held_out"] == list(range(50)) + [80, 81]
    assert hold_prep.scout_file(bj_record([]), N, REF, mpatch.relabel_states) is None       # no junction: nothing to do
    bad = bj_record([50])
    bad["m3"]["mode"] = "truth"
    with pytest.raises(AssertionError):
        hold_prep.scout_file(bad, N, REF, mpatch.relabel_states)


def test_refit_file_keeps_every_train_and_the_excursion_out():
    g = hold_prep.refit_file(dict(scout_given(), excursion=[80, 81]), [None, POSE], "refit", dict(a=1))
    assert g["poses"] == [ZERO, POSE] and g["boundaries"] == [50] and g["kind"] == "refit"
    w = np.asarray(g["w"])
    assert w.sum() == N - 2 and (w[[80, 81]] == 0).all()
    with pytest.raises(AssertionError):
        hold_prep.refit_file(scout_given(), [None], "refit", {})


def test_write_once(tmp_path):
    p = tmp_path / "a" / "g.json"
    assert hold_prep.write_once(p, dict(a=1)) is True
    assert hold_prep.write_once(p, dict(a=1)) is False
    with pytest.raises(AssertionError):
        hold_prep.write_once(p, dict(a=2))


def test_near_trains():
    w = np.ones(N)
    w[:50] = 0
    st = (w == 0).astype(int)
    assert hold_reg.near_trains(w, st, 1, 3).tolist() == [47, 48, 49]
    assert hold_reg.near_trains(w, st, 1, 1).tolist() == [49]
    w = np.ones(N)
    w[62:68] = 0                                         # a short block: both ends are next to fitted trains
    assert hold_reg.near_trains(w, (w == 0).astype(int), 1, 1).tolist() == [62, 67]
    w = np.ones(110)
    w[66:] = 0                                           # the probe's kz_Tc case
    assert hold_reg.near_trains(w, (w == 0).astype(int), 1, 3).tolist() == [66, 67, 68]
    assert hold_reg.near_trains(w, (w == 0).astype(int), 2, 3).tolist() == []


def test_reading_rule():
    assert hold_reg.reading(0.18, 1.8, 0.13) == "usable"
    assert hold_reg.reading(0.99, 1.8, 0.16) == "not usable"          # half of the uncorrected displacement
    assert hold_reg.reading(0.25, 1.8, 0.22) == "not usable"          # the unmoved control is over its limit
    assert hold_reg.reading(0.40, 1.8, 0.10) == "partial"
    assert hold_reg.reading(0.10, 1.8, None) == "no unmoved control"


# ------------------------------------------------------------------------------------------- launcher
def test_r2c_routes_the_new_arms_and_hides_the_truth():
    code = ("import r2c, json; from pathlib import Path; "
            "s = json.loads(Path('settings_r2b.json').read_text()); "
            "cmd = {a: r2c.mrun.command('af12', 'rl', 'DTc', a, '0', 42, False)[1][2] for a in ('Hs', 'Hr', 'Bj', 'B0', 'Op')}; "
            "cfg = {a: r2c.mrun.motion_config('af12', 'rl', 'DTc', a, 42, s) for a in ('Hs', 'Hr', 'Bj', 'Op')}; "
            "smk = r2c.mrun.motion_config('af12', 'rl', 'DTc', 'Hr', 42, s, smoke=True, tag='smk'); "
            "print(json.dumps(dict(cmd=cmd, cfg=cfg, smk=smk)))")
    out = subprocess.run([sys.executable, "-c", code], cwd=str(R), capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    d = json.loads(out.stdout.strip().splitlines()[-1])
    assert d["cmd"]["Hs"].endswith("motion_real_order_20261204/rpatch_c.py")
    assert d["cmd"]["Hr"].endswith("motion_real_order_20261204/rpatch_c.py")
    assert d["cmd"]["Bj"].endswith("motion_real_order_20261204/rpatch.py")
    assert d["cmd"]["B0"].endswith("motion_mild_adjust_20261121/mpatch.py")
    assert d["cmd"]["Op"].endswith("motion_mild_adjust_20261121/mpatch.py")
    hs, hr = d["cfg"]["Hs"], d["cfg"]["Hr"]
    assert hs["truth_path"] == "" and hr["truth_path"] == ""
    assert hs["given_path"].endswith("/given/mm_af12_rl_DTc_Hs.json") and hr["given_path"].endswith("/given/mm_af12_rl_DTc_Hr.json")
    assert hs["m2"]["mode"] == "hold" and hs["m3"] is None and hs["m1"] is not None and hs["m2"]["rim"] == 0.95
    assert hr["m2"]["mode"] == "hold" and hr["m3"]["mode"] == "given"
    assert d["cfg"]["Bj"]["truth_path"].endswith("motion_truth.json") and "given_path" not in d["cfg"]["Bj"]
    assert d["cfg"]["Op"]["truth_path"].endswith("motion_truth.json")
    assert d["smk"]["given_path"].endswith("/given/mm_af12_rl_DTc_Hr_smk.json") and d["smk"]["exp"] == "smoke_mm_af12_rl_DTc_Hr_smk"
