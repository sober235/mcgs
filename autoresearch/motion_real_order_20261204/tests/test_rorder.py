"""rorder.py (the scanner's echo-train order as simulator order "real") and the two wrappers r2.py / r3.py.
The wrappers are run as subprocesses: r2common and r3common rebind the same second-version module differently."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import rorder

R = Path(__file__).resolve().parents[1]


def real_support():
    y, z, _, _ = rorder.real_positions()
    s = np.zeros((256, 176), bool)
    s[y, z] = True
    return s


def ellipse_support(shape=(256, 176)):
    ky, kz = np.meshgrid(np.arange(shape[0]) - shape[0] // 2, np.arange(shape[1]) - shape[1] // 2, indexing="ij")
    return (ky / (shape[0] / 2)) ** 2 + (kz / (shape[1] / 2)) ** 2 <= 1.0


def test_table_facts():
    y, z, t, e = rorder.real_positions()
    assert len(y) == 35014 and len(np.unique(y * 1000 + z)) == 35014
    assert t.min() == 0 and t.max() == 111
    assert z.min() == 0 and z.max() == 175 and y.min() == 9 and y.max() == 255
    assert np.all(np.diff(t) >= 0)                                    # file order = train order


def test_build_real():
    sup = real_support()
    s = rorder.build_real(sup, k_seg=8)
    assert s["n_trains"] == 112
    assert np.array_equal(s["train_of"] >= 0, sup)
    assert s["train_of"][128, 88] == s["ref_train"]
    assert 0.45 < s["train_time_frac"][s["ref_train"]] < 0.55         # centre in the middle of the scan
    assert s["seg_of_train"].max() == 7 and s["seg_of"][128, 88] == s["ref_seg"]
    # trains walk along kz: the mean kz of a train rises with its number
    kz_mean = [np.argwhere(s["train_of"] == j)[:, 1].mean() for j in range(112)]
    assert np.corrcoef(np.arange(112), kz_mean)[0, 1] > 0.99


def test_build_real_refuses_another_support():
    with pytest.raises(AssertionError):
        rorder.build_real(ellipse_support(), k_seg=8)


def test_install_keeps_the_other_orders():
    import schedule
    sup = ellipse_support()
    before = {o: schedule.build(sup, order=o) for o in ("linear", "interleaved")}
    rorder.install()
    rorder.install()                                                  # idempotent
    for o, a in before.items():
        b = schedule.build(sup, order=o)
        assert sorted(a) == sorted(b) and all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a)
    r = schedule.build(real_support(), k_seg=8, etl=320, order="real")
    assert r["n_trains"] == 112


@pytest.mark.parametrize("wrapper,tool,rows", [
    ("r2.py", "mrun", ["mm_af12_rl_C0_B123", "mm_af12_rl_Ta_B0", "mm_af12_rl_Ta_B123", "mm_af12_rl_Tc_B0",
                       "mm_af12_rl_Tc_B123", "mm_af12_rl_Tc_Op"]),
    ("r3.py", "nrun", ["mm_af12_rl_Nc_B0", "mm_af12_rl_Nc_N4"])])
def test_wrapper_dry_run(wrapper, tool, rows):
    p = subprocess.run([sys.executable, str(R / wrapper), tool, "--dry", "--all"], capture_output=True, text=True)
    out = p.stdout + p.stderr
    for r in rows:
        assert r in out, (r, out[-2000:])
    assert "mcgs_motion_real_order_20261204" in out or "dry run: 0 rows" in out
    assert "_il_" not in out and "_kz_" not in out
