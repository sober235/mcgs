#!/usr/bin/env python3
"""Part-3 launcher (PLAN_C.md): the part-2 launcher (r2b.py) with two more arms,

    Hs  the scout: M1 + fixed echo-train weights from a file (the segment the junction rule found is held out from
        the first iteration on); no states
    Hr  the refit: M1 + states and poses from a file (the pose registered against the scout, hold_reg.py), fixed
        from the first iteration on; every weight 1

whose trainer child runs through rpatch_c.py. The file is <root>/given/<experiment>.json; the motion config of
these arms carries its path and an EMPTY truth_path. Every other arm runs exactly as with r2b.py. Usage as mrun.py:

    r2c.py --af af12 --order rl --cond DTc --arm Hs --gpu N --settings ../motion_real_order_20261204/settings_r2b.json
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r2b  # noqa: E402  (first: r2common, then the part-2 arms Ob and Bj)
import r2common  # noqa: E402

import mcommon as c2  # noqa: E402  (the second version's tables, rebound by r2common)

NEW_ARMS = {"Hs": c2._arm(m1=True, m2="hold"),
            "Hr": c2._arm(m1=True, m2="hold", m3="given")}
c2.ARMS2.update(NEW_ARMS)
GIVEN = r2common.ROOT4 / "given"

mrun = r2b.mrun
_command, _motion_config, _run_one = mrun.command, mrun.motion_config, mrun.run_one


def given_path(af, order, cond, arm, seed=42, tag=""):
    """The file of weights / states / poses of a part-3 run (a smoke run reads the file of the run it rehearses)."""
    return GIVEN / f"{c2.exp_name(af, order, cond, arm, seed, tag)}.json"


def command(af, order, cond, arm, gpu, seed, smoke, tag="", plain=False):
    exp, cmd = _command(af, order, cond, arm, gpu, seed, smoke, tag, plain)
    if arm in NEW_ARMS and not plain:
        i = cmd.index(str(mrun.HERE / "mpatch.py"))
        cmd = [*cmd[:i], str(HERE / "rpatch_c.py"), *cmd[i + 1:]]
    return exp, cmd


def motion_config(af, order, cond, arm, seed, settings, smoke=False, tag=""):
    cfg = _motion_config(af, order, cond, arm, seed, settings, smoke=smoke, tag=tag)
    if arm in NEW_ARMS:
        cfg["given_path"] = str(given_path(af, order, cond, arm, seed, tag))
        cfg["truth_path"] = ""                    # the trainer process of these arms cannot read the motion truth
    return cfg


def run_one(af, order, cond, arm, gpu, seed, smoke, settings, tag="", plain=False):
    if arm in NEW_ARMS and not plain:
        p = given_path(af, order, cond, arm, seed, tag)
        assert p.exists(), f"missing given file: {p} (hold_prep.py for Hs, hold_reg.py for Hr)"
    return _run_one(af, order, cond, arm, gpu, seed, smoke, settings, tag, plain=plain)


mrun.command, mrun.motion_config, mrun.run_one = command, motion_config, run_one

if __name__ == "__main__":
    mrun.main()
