#!/usr/bin/env python3
"""Part-3 launcher (PLAN_C.md): the part-2 launcher (r2b.py) with two more arms,

    Hs  the scout: M1 + fixed echo-train weights from a file (the segment the junction rule found is held out from
        the first iteration on); no states
    Hr  the refit: M1 + states and poses from a file (the pose registered against the scout, hold_reg.py), fixed
        from the first iteration on; every weight 1

whose trainer child runs through rpatch_c.py. The file is <root>/given/<experiment>.json; the motion config of
these arms carries its path and an EMPTY truth_path. Every other arm runs exactly as with r2b.py. Usage as mrun.py:

    r2c.py --af af12 --order rl --cond DTc --arm Hs --gpu N --settings ../motion_real_order_20261204/settings_r2b.json

--with-smokes TAG (one more option, taken out before mrun parses the rest): before the run that was asked for, the
30-iteration smoke runs of Hs and of Hr (Hr on the made-up pose file of TAG, hold_prep.py --dummy-refit TAG) and the
check of what they saved (hold_prep.check_smoke) run in the same job, on the same card. One claim of a card then
covers the rehearsal and the training; a failed rehearsal ends the job before the training starts.
"""
import json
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


def main():
    tag = None
    if "--with-smokes" in sys.argv:
        i = sys.argv.index("--with-smokes")
        tag = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    if tag is not None:
        import argparse

        import hold_prep
        ap = argparse.ArgumentParser()
        for name in ("--af", "--order", "--cond", "--arm", "--gpu", "--settings"):
            ap.add_argument(name, required=True)
        ap.add_argument("--seed", type=int, default=42)
        a = ap.parse_args()
        n = mrun.run1.ensure_trainer(tr=mrun.TR2, root=mrun.ROOT2, res=mrun.RES2)
        mrun.log(f"trainer copy verified against {c2.c1.SRC_HEAD[:10]}: {n} files; smoke runs first (tag {tag})")
        settings = json.loads((mrun.HERE / a.settings).read_text())
        mrun.run_one(a.af, a.order, a.cond, "Hs", a.gpu, a.seed, True, settings)
        mrun.run_one(a.af, a.order, a.cond, "Hr", a.gpu, a.seed, True, settings, tag)
        hold_prep.check_smoke(c2, sys.modules[__name__], a.af, a.order, a.cond, tag)
    mrun.main()


if __name__ == "__main__":
    main()
