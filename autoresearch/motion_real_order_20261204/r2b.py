#!/usr/bin/env python3
"""Part-2 launcher (PLAN_B.md): the second version's mrun on this study's root (r2common.py) with two new arms,

    Ob  M1 + M2 adaptive (rim trains left out) + states opened at the truth's boundaries, poses learned from zero
    Bj  M1 + M2 adaptive (rim trains left out) + states from the junction rule (rdetect.py), poses learned from zero

whose trainer child runs through rpatch.py instead of the second version's mpatch.py. Every other arm runs exactly as
with r2.py. Usage as mrun.py, e.g.

    r2b.py --af af12 --order rl --cond DTc --arm Bj --gpu N --settings ../motion_real_order_20261204/settings_r2b.json
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r2common  # noqa: E402,F401  (first: this study's root and order rl)

import mcommon as c2  # noqa: E402  (the second version's tables, rebound by r2common)

NEW_ARMS = {"Ob": c2._arm(m1=True, m2="adaptive", m3="boundary"),
            "Bj": c2._arm(m1=True, m2="adaptive", m3="junction")}
c2.ARMS2.update(NEW_ARMS)

import mrun  # noqa: E402  (imported as a module, so that its command() can be replaced before main() runs)

_command = mrun.command


def command(af, order, cond, arm, gpu, seed, smoke, tag="", plain=False):
    exp, cmd = _command(af, order, cond, arm, gpu, seed, smoke, tag, plain)
    if arm in NEW_ARMS and not plain:
        i = cmd.index(str(mrun.HERE / "mpatch.py"))
        cmd = [*cmd[:i], str(HERE / "rpatch.py"), *cmd[i + 1:]]
    return exp, cmd


mrun.command = command

if __name__ == "__main__":
    mrun.main()
