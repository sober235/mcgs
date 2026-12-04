#!/usr/bin/env python3
"""Run a third-version tool on this study's root and order rl (r3common.py).

    r3.py nsim --cond Nc --order rl          r3.py nreg --order rl --conds Nc
    r3.py nrun --af af12 --order rl --cond Nc --arm N4 --gpu N --settings ../motion_nonrigid_20261125/settings_frozen.json
    r3.py nrun --dry --all
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r3common  # noqa: E402

TOOLS = ("nsim", "nreg", "nrun", "neval")
assert len(sys.argv) > 1 and sys.argv[1] in TOOLS, f"first argument: one of {TOOLS}"
tool = sys.argv[1]
sys.argv = [str(r3common.E3 / f"{tool}.py"), *sys.argv[2:]]
runpy.run_path(sys.argv[0], run_name="__main__")
