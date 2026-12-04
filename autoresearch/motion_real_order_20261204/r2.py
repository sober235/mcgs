#!/usr/bin/env python3
"""Run a second-version tool on this study's root and order rl (r2common.py).

    r2.py msim --cond Tc --order rl          r2.py reg --order rl --conds Ta Tc
    r2.py mrun --af af12 --order rl --cond Tc --arm B123 --gpu N --settings settings_frozen.json
    r2.py mrun --dry --all
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2common  # noqa: E402

TOOLS = ("msim", "reg", "mrun", "mevaluate")
assert len(sys.argv) > 1 and sys.argv[1] in TOOLS, f"first argument: one of {TOOLS}"
tool = sys.argv[1]
sys.argv = [str(r2common.E2 / f"{tool}.py"), *sys.argv[2:]]
runpy.run_path(sys.argv[0], run_name="__main__")
