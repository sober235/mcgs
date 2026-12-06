#!/usr/bin/env python3
"""Trainer-side entry of the part-3 arms (PLAN_C.md): the second version's runtime patch (mpatch.py, unchanged) with
rdetect's rim handling (m2.rim) and rhold's two modes (m2 "hold": weights from a file; m3 "given": states and poses
from a file). Same usage as mpatch.py:

    rpatch_c.py --motion FILE -- <cycle.py arguments>          (cwd = the trainer copy)

r2c.py puts this file in place of mpatch.py for the arms Hs and Hr. No clock value is printed or stored.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E2 = HERE.parent / "motion_mild_adjust_20261121"
for _p in (HERE, E2):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mpatch  # noqa: E402  (second version; imports mcommon, which puts the first version on the path)
import rdetect  # noqa: E402
import rhold  # noqa: E402

rdetect.install(mpatch)
rhold.install(mpatch)

if __name__ == "__main__":
    mpatch.main()
