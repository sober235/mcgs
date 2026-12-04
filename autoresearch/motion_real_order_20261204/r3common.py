"""Non-rigid part of the real-order check: the third version's tools (nsim, nreg, nrun, neval) on this study's server
root with the acquisition order "rl" (rorder.py). Import FIRST, before any of those tools.

ncommon (third version) points the second version at the third version's root; this module then points both at this
study's root. Neither version's files are changed. Conditions, arms and frozen settings are the third version's."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E3 = HERE.parent / "motion_nonrigid_20261125"
for _p in (E3, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _m in ("msim", "reg", "mrun", "mpatch", "mevaluate", "nsim", "nrun", "neval", "r2common"):
    assert _m not in sys.modules, f"import r3common before {_m}"

import ncommon  # noqa: E402  (third version: rebinds the second version to its root)
import rorder  # noqa: E402

rorder.install()
c2 = ncommon.c2
ROOT4 = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_motion_real_order_20261204")
MATRIX_R3 = [("rl", "Nc", "B0"), ("rl", "Nc", "N4")]
V3_ROOT = ncommon.ROOT3                             # the third version's root (read-only)

if "rl" not in c2.ORDERS:
    c2.ORDERS = (*c2.ORDERS, "rl")
c2.ORDER_NAME["rl"] = "real"
c2.ROOT2 = ROOT4
c2.TR2 = ROOT4 / "trainer"
c2.RES2 = c2.TR2 / "results_arc"
c2.DATA2 = ROOT4 / "data"
c2.CFG2 = ROOT4 / "configs"
c2.REG2 = ROOT4 / "reg"
c2.LEDGER2 = ROOT4 / "ledger.jsonl"
ncommon.ROOT3 = ROOT4
ncommon.DATA3 = ROOT4 / "data"
ncommon.PROBE3 = ROOT4 / "probe"
c2.MATRIX2.clear()
c2.MATRIX2["real"] = list(MATRIX_R3)
c2.FORMAL[:] = list(MATRIX_R3)
ncommon.MATRIX3.clear()
ncommon.MATRIX3["real"] = list(MATRIX_R3)
