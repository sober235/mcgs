"""Rigid part of the real-order check: the second version's tools (msim, reg, mrun, mevaluate) on this study's server
root with the acquisition order "rl" (= schedule order "real", rorder.py). Import FIRST, before any of those tools.

The second version's files are not changed: its tables and paths are rebound here, the same way the third version's
ncommon.py does it. Conditions, arms and frozen settings are the second version's (settings_frozen.json there)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E2 = HERE.parent / "motion_mild_adjust_20261121"
for _p in (E2, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
for _m in ("msim", "reg", "mrun", "mpatch", "mevaluate", "ncommon"):
    assert _m not in sys.modules, f"import r2common before {_m}"

import mcommon as c2  # noqa: E402  (second version; puts the first version on the path too)
import rorder  # noqa: E402

rorder.install()
ROOT4 = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_motion_real_order_20261204")
# rows of this study (plan: PLAN.md); the no-motion level is the second version's il:C0:B0 (order-independent)
MATRIX_R2 = [("rl", "C0", "B123"), ("rl", "Ta", "B0"), ("rl", "Ta", "B123"),
             ("rl", "Tc", "B0"), ("rl", "Tc", "B123"), ("rl", "Tc", "Op")]
V2_ROOT = c2.ROOT2                                   # the second version's root (read-only: il:C0:B0)


def point_at_root4(c):
    """Rebind a second-version constants module (mcommon) to this study's order list and server root."""
    if "rl" not in c.ORDERS:
        c.ORDERS = (*c.ORDERS, "rl")
    c.ORDER_NAME["rl"] = "real"
    c.ROOT2 = ROOT4
    c.TR2 = ROOT4 / "trainer"
    c.RES2 = c.TR2 / "results_arc"
    c.DATA2 = ROOT4 / "data"
    c.CFG2 = ROOT4 / "configs"
    c.REG2 = ROOT4 / "reg"
    c.LEDGER2 = ROOT4 / "ledger.jsonl"


point_at_root4(c2)
c2.MATRIX2.clear()
c2.MATRIX2["real"] = list(MATRIX_R2)
c2.FORMAL[:] = list(MATRIX_R2)
