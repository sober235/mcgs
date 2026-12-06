"""Study profiles of the local queue (tools/queue.py): where a study's launcher, server root, local result file and
training code are, and how a row is written. No third-party imports and no gpu.py import, so the tests can load it.

    v1    the first version (motion adapter)          rows af:cond:arm
    mild  the second version (three small adjustments) rows af:order:cond:arm
    real2 / real3  the real-order check (2026-12-04): the second / third version's launcher through
                   motion_real_order_20261204/r2.py / r3.py, rows af:order:cond:arm
    real2b         part 2 of the real-order study (PLAN_B.md): r2b.py (arms Ob, Bj through rpatch.py; the other arms
                   as with r2.py), rows af:order:cond:arm
    real2c         part 3 (PLAN_C.md): r2c.py (arms Hs, Hr through rpatch_c.py; the other arms as with r2b.py),
                   rows af:order:cond:arm
"""
V1 = "autoresearch/motion_adapter_sim_20261113"
MILD = "autoresearch/motion_mild_adjust_20261121"
NR = "autoresearch/motion_nonrigid_20261125"
RO = "autoresearch/motion_real_order_20261204"
BASE = "/data0/congcong/code/GS/3DGS/outputs/codex_artifacts"

STUDIES = {
    "v1": dict(rel=V1, launcher=f"{V1}/run.py", root=f"{BASE}/mcgs_motion_adapter_20261113", prefix="ma", fields=3,
               code=("adapter.py", "common.py", "geom.py", "patch.py", "run.py", "schedule.py", "warp.py")),
    # code paths of the second version are relative to the repository root: its own files and the library it uses
    "mild": dict(rel=MILD, launcher=f"{MILD}/mrun.py", root=f"{BASE}/mcgs_motion_mild_adjust_20261121", prefix="mm",
                 fields=4,
                 code=tuple(f"{MILD}/{f}" for f in ("mcommon.py", "mpatch.py", "mrun.py", "weights.py", "align.py",
                                                    "reg.py", "shiftstat.py"))
                 + tuple(f"{V1}/{f}" for f in ("adapter.py", "common.py", "geom.py", "patch.py", "run.py",
                                               "schedule.py", "warp.py", "probe_reginit.py"))),
}
_RO_ROOT = f"{BASE}/mcgs_motion_real_order_20261204"
_RO_CODE = tuple(f"{RO}/{f}" for f in ("rorder.py", "t2_order_hyw.csv.gz"))
STUDIES["real2"] = dict(rel=RO, launcher=f"{RO}/r2.py", tool="mrun", root=_RO_ROOT, prefix="mm", fields=4,
                        code=STUDIES["mild"]["code"] + _RO_CODE + (f"{RO}/r2.py", f"{RO}/r2common.py"))
STUDIES["real2b"] = dict(rel=RO, launcher=f"{RO}/r2b.py", root=_RO_ROOT, prefix="mm", fields=4,
                         code=STUDIES["real2"]["code"] + tuple(f"{RO}/{f}" for f in ("r2b.py", "rpatch.py", "rdetect.py")))
STUDIES["real2c"] = dict(rel=RO, launcher=f"{RO}/r2c.py", root=_RO_ROOT, prefix="mm", fields=4,
                         code=STUDIES["real2b"]["code"] + tuple(f"{RO}/{f}" for f in ("r2c.py", "rpatch_c.py", "rhold.py")))
STUDIES["real3"] = dict(rel=RO, launcher=f"{RO}/r3.py", tool="nrun", root=_RO_ROOT, prefix="mm", fields=4,
                        code=STUDIES["mild"]["code"] + _RO_CODE + (f"{RO}/r3.py", f"{RO}/r3common.py")
                        + tuple(f"{NR}/{f}" for f in ("ncommon.py", "npatch.py", "nrun.py", "nadapter.py", "nsim.py")))


def parse_row(study, text):
    row = tuple(text.split(":"))
    assert len(row) == STUDIES[study]["fields"], f"{study} rows have {STUDIES[study]['fields']} fields: {text!r}"
    return row


def exp_name(study, row, seed, tag=""):
    return f"{STUDIES[study]['prefix']}_" + "_".join(row) + ("" if seed == 42 else f"_s{seed}") + (f"_{tag}" if tag else "")


def launch_argv(study, row, card, seed, settings, tag):
    if study == "v1":
        af, cond, arm = row
        head = ["--af", af, "--cond", cond, "--arm", arm]
    else:
        af, order, cond, arm = row
        head = ["--af", af, "--order", order, "--cond", cond, "--arm", arm]
    tool = [STUDIES[study]["tool"]] if "tool" in STUDIES[study] else []
    return ["@python", STUDIES[study]["launcher"], *tool, *head, "--gpu", str(card), "--seed", str(seed)] \
        + (["--settings", settings] if settings else []) + (["--tag", tag] if tag else [])
