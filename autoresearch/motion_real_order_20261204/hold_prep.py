#!/usr/bin/env python3
"""Part 3 (PLAN_C.md), step 1: the scout's file of weights from a finished junction run (amax, CPU).

    @python autoresearch/motion_real_order_20261204/hold_prep.py --cond DTc [--from-arm Bj]
    @python autoresearch/motion_real_order_20261204/hold_prep.py --cond DTc --dummy-refit smk

Reads only the detection record of the junction run (<results>/<exp>_mm.json: boundaries, excursion trains) and the
condition's schedule (reference echo train). The motion truth is never opened. Written: <root>/given/<exp of arm
Hs>.json -- weight 0 for every echo train that is not in the reference state (and for the excursion trains), 1 for
the rest. A run without a junction has nothing to hold out: the method leaves MC-GS unchanged there.

--dummy-refit TAG writes a refit file with a MADE-UP pose under that tag (kind "dummy"); it only lets the 30-iteration
smoke run of arm Hr exercise the code before the real registration exists, and enters no result.
No clock value is read, printed or written.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
log = lambda *a: print(*a, flush=True)
DUMMY_POSE = dict(theta_deg=[0.1, -0.2, 0.3], t_mm=[0.2, -0.1, 0.3])       # made up; smoke runs only


def scout_file(mm, n_trains, ref_train, relabel):
    """The scout's given file from a junction run's record (pure). Returns None when no state was opened."""
    m3 = mm.get("m3") or {}
    assert m3.get("mode") == "junction", f"{mm.get('exp')}: not a junction run (m3.mode {m3.get('mode')})"
    assert int(mm["n_trains"]) == int(n_trains)
    b = sorted(int(x) for x in (m3.get("boundaries") or []))
    exc = sorted(int(x) for x in (m3.get("excursion") or []))
    if not b:
        return None
    state = relabel(int(n_trains), b, int(ref_train))
    assert state.tolist() == [int(x) for x in m3["state_of_train"]], "the record's states differ from its boundaries"
    w = (state == 0).astype(np.float64)
    w[exc] = 0.0
    j = m3.get("junction") or {}
    return dict(kind="scout", n_trains=int(n_trains), ref_train=int(ref_train), w=w.tolist(), boundaries=b,
                excursion=exc, held_out=[int(i) for i in np.flatnonzero(w == 0)],
                source=dict(exp=mm["exp"], mode="junction", detected_at=m3.get("detected_at"),
                            junctions=j.get("junctions"), kept=j.get("kept"), zb=(m3.get("settings") or {}).get("zb")))


def refit_file(scout, poses, kind, source):
    """The refit's given file (pure): every weight 1 except the excursion trains, the scout's boundaries, one pose
    per state in the run's numbering (state 0 = reference = identity)."""
    n = int(scout["n_trains"])
    assert len(poses) == len(scout["boundaries"]) + 1
    w = np.ones(n)
    w[[int(i) for i in scout.get("excursion", [])]] = 0.0
    zero = dict(theta_deg=[0.0, 0.0, 0.0], t_mm=[0.0, 0.0, 0.0])
    return dict(kind=kind, n_trains=n, ref_train=int(scout["ref_train"]), w=w.tolist(),
                boundaries=[int(x) for x in scout["boundaries"]], excursion=[int(i) for i in scout.get("excursion", [])],
                poses=[zero] + [dict(theta_deg=[float(v) for v in p["theta_deg"]], t_mm=[float(v) for v in p["t_mm"]])
                                for p in poses[1:]],
                source=source)


def write_once(path, obj):
    """Write the file; an existing file must have the same content (finished steps are not overwritten)."""
    text = json.dumps(obj, indent=1) + "\n"
    path = Path(path)
    if path.exists():
        assert path.read_text() == text, f"{path} exists with different content"
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return True


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    import r2c  # noqa: F401  (r2common first: this study's root; the arms Hs and Hr)
    import mcommon as c2
    import mpatch

    ap = argparse.ArgumentParser()
    ap.add_argument("--af", default="af12")
    ap.add_argument("--order", default="rl")
    ap.add_argument("--cond", required=True)
    ap.add_argument("--from-arm", default="Bj")
    ap.add_argument("--dummy-refit", metavar="TAG", help="write a refit file with a made-up pose under this tag")
    args = ap.parse_args()
    cdir = c2.DATA2 / args.order / args.cond
    with np.load(cdir / "schedule.npz") as s:
        n_trains, ref_train = int(s["n_trains"]), int(s["ref_train"])
    src = c2.RES2 / f"{c2.exp_name(args.af, args.order, args.cond, args.from_arm)}_mm.json"
    g = scout_file(json.loads(src.read_text()), n_trains, ref_train, mpatch.relabel_states)
    if g is None:
        log(f"{src.name}: no junction, nothing to hold out (MC-GS unchanged)")
        return
    g["source"]["mm_sha256"] = sha256(src)
    dst = r2c.given_path(args.af, args.order, args.cond, "Hs")
    new = write_once(dst, g)
    log(f"{'wrote' if new else 'kept'} {dst.name}: boundaries {g['boundaries']}, reference train {ref_train}, "
        f"{len(g['held_out'])} of {n_trains} trains held out ({g['held_out'][0]}..{g['held_out'][-1]}), "
        f"excursion {g['excursion']}; from {g['source']['exp']} (detected at iteration {g['source']['detected_at']})")
    if args.dummy_refit:
        d = refit_file(g, [None] + [DUMMY_POSE] * len(g["boundaries"]), "dummy",
                       dict(note="made-up pose for a smoke run; enters no result"))
        dd = r2c.given_path(args.af, args.order, args.cond, "Hr", tag=args.dummy_refit)
        log(f"{'wrote' if write_once(dd, d) else 'kept'} {dd.name} (dummy pose {DUMMY_POSE})")


if __name__ == "__main__":
    main()
