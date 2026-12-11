#!/usr/bin/env python3
"""stop_own.py -- (CPU) end this study's OWN run_vwi.py processes now, with all their descendants.

gpu.py has no stop command. Roots = processes of this user whose command line contains every --expect text (e.g.
run_vwi.py, --subject V01, 245-404). Their descendant trees are signalled deepest first (SIGTERM, then SIGKILL after
20 s for what is left). Nothing outside these trees is touched; with no matching root nothing is done.
  gpu.py run --cpu -- @python autoresearch/vwi3t_prepost_20261209/stop_own.py --expect vwi3t_prepost_20261209/run_vwi.py \
      --expect V01 --expect 245-404
No clock value is read or printed.
"""
import argparse
import os
import signal
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--expect", action="append", required=True)
ap.add_argument("--dry", action="store_true")
a = ap.parse_args()
me = os.getpid()


def info(pid):
    try:
        if os.stat(f"/proc/{pid}").st_uid != os.getuid():
            return None
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace").strip()
        ppid = int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[1])
        return cmd, ppid
    except (OSError, ValueError, IndexError):
        return None


procs = {}
for d in os.listdir("/proc"):
    if d.isdigit() and int(d) != me:
        r = info(int(d))
        if r:
            procs[int(d)] = r
roots = [p for p, (cmd, _) in procs.items() if all(t in cmd for t in a.expect) and "stop_own.py" not in cmd]
roots = [p for p in roots if procs[p][1] not in roots]                    # outermost matching processes only
if not roots:
    sys.exit("no matching process; nothing done")
children = {}
for p, (_, pp) in procs.items():
    children.setdefault(pp, []).append(p)


def tree(p, depth=0):
    out = [(depth, p)]
    for c in children.get(p, []):
        out += tree(c, depth + 1)
    return out


targets = sorted({x for r in roots for x in tree(r)}, key=lambda t: -t[0])
for d, p in targets:
    print(f"{'  ' * d}{p}: {procs[p][0][:200]}", flush=True)
if a.dry:
    sys.exit(0)
for _, p in targets:
    try:
        os.kill(p, signal.SIGTERM)
    except OSError:
        pass
for _ in range(20):
    if all(info(p) is None for _, p in targets):
        break
    time.sleep(1)
left = [p for _, p in targets if info(p) is not None and procs[p][0] == info(p)[0]]
for p in left:
    try:
        os.kill(p, signal.SIGKILL)
    except OSError:
        pass
time.sleep(2)
print(f"signalled {len(targets)} processes in {len(roots)} tree(s); SIGKILL needed for {len(left)}; "
      f"still alive: {[p for _, p in targets if info(p) is not None]}", flush=True)
