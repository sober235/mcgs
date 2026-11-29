#!/usr/bin/env python3
"""stop_at_boundary.py -- (CPU) end ONE of this study's own workers at its next job boundary, to hand its card over.

gpu.py has no stop command and a run_af12.py worker starts its next job at once, so a card cannot be freed between
two jobs from outside. This waits until the worker's running job (--child) has exited by itself and then ends the
worker (--worker) before its next poll starts another job. Nothing is cut: the finished job's result file exists and
the other worker skips it; the queue's remaining jobs stay unclaimed.
Safety: both pids must belong to this user and their command lines must contain every --expect text (worker) and
--expect_child text (child); otherwise nothing is touched. Only these two pids (and children the worker may have
started in the last second) are signalled.
  gpu.py run --cpu -- @python autoresearch/ce_prepost_testset_20261124/stop_at_boundary.py --worker PID --child PID \
      --expect run_subject.py --expect 9000103445 --expect=--worker --expect_child recon_zsssdu.py
No clock value is read or printed.
"""
import argparse
import os
import signal
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--worker", type=int, required=True)
ap.add_argument("--child", type=int, required=True)
ap.add_argument("--expect", action="append", default=[])
ap.add_argument("--expect_child", action="append", default=[])
a = ap.parse_args()


def cmdline(pid):
    try:
        if os.stat(f"/proc/{pid}").st_uid != os.getuid():
            return None
        return open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return None


w, c = cmdline(a.worker), cmdline(a.child)
if w is None or any(t not in w for t in a.expect):
    sys.exit(f"worker {a.worker} is not the expected process ({w!r}); nothing done")
if c is None or any(t not in c for t in a.expect_child):
    sys.exit(f"child {a.child} is not the expected process ({c!r}); nothing done")
kids = subprocess.run(["pgrep", "-P", str(a.worker)], capture_output=True, text=True).stdout.split()
if str(a.child) not in kids:
    sys.exit(f"{a.child} is not a child of {a.worker} (children: {kids}); nothing done")
print(f"waiting for the job {a.child} of worker {a.worker} to end by itself", flush=True)
while cmdline(a.child) is not None:
    time.sleep(1)
kids = [int(k) for k in subprocess.run(["pgrep", "-P", str(a.worker)], capture_output=True, text=True).stdout.split()]
if cmdline(a.worker) is None:
    sys.exit("the worker has already ended; nothing done")
os.kill(a.worker, signal.SIGTERM)
for k in kids:                              # a job the worker started within the last second, if any
    try:
        os.kill(k, signal.SIGTERM)
    except OSError:
        pass
time.sleep(5)
print(f"job {a.child} ended by itself; worker {a.worker} ended at the boundary (children signalled: {kids}); "
      f"worker still alive: {cmdline(a.worker) is not None}", flush=True)
