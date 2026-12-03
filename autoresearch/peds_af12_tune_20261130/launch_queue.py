#!/usr/bin/env python3
"""launch_queue.py -- runs on this Mac. Starts the queued candidates of the pediatric tuning loop on amax cards as
soon as cards are available under the workspace GPU rules, then waits for the launched jobs and prints their results.

Rules applied before EACH launch (workspace CLAUDE.md, GPU section):
  * available = no compute process of anyone on the card, at two checks about 76 s apart, right before the launch;
    a card with any other user's / project's process is never used (no sharing is attempted here at all);
  * project cap: distinct cards carrying an mcgs job (running / queued gpu.py jobs of this workspace, plus any
    process whose command line or working directory is an mcgs one) stay <= CAP including the new card;
  * at most MAXMINE jobs of this loop at once; launch only through gpu.py run --gpu ID with an explicit ID;
  * the GPU section of the workspace CLAUDE.md must still be the text that was read when the queue was started
    (--rules_sha); if it changed, nothing more is launched (the rules are to be re-read by a person / session).
A job that fails with a CUDA out-of-memory error (another process took the card between the check and the start) is
queued again once, under the name + "r". No server clock value is read or printed (gpu.py output is filtered to the
job id; job.json is read for its state and exit code only). Times printed are this Mac's clock.

  /usr/bin/python3 autoresearch/peds_af12_tune_20261130/launch_queue.py QUEUE.json --rules_sha SHA [--cap 5] [--maxmine 3]
  /usr/bin/python3 autoresearch/peds_af12_tune_20261130/launch_queue.py --print_rules_sha
Queue entries: {"name", "change", "hyp", optional "extra": [further driver args, e.g. "--seed", "7"]}.
Touch the file STOP next to the queue file to end the loop before the next launch. Exit code 0 = all launched jobs
ended; 4 = stopped (STOP file or changed rules) with queue entries left.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

MCGS = Path(__file__).resolve().parents[2]
RULES = MCGS.parent / "CLAUDE.md"
SSH = ["ssh", "-p", "2222", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=60", "alias"]
GPU = ["/usr/bin/python3", str(MCGS.parent / "gpu-tools/gpu.py")]
DRIVER = "autoresearch/peds_af12_tune_20261130/tune_peds.py"
JOBS = "/home/congcongliu/.cache/mcgs-vscode/jobs"
ARC = "/data0/congcong/code/GS/mcgs_peds_wt/results_arc"
MCGS_RE = re.compile(r"mcgs-vscode|codex_artifacts/mcgs_|/code/GS/mcgs")
FINAL = ("completed", "failed", "ended", "cancelled", "lost")
PROBE = ("nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader; echo SEPARATOR; "
         "nvidia-smi --query-compute-apps=pid,gpu_bus_id --format=csv,noheader; echo SEPARATOR; "
         "for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u); do "
         "echo \"$p $(readlink /proc/$p/cwd 2>/dev/null) $(tr '\\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-300)\"; done")


def rules_sha():
    s = RULES.read_text()
    i = s.index("## GPU use")
    j = s.find("\n## ", i + 5)
    return hashlib.sha256(s[i:j if j > 0 else None].encode()).hexdigest()[:16]


ap = argparse.ArgumentParser()
ap.add_argument("queue", nargs="?")
ap.add_argument("--rules_sha")
ap.add_argument("--print_rules_sha", action="store_true")
ap.add_argument("--cap", type=int, default=5)
ap.add_argument("--maxmine", type=int, default=3)
ap.add_argument("--cards", default="0,1,2,3,4,5,6,7")
a = ap.parse_args()
if a.print_rules_sha:
    print(rules_sha()); sys.exit(0)
assert a.queue and a.rules_sha, "queue file and --rules_sha are required"
qf = Path(a.queue).resolve()
queue = json.load(open(qf))
cards = [int(x) for x in a.cards.split(",")]
now = lambda: time.strftime("%H:%M:%S %Z")
log = lambda *x: print(now(), *x, flush=True)


def ssh(cmd, tries=6):
    for i in range(tries):
        r = subprocess.run(SSH + [cmd], capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout
        time.sleep(60)
    raise RuntimeError(f"ssh failed: {r.stderr[-300:]}")


def probe():
    """{card: (n_processes, n_mcgs_processes)}"""
    idx, apps, procs = ssh(PROBE).split("SEPARATOR\n")
    bus = {l.split(",")[1].strip(): int(l.split(",")[0]) for l in idx.strip().splitlines()}
    mc = {}
    for l in procs.strip().splitlines():
        p = l.split(" ", 1)
        mc[p[0]] = bool(MCGS_RE.search(p[1] if len(p) > 1 else ""))
    out = {c: [0, 0] for c in bus.values()}
    for l in apps.strip().splitlines():
        pid, b = [x.strip() for x in l.split(",")]
        out[bus[b]][0] += 1
        out[bus[b]][1] += mc.get(pid, False)
    return out


def workspace_jobs():
    r = subprocess.run(GPU + ["jobs"], capture_output=True, text=True, cwd=MCGS)
    d = json.loads(r.stdout)
    d = d if isinstance(d, list) else d.get("jobs", [])
    return [(j.get("id"), j.get("state"), str(j.get("devices", ""))) for j in d]


def job_state(jid):
    s = ssh(f"grep -o -E '\"(state|exit_code)\": [^,]*' {JOBS}/{jid}/job.json")
    st = re.search(r'"state": "(\w+)"', s)
    return st.group(1) if st else "?"


def oom(name):
    return ssh(f"cat {ARC}/p6_{name}.log {ARC}/p6_{name}_seed*.log 2>/dev/null | grep -c OutOfMemoryError; true").strip() not in ("", "0")


launched, done, retried, stopped = [], set(), set(), False   # launched: (job id, candidate, card)
while True:
    for jid, c, g in launched:
        if jid in done:
            continue
        st = job_state(jid)
        if st in FINAL:
            done.add(jid)
            log(f"ENDED {c['name']} (card {g}): {st}")
            if st != "completed" and c["name"] not in retried and oom(c["name"]):
                retried.add(c["name"])
                queue.append(dict(c, name=c["name"] + "r"))
                log(f"{c['name']} failed with CUDA out of memory: queued again as {c['name']}r")
    running = [j for j in launched if j[0] not in done]
    if not queue or stopped:
        if not running:
            break
        time.sleep(300); continue
    if (qf.parent / "STOP").exists():
        log("STOP file found: no further launches"); stopped = True; continue
    if rules_sha() != a.rules_sha:
        log("the GPU section of the workspace CLAUDE.md changed since the queue was started: no further launches"); stopped = True; continue
    if len(running) >= a.maxmine:
        time.sleep(300); continue
    A = probe()
    if not [c for c in cards if A.get(c, [1])[0] == 0]:
        time.sleep(300); continue
    time.sleep(76)
    B = probe()
    free = [c for c in cards if A.get(c, [1])[0] == 0 and B.get(c, [1])[0] == 0]
    proj = {c for c, (n, m) in B.items() if m > 0}
    for jid, st, dev in workspace_jobs():
        if st in ("running", "queued"):
            proj |= {int(x) for x in re.findall(r"\d", dev)}
    if not free:
        time.sleep(300); continue
    g = free[0]
    if len(proj | {g}) > a.cap:
        log(f"card {g} available but the project would hold {len(proj | {g})} > {a.cap} cards: waiting"); time.sleep(300); continue
    c = queue[0]
    r = subprocess.run(GPU + ["run", "--gpu", str(g), "--", "@python", DRIVER, "--name", c["name"],
                              f"--change={c['change']}", f"--hyp={c['hyp']}", *c.get("extra", [])],
                       capture_output=True, text=True, cwd=MCGS)
    m = re.search(r'"id": "([^"]+)"', r.stdout)
    if not m:
        log(f"launch of {c['name']} on card {g} gave no job id; output tail: {r.stdout[-300:]} {r.stderr[-300:]}"); time.sleep(300); continue
    launched.append((m.group(1), c, g))
    log(f"LAUNCHED {c['name']} on card {g}: {m.group(1)} (checks: empty at both; project cards incl. this {len(proj | {g})})")
    queue.pop(0)
    json.dump(queue, open(qf, "w"), indent=1)

log("all launched jobs ended" + (f"; STOPPED with {len(queue)} queued entries left" if queue else ""))
for jid, c, g in launched:
    st = ssh(f"grep -o -E '\"(state|exit_code)\": [^,]*' {JOBS}/{jid}/job.json | tr '\\n' ' '; echo; "
             f"grep -E '^\\{{\"exp\"|RUN_DONE|Error|assert' {JOBS}/{jid}/output.log | cut -c1-700")
    print(f"=== {c['name']} card {g} {jid}\n{st}", flush=True)
sys.exit(4 if queue else 0)
