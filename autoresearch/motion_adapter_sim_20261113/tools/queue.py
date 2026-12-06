#!/usr/bin/env python3
"""Local queue (this Mac) for the trainings of the motion study.

    tools/queue.py --rows af12:C0:A0 af12:D1:A1 [--settings settings_frozen.json] [--seed 42] [--max-cards 8]
    tools/queue.py --part af12_core --settings settings_frozen.json

Rules it implements (project CLAUDE.md, GPU use):
  - a card is used only if it has no compute process of anyone and no held memory on TWO checks at least 70 s apart,
    the second one right before the launch; one job per card; nothing of anybody else is touched;
  - every launch goes through gpu.py (tools/rrun.py's client, the worktree's private config) with an explicit card;
  - all times are this Mac's clock: start = when the launch was issued, end = when a poll here saw the job finished.
    Nothing about time is read from the server; a finished job contributes its ledger row (no clock fields) only.

--claimer (since 2026-12-05, workspace CLAUDE.md "GPU claimer"): the card is picked, claimed and the job started by
the workspace's shared claimer (gpu-tools/gpu_claim.py through tools/claim_wt.py: its lock and claims file are shared
by all mcgs sessions on this Mac, its rules are the workspace's); this queue then only waits for the job and records
the row. Without --claimer the queue's own checks below are used (they do not see other sessions' claims).
--share-card N: the job goes on ONE named card that carries only mcgs jobs (sharing agreed with its session), and on
no other card, empty or not. The tests are the shared claimer's (its probe, its margin, two checks 75 s apart) and
the claim is written into its claims file under its lock; the shared claimer itself cannot be limited to one card.

State: .claude/gpu/queue_state_<name>.json per queue (running jobs, so a restarted queue re-attaches instead of
launching twice) and .claude/gpu/claims.json shared by all queues (card -> experiment, under a file lock), because a
card still looks empty for a minute after a launch.
Results: experiments.jsonl (one line per finished training: ledger row + local_start_pst, local_end_pst, job, gpu,
code_sha256). A job id embeds the server's clock, so only its random suffix (job) is printed or recorded; the full id
stays in the local state file. The training code is hashed when the queue starts and before every launch; a change stops the queue.
"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import pathlib
import re
import shlex
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve()
E = HERE.parents[1]
WORKTREE = HERE.parents[3]
WORKSPACE = WORKTREE.parents[3]
REL = "autoresearch/motion_adapter_sim_20261113"
ROOT = "/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_motion_adapter_20261113"
CLAIMS = WORKTREE / ".claude/gpu/claims.json"
AVOID = WORKTREE / ".claude/gpu/avoid.json"      # [card, ...] promised to another session; re-read at every check
RESULTS = E / "experiments.jsonl"
CODE = ("adapter.py", "common.py", "geom.py", "patch.py", "run.py", "schedule.py", "warp.py")
SSH = ["ssh", "-p", "2222", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=25", "alias"]
FREE = ('nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits | tr -d " " > /tmp/.maq_g.$$; '
        'nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | tr -d " " > /tmp/.maq_a.$$; '
        'while IFS=, read i u m; do if ! grep -q "$u" /tmp/.maq_a.$$ && [ "$m" -lt 200 ]; then printf "%s " $i; fi; '
        'done < /tmp/.maq_g.$$; rm -f /tmp/.maq_g.$$ /tmp/.maq_a.$$; echo')

sys.path.insert(0, str(HERE.parent))
import queue_study  # noqa: E402  (study profiles; the default profile is the first version)

STUDY = "v1"


def use_study(name):
    """Point the queue at another study's launcher, server root, result file and code (queue_study.STUDIES)."""
    global STUDY, E, REL, ROOT, RESULTS
    p = queue_study.STUDIES[name]
    STUDY, REL, ROOT = name, p["rel"], p["root"]
    E = WORKTREE / REL
    RESULTS = E / "experiments.jsonl"


spec = importlib.util.spec_from_file_location("gpu", WORKSPACE / "gpu-tools/gpu.py")
gpu = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(WORKSPACE / "gpu-tools"))
spec.loader.exec_module(gpu)


def tag(job_id):
    return job_id.rsplit("-", 1)[-1]


def claim(card, exp, cap=0):
    """exp=None releases the card. Returns False if another queue holds it, or (cap > 0) if taking it would put the
    mcgs project over cap cards: the cards with an mcgs process on amax plus the cards claimed by these queues
    (a job just launched is not yet visible on the card), counted under the same lock as the claim."""
    with open(str(CLAIMS) + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        c = json.loads(CLAIMS.read_text()) if CLAIMS.exists() else {}
        if exp is None:
            c.pop(str(card), None)
        elif str(card) in c:
            return False
        elif cap > 0 and (held := mcgs_cards()) is None:
            return False
        elif cap > 0 and len(held | {int(k) for k in c} | {card}) > cap:
            say(f"card {card} free but the project holds {sorted(held | {int(k) for k in c})} (cap {cap}); waiting")
            return False
        else:
            c[str(card)] = exp
        CLAIMS.write_text(json.dumps(c))
        return True


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def say(*a):
    print(time.strftime("%H:%M"), *a, flush=True)


def code_sha(settings):
    h = hashlib.sha256()
    code = queue_study.STUDIES[STUDY]["code"]
    base = E if STUDY == "v1" else WORKTREE                  # v1: names inside its folder; others: repository paths
    for name in code:
        if (base / name).exists():                           # a later task's file may not exist yet
            h.update(name.encode() + b"\0" + (base / name).read_bytes() + b"\0")
    if settings:
        h.update(settings.encode() + b"\0" + (E / settings).read_bytes() + b"\0")
    return h.hexdigest()


def exp_name(*row_seed_tag):
    """exp_name(*row, seed[, tag]) -- the row has 3 fields in the first version, 4 in the second."""
    n = queue_study.STUDIES[STUDY]["fields"]
    row, rest = row_seed_tag[:n], row_seed_tag[n:]
    return queue_study.exp_name(STUDY, row, *rest)


def ssh(cmd, timeout=90):
    return subprocess.run([*SSH, cmd], capture_output=True, text=True, timeout=timeout, check=True).stdout


def free_cards():
    try:
        return {int(x) for x in ssh(FREE).split()}
    except Exception as e:                                   # a failed check frees nothing
        say(f"gpu check failed ({type(e).__name__})")
        return set()


# cards that carry a compute process of the mcgs project (any session): its working directory or command line is
# under codex_artifacts/mcgs_ or mcgs-vscode; processes of other users cannot be read and count as not mcgs
MCGS = ('nvidia-smi --query-gpu=index,uuid --format=csv,noheader | tr -d " " > /tmp/.maq_u.$$; '
        'nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | tr -d " " | '
        'while IFS=, read u p; do c="$(readlink /proc/$p/cwd 2>/dev/null) $(tr "\\0" " " < /proc/$p/cmdline 2>/dev/null)"; '
        'case "$c" in *codex_artifacts/mcgs_*|*mcgs-vscode*) grep "$u" /tmp/.maq_u.$$ | cut -d, -f1;; esac; done | '
        'sort -u | tr "\\n" " "; rm -f /tmp/.maq_u.$$; echo')


# cards every compute process of which belongs to the mcgs project and whose free memory is at least {need} MiB
SHARE = ('nvidia-smi --query-gpu=index,uuid,memory.used,memory.total --format=csv,noheader,nounits | tr -d " " > /tmp/.maq_s.$$; '
         'nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | tr -d " " > /tmp/.maq_p.$$; '
         'while IFS=, read i u m t; do n=0; bad=0; while IFS=, read pu p; do [ "$pu" = "$u" ] || continue; n=$((n+1)); '
         'c="$(readlink /proc/$p/cwd 2>/dev/null) $(tr "\\0" " " < /proc/$p/cmdline 2>/dev/null)"; '
         'case "$c" in *codex_artifacts/mcgs_*|*mcgs-vscode*) ;; *) bad=1;; esac; done < /tmp/.maq_p.$$; '
         'if [ $n -gt 0 ] && [ $bad -eq 0 ] && [ $((t-m)) -ge {need} ]; then printf "%s " $i; fi; done < /tmp/.maq_s.$$; '
         'rm -f /tmp/.maq_s.$$ /tmp/.maq_p.$$; echo')


def share_cards(need_mb):
    """Cards an mcgs job may share now (all processes mcgs, free memory >= need_mb); empty set if the check failed."""
    try:
        return {int(x) for x in ssh(SHARE.replace("{need}", str(int(need_mb)))).split()}
    except Exception as e:
        say(f"share check failed ({type(e).__name__})")
        return set()


def mcgs_cards():
    """Cards held by the mcgs project now (None if the check failed: then nothing is launched)."""
    try:
        return {int(x) for x in ssh(MCGS).split()}
    except Exception as e:
        say(f"project card check failed ({type(e).__name__})")
        return None


CLAIM_WT = HERE.parent / "claim_wt.py"
PAT_PICK = re.compile(r"(EMPTY|HELD|SHARE|SHARING mcgs) card (\d+) confirmed twice")
PAT_JOB = re.compile(r"LAUNCHED on card (\d+): job j-\S*-([0-9a-f]+)\s*$")


def claimer_launch(argv, label, mem_mib, share):
    """One job through the workspace's shared claimer (see the module text). Blocks until a card may be used under
    the workspace rules and the job has been started. argv carries "{gpu}" where the physical card number goes.
    Returns (card, job suffix, local time of the launch, shared) or None when the claimer could not start the job."""
    cmd = ["/usr/bin/python3", "-u", str(CLAIM_WT), "run", "--mem-mib", str(int(mem_mib)), "--label", label,
           *(["--allow-share"] if share else []), "--", *argv]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    card = suffix = start = None
    shared = False
    for line in p.stdout:
        line = line.rstrip()
        print("  [claimer]", line, flush=True)
        m = PAT_PICK.search(line)
        if m:
            card, shared, start = int(m.group(2)), m.group(1).startswith("SHAR"), now()
        m = PAT_JOB.search(line)
        if m:
            card, suffix = int(m.group(1)), m.group(2)
    rc = p.wait()
    return (card, suffix, start, shared) if (rc == 0 and suffix is not None) else None


def share_ok(c, need):
    """One card of the shared claimer's probe: may a further mcgs job of `need` MiB (margin included) go on it by
    sharing? Only when a real mcgs job is on it (the project's placeholder, tools/gpu_hold.py, alone is not a job: a
    card that carries only the placeholder is a free card of the project and goes to whoever has waited longest),
    every compute process on it is an mcgs process, and the free memory covers the need."""
    return c["n"] > c.get("hold", 0) and c["mcgs"] == c["n"] and c["free"] >= need


def share_blocked(claims, card):
    """A fresh claim of a job on this card (any session, any kind) blocks sharing: that job's process is not on the
    card yet, so the free memory does not show it. The hold loop's own claim (label "hold") is not a job."""
    return any(c["card"] == card and c.get("label") != "hold" for c in claims)


def share_launch(client, card, argv, label, mem_mib, poll=30):
    """One job on ONE named card that carries only mcgs jobs (see the module text). Blocks until the card passes:
    every compute process on it is an mcgs process and its free memory is at least mem_mib + the shared claimer's
    margin, at two checks 75 s apart, and nobody else has a fresh sharing claim on it. Returns (card, job suffix,
    local time of the launch, True, full job id, job folders already on the card)."""
    import claim_wt
    gc = claim_wt.gc
    need = int(mem_mib) + gc.SHARE_MARGIN_MIB
    ok = lambda x: share_ok(x[card], need)
    said = None
    while True:
        try:
            a = gc.probe()
            if not ok(a):
                msg = (f"card {card}: processes {a[card]['n']} (mcgs {a[card]['mcgs']}, placeholder "
                       f"{a[card].get('hold', 0)}), free {a[card]['free']} MiB; sharing needs an mcgs job on the "
                       f"card, only mcgs processes and >= {need} MiB")
                if msg != said:
                    say(msg)
                    said = msg
                time.sleep(poll)
                continue
            time.sleep(gc.CONFIRM_S)
            b = gc.probe()

            def claim():
                claims = gc.read_claims()
                if not ok(b) or share_blocked(claims, card):
                    return False
                claims.append(dict(card=card, label=label, t=time.time(), kind="share"))
                gc.write_claims(claims)
                return True
            if not gc.locked(claim):
                say(f"card {card}: not shareable at the second check; waiting again")
                time.sleep(poll)
                continue
        except (RuntimeError, subprocess.TimeoutExpired, ValueError, KeyError) as e:
            say(f"share check failed ({type(e).__name__}); retrying")
            time.sleep(poll)
            continue
        start = now()
        say(f"card {card}: only mcgs processes (placeholder {a[card].get('hold', 0)} / {b[card].get('hold', 0)}) and "
            f"free {a[card]['free']} / {b[card]['free']} MiB at two checks {gc.CONFIRM_S} s apart (need {need}); "
            f"launching")
        job = client.run([x.replace("{gpu}", str(card)) for x in argv], cpu=False, gpu_ids=[card])
        return card, tag(job["id"]), start, True, job["id"], sorted(b[card]["dirs"])


def find_job(client, suffix):
    """Full id of the job with this random suffix (only the id field of the job records is read)."""
    d = client.rpc("jobs")
    d = d if isinstance(d, list) else d.get("jobs", [])
    ids = [j["id"] for j in d if str(j.get("id", "")).endswith("-" + suffix)]
    assert len(ids) == 1, f"job with suffix {suffix}: {len(ids)} matches"
    return ids[0]


def job_state(client, job_id):
    """(state, exit_code) of a job; only these two fields of the job record are read."""
    j = client.rpc("job", job_id=job_id)
    return j["state"], j.get("exit_code")


def ledger_row(exp):
    out = ssh(f"grep -F '\"exp\": \"{exp}\"' {ROOT}/ledger.jsonl | tail -1")
    return json.loads(out) if out.strip() else None


def log_tail(client, job_id, n=25):
    import base64
    r = client.rpc("logs", job_id=job_id, offset=0)
    text = base64.b64decode(r["data"]).decode("utf-8", "replace")
    return "\n".join(text.splitlines()[-n:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="v1", choices=sorted(queue_study.STUDIES))
    ap.add_argument("--rows", nargs="*", default=[], help="af:cond:arm (v1) or af:order:cond:arm (mild)")
    ap.add_argument("--part", help="a key of common.MATRIX (af12_core, af12_rest, af16, dev)")
    ap.add_argument("--settings")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="", help="development round (run.py --tag)")
    ap.add_argument("--max-cards", type=int, default=8)
    ap.add_argument("--poll", type=int, default=75)
    ap.add_argument("--share-need-mb", type=int, default=0,
                    help="if > 0: when no card is free, also use a card whose processes are all mcgs jobs and whose "
                         "free memory is at least this many MiB (two checks >= 70 s apart); free cards come first")
    ap.add_argument("--project-cap", type=int, default=0,
                    help="if > 0: launch only while the mcgs project (all sessions) holds fewer cards than this")
    ap.add_argument("--name", help="queue name (state file); default: tag, part or 'main'")
    ap.add_argument("--claimer", action="store_true",
                    help="pick, claim and start through the workspace's shared claimer (gpu-tools/gpu_claim.py)")
    ap.add_argument("--claimer-share", action="store_true",
                    help="with --claimer: also let it share an mcgs-only card (its --allow-share); off by default, "
                         "because the shared claimer cannot be told to keep off one session's card")
    ap.add_argument("--mem-mib", type=int, default=50000, help="with --claimer: peak memory of one job (sharing only)")
    ap.add_argument("--share-card", type=int, default=None,
                    help="with --claimer: start on this one mcgs-only card (sharing agreed with its session) and on "
                         "no other card")
    ap.add_argument("--launch-extra", default="", help="further launcher arguments (one string, split like a shell)")
    ap.add_argument("--smoke", action="store_true",
                    help="30-iteration smoke runs (the launcher's --smoke) under the same card rules: a row is finished "
                         "when its job completed with exit code 0; nothing is written to experiments.jsonl")
    args = ap.parse_args()
    use_study(args.study)
    rows = [queue_study.parse_row(args.study, r) for r in args.rows]
    if args.part:
        sys.path.insert(0, str(E))
        sys.dont_write_bytecode = True
        if args.study == "v1":
            import common
            af = "af16" if args.part == "af16" else "af12"
            rows += [(af, c, a) for c, a in common.MATRIX[args.part]]
        else:
            import mcommon
            rows += [("af12", o, c, a) for o, c, a in mcommon.MATRIX2[args.part]]
    assert rows, "no rows"
    STATE = WORKTREE / f".claude/gpu/queue_state_{args.name or args.tag or args.part or 'main'}.json"
    client = gpu.Client(WORKTREE / ".claude/gpu/config.json")
    assert client.repo == WORKTREE
    sha0 = code_sha(args.settings)
    done = set()
    if RESULTS.exists():
        done = {json.loads(l)["exp"] for l in RESULTS.read_text().splitlines() if l.strip()}
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    name_of = lambda r: ("smoke_" if args.smoke else "") + exp_name(*r, args.seed, args.tag)
    todo = [r for r in rows if name_of(r) not in done]
    pending = [r for r in todo if name_of(r) not in state]
    say(f"queue: {len(rows)} rows, {len(rows) - len(todo)} already finished, {len(todo) - len(pending)} running, "
        f"{len(pending)} to launch; code {sha0[:12]}")
    seen, failed = {}, []                                    # card -> local time of the last check that found it free
    while pending or state:
        for exp, j in list(state.items()):
            try:
                st, rc = job_state(client, j["job_id"])
            except Exception as e:
                say(f"state check of {exp} failed ({type(e).__name__})")
                continue
            if st in ("queued", "running"):
                continue
            ok = st == "completed" and rc == 0
            row = ({} if args.smoke else ledger_row(exp)) if ok else None
            if row is None:
                failed.append(exp)
                say(f"FAILED {exp} job {tag(j['job_id'])} state={st} exit={rc}")
                try:
                    (WORKTREE / ".claude/gpu" / f"failed_{exp}.log").write_text(log_tail(client, j["job_id"]))
                except Exception:
                    pass
            elif args.smoke:
                say(f"SMOKE ok {exp} gpu {j['gpu']} job {tag(j['job_id'])}")
            else:
                row.update(local_start_pst=j["local_start"], local_end_pst=now(), job=tag(j["job_id"]), gpu=j["gpu"],
                           code_sha256=j["code_sha256"])
                with open(RESULTS, "a") as f:
                    f.write(json.dumps(row) + "\n")
                p, c = row.get("plain") or {}, row.get("contrast") or {}
                say(f"DONE {exp} gpu {j['gpu']} plain head_psnr={p.get('head_psnr')} "
                    f"contrast head_psnr={c.get('head_psnr')}")
            claim(j["gpu"], None)
            del state[exp]
            STATE.write_text(json.dumps(state, indent=1))
        if args.claimer and pending and len(state) < args.max_cards:
            assert code_sha(args.settings) == sha0, "training code changed while the queue runs"
            row = pending[0]
            exp = name_of(row)
            argv = queue_study.launch_argv(args.study, row, "{gpu}", args.seed, args.settings, args.tag) \
                + shlex.split(args.launch_extra) + (["--smoke"] if args.smoke else [])
            if args.share_card is not None:
                say(f"{exp}: waiting to share card {args.share_card} (mcgs jobs only)")
                card, suffix, start, shared, job_id, dirs = share_launch(client, args.share_card, argv,
                                                                         f"motion:{exp}", args.mem_mib)
                got = (card, suffix, start, shared)
                say(f"card {card} is shared with mcgs jobs in: {dirs} -> tell the owning session (notice)")
            else:
                say(f"claimer for {exp}: waiting for a card")
                got = claimer_launch(argv, f"motion:{exp}", args.mem_mib, args.claimer_share)
                job_id = None
            pending.pop(0)
            if got is None:
                failed.append(exp)
                say(f"FAILED {exp}: the claimer did not start the job")
            else:
                card, suffix, start, shared = got
                state[exp] = dict(job_id=job_id or find_job(client, suffix), gpu=card, local_start=start,
                                  code_sha256=sha0)
                STATE.write_text(json.dumps(state, indent=1))
                say(f"LAUNCH {exp} gpu {card} job {suffix}" + (" SHARED with an mcgs job" if shared else ""))
        elif pending and len(state) < args.max_cards:
            mine = {j["gpu"] for j in state.values()}
            avoid = set(json.loads(AVOID.read_text())) if AVOID.exists() else set()
            free = free_cards() - mine - avoid
            shared = (share_cards(args.share_need_mb) - mine - avoid - free) if args.share_need_mb > 0 else set()
            t = time.time()
            okf = sorted(c for c in free if ("f", c) in seen and t - seen[("f", c)] >= 70)
            oks = sorted(c for c in shared if ("s", c) in seen and t - seen[("s", c)] >= 70)
            ready = okf or oks                               # a free card first; share only when none is ready
            seen = {**{("f", c): seen.get(("f", c), t) for c in free},
                    **{("s", c): seen.get(("s", c), t) for c in shared}}   # busy in between: starts over
            for card in ready:
                if not pending or len(state) >= args.max_cards:
                    break
                assert code_sha(args.settings) == sha0, "training code changed while the queue runs"
                row = pending[0]
                exp = name_of(row)
                if not claim(card, exp, cap=args.project_cap):
                    continue
                pending.pop(0)
                argv = queue_study.launch_argv(args.study, row, card, args.seed, args.settings, args.tag) \
                    + shlex.split(args.launch_extra) + (["--smoke"] if args.smoke else [])
                start = now()
                try:
                    job = client.run(argv, cpu=False, gpu_ids=[card])
                except Exception as e:
                    say(f"launch of {exp} failed ({type(e).__name__}: {e}); back in the queue")
                    pending.insert(0, row)
                    claim(card, None)
                    break
                state[exp] = dict(job_id=job["id"], gpu=card, local_start=start, code_sha256=sha0)
                STATE.write_text(json.dumps(state, indent=1))
                seen.pop(("f", card), None)
                seen.pop(("s", card), None)
                say(f"LAUNCH {exp} gpu {card} job {tag(job['id'])}" + (" SHARED with an mcgs job" if card in oks and not okf else ""))
        if pending or state:
            time.sleep(args.poll)
    say(f"queue finished; failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
