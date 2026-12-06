#!/usr/bin/env python3
"""The workspace's shared GPU claimer (../gpu-tools/gpu_claim.py, unchanged) for THIS worktree.

    tools/claim_wt.py scan
    tools/claim_wt.py run [--mem-mib N] [--allow-share] [--label NAME] -- @python script.py ARGS

Same program, same lock and claims file on this Mac (gpu-tools/.state/gpu-claims.*), same rules (workspace CLAUDE.md,
"GPU use" and "GPU claimer"). The only difference: gpu.py is called with this worktree's private config
(.claude/gpu/config.json, whose `repo` is this worktree), so the job runs this worktree's saved source and not the
main checkout's. The remote job root is the same, so the job is listed by everybody's `gpu.py jobs`.
"""
import importlib.util
import pathlib
import sys

WORKTREE = pathlib.Path(__file__).resolve().parents[3]
WORKSPACE = WORKTREE.parents[3]
CONFIG = WORKTREE / ".claude/gpu/config.json"

spec = importlib.util.spec_from_file_location("gpu_claim", WORKSPACE / "gpu-tools/gpu_claim.py")
gc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gc)
assert CONFIG.is_file(), CONFIG
gc.GPU = [*gc.GPU, "--config", str(CONFIG)]

if __name__ == "__main__":
    try:
        sys.exit(gc.main())
    except KeyboardInterrupt:
        print("\ninterrupted; nothing launched by this claimer after this point", file=sys.stderr)
        sys.exit(130)
