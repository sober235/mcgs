#!/usr/bin/env python3
"""chain.py -- several tune_knee.py invocations one after another in one job (one card, one training at a time).

rounds/chain_<name>.json is a list of tune_knee.py argument lists (without --subject).

  gpu.py run --gpu N -- @python autoresearch/uih_knee_tune_20261126/chain.py 6 c6
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for sub in sys.argv[1].split(","):                     # several subjects: 14,15,7
    for args in json.load(open(HERE / "rounds" / f"chain_{sys.argv[2]}.json")):
        print("CHAIN", sub, " ".join(args), flush=True)
        subprocess.run([sys.executable, "-u", str(HERE / "tune_knee.py"), "--subject", sub, *args])
print("CHAIN_DONE", sys.argv[2], flush=True)
