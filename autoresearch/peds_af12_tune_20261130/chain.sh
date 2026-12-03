#!/bin/bash
# chain.sh RULES_SHA -- runs on this Mac (background). Pre-registered continuation of the pediatric tuning loop
# (program.md, "Pre-registered chain", written 2026-12-02 before batch 3 ended):
#   1. relaunch the orientation-neutral TV candidate (v1b_tvvector; v1 died of CUDA OOM at start-up);
#   2. when batch 3 (w2, s2, v1b) is in the ledger: keep rule -> new keeper + batch 4 (or stop + seed check);
#   3. after batch 4: keep rule -> final keeper; second seed (7) of the final keeper;
#   4. report the seed check. Every launch goes through launch_queue.py (GPU rules, rules hash).
# Times printed are this Mac's clock. Stop further launches: touch autoresearch/peds_af12_tune_20261130/STOP
set -u
cd "$(dirname "$0")/../.."
D=autoresearch/peds_af12_tune_20261130
PY=/usr/bin/python3
SHA=$1
t() { date "+%H:%M:%S %Z"; }
val() { echo "$1" | sed -n "s/^$2=//p"; }

echo "$(t) chain start"
$PY -u $D/launch_queue.py $D/queue3b.json --rules_sha $SHA --maxmine 1 || { echo "$(t) launcher stopped at step 1"; exit 4; }

OUT=$($PY -u $D/next_batch.py --stage 4 --base w1_wavT1_0045 --batch w2_wavT1_003,s2_scalelr004,v1b_tvvector --queue $D/queue4.json --wait)
echo "$(t) decision on batch 3:"; echo "$OUT"
NEXT=$(val "$OUT" NEXT); BASE=$(val "$OUT" BASE); BATCH=$(val "$OUT" BATCH)
[ -n "$NEXT" ] || { echo "$(t) no decision"; exit 5; }
$PY -u $D/launch_queue.py $D/queue4.json --rules_sha $SHA --maxmine 3 || { echo "$(t) launcher stopped at step 2"; exit 4; }

if [ "$NEXT" = "batch4" ]; then
  OUT=$($PY -u $D/next_batch.py --stage final --base $BASE --batch $BATCH --queue $D/queue5.json --wait)
  echo "$(t) decision on batch 4:"; echo "$OUT"
  BASE=$(val "$OUT" BASE)
  [ -n "$BASE" ] || { echo "$(t) no decision"; exit 5; }
  $PY -u $D/launch_queue.py $D/queue5.json --rules_sha $SHA --maxmine 1 || { echo "$(t) launcher stopped at step 3"; exit 4; }
fi

echo "$(t) seed check:"
$PY -u $D/next_batch.py --stage report --base $BASE
echo "$(t) chain done"
