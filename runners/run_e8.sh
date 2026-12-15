#!/usr/bin/env bash
WAIT_FOR="$1"
if [ -n "$WAIT_FOR" ]; then
  until grep -q ALLDONE "$WAIT_FOR" 2>/dev/null; do sleep 60; done
fi
cd /d/Robot_Anomaly_Detection/fault-masking || exit 1
P=/d/Robot_Anomaly_Detection/.venv/Scripts/python.exe
L=/d/Robot_Anomaly_Detection/logs_e8
mkdir -p "$L"
M5="oneway oneway_slow oneway_db frozen symmetric"
job() {
  X=$1; k=$2
  $P scripts/run_owa_voraus.py --out "E8_bump$X/seed$k" --seeds "$k" --stream-seed "$k" --horizon 1200 \
    --onset 400 --bump "$X" --bump-at 150 --bump-len 50 --slopes 0.0005 0.0002 --modes $M5 \
    > "$L/E8_bump${X}_$k.log" 2>&1
  echo "E8 bump$X seed$k exit $?"
}
export -f job
export P L M5
for k in 0 1 2 3 4 5 6 7 8 9; do for X in 3 6; do echo "$X $k"; done; done | xargs -P 9 -n 2 bash -c 'job "$0" "$1"'
grep -il traceback "$L"/*.log
echo ALLDONE
