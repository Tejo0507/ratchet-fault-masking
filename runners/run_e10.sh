#!/usr/bin/env bash
cd /d/Robot_Anomaly_Detection/fault-masking || exit 1
P=/d/Robot_Anomaly_Detection/.venv/Scripts/python.exe
L=/d/Robot_Anomaly_Detection/logs_e10
mkdir -p "$L"
M3="oneway frozen symmetric"
job() {
  S=$1; e=$2; k=$3
  case $e in
    R) out="E2LFR_b$S"; args="--horizon 1200 --slopes 0.0005 0.0002 0.0001" ;;
    Z) out="E2LFRZ_b$S"; args="--horizon 1200 --slopes 0" ;;
    B) out="E8_bump6_b$S"; args="--horizon 1200 --onset 400 --bump 6 --bump-at 150 --bump-len 50 --slopes 0.0005 0.0002" ;;
  esac
  $P scripts/run_owa_voraus.py --out "$out/seed$k" --seeds "$k" --stream-seed "$k" --beta "$S" --modes $M3 $args \
    > "$L/${out}_$k.log" 2>&1
  echo "$out seed$k exit $?"
}
export -f job
export P L M3
for k in 0 1 2 3 4 5 6 7 8 9; do for S in 0.01 0.20; do for e in R B Z; do echo "$S $e $k"; done; done; done \
  | xargs -P 10 -n 3 bash -c 'job "$0" "$1" "$2"'
grep -il traceback "$L"/*.log
echo ALLDONE
