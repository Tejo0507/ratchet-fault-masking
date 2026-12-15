#!/usr/bin/env bash
cd /d/Robot_Anomaly_Detection/fault-masking || exit 1
P=/d/Robot_Anomaly_Detection/.venv/Scripts/python.exe
L=/d/Robot_Anomaly_Detection/logs_e20
mkdir -p "$L"
job() {
  set=$1; k=$2; v=$3
  joints=${set//-/ }
  o="--seeds $k --stream-seed $k --horizon 1200 --conditions notask --slopes 0.0005 --wear-joints $joints"
  case $v in
    aug)   o="$o --modes ratchet2 --augment" ;;
    plain) o="$o --modes ratchet2 frozen" ;;
  esac
  $P scripts/run_owa_voraus.py --out E20_wear_$set/seed$k $o > "$L/${set}_${k}_$v.log" 2>&1
  echo "$set seed$k $v exit $?"
}
export -f job
export P L
for k in 0 1 2 3 4 5 6 7 8 9; do for s in 1-2 3-4 5-6 1-2-3 4-5-6; do echo "$s $k"; done; done | \
  xargs -P 8 -n 2 bash -c 'job "$0" "$1" aug; job "$0" "$1" plain'
grep -il traceback "$L"/*.log
echo ALLDONE
