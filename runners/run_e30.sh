#!/usr/bin/env bash
cd /d/Robot_Anomaly_Detection/fault-masking || exit 1
P=/d/Robot_Anomaly_Detection/.venv/Scripts/python.exe
L=/d/Robot_Anomaly_Detection/logs_e30
mkdir -p "$L"
job() {
  v=$1; k=$2
  o="--seeds $k --stream-seed $k --horizon 1200 --slopes 0.002 0.0005 0.0002 0.0001"
  case $v in
    frozen) a="--out E30_frozen/seed$k $o --modes frozen" ;;
    X)      a="--out E30_X/seed$k $o --modes ratchet2 --augment" ;;
    Xra)    a="--out E30_Xra/seed$k $o --modes ratchet2 --augment --r2-rearm all" ;;
  esac
  $P scripts/run_owa_voraus.py $a > "$L/${v}_${k}.log" 2>&1
  echo "$v seed$k exit $?"
}
export -f job
export P L
for k in $(seq 10 29); do
  for v in frozen X Xra; do echo "$v $k"; done
done | xargs -P 8 -n 2 bash -c 'job "$0" "$1"'
grep -il traceback "$L"/*.log
echo ALLDONE
