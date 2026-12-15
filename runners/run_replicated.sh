#!/usr/bin/env bash
cd /d/Robot_Anomaly_Detection/fault-masking || exit 1
P=/d/Robot_Anomaly_Detection/.venv/Scripts/python.exe
L=/d/Robot_Anomaly_Detection/logs_rep
mkdir -p "$L"
M7="oneway oneway_slow oneway_db frozen symmetric cusum coxstuart_w200"
M5="oneway oneway_slow oneway_db frozen symmetric"
job() {
  exp=$1; k=$2
  case $exp in
    E2LFR)  args="--horizon 1200 --slopes 0.002 0.0005 0.0002 0.0001 --modes $M7" ;;
    E2LFRZ) args="--horizon 1200 --slopes 0 --modes $M7" ;;
    E7R_dip1) args="--dip 1 --dip-at 20 --horizon 1200 --slopes 0.0005 0.0002 --modes $M5" ;;
    E7R_dip2) args="--dip 2 --dip-at 20 --horizon 1200 --slopes 0.0005 0.0002 --modes $M5" ;;
    E7R_dip2_recover) args="--dip 2 --dip-at 20 --recover-at 600 --horizon 1200 --slopes 0 --modes $M5" ;;
  esac
  $P scripts/run_owa_voraus.py --out "$exp/seed$k" --seeds "$k" --stream-seed "$k" $args > "$L/${exp}_$k.log" 2>&1
  echo "$exp seed$k exit $?"
}
export -f job
export P L M7 M5
for k in 0 1 2 3 4 5 6 7 8 9; do
  for e in E2LFR E7R_dip1 E7R_dip2 E2LFRZ E7R_dip2_recover; do echo "$e $k"; done
done | xargs -P 9 -n 2 bash -c 'job "$0" "$1"'
grep -il traceback "$L"/*.log
echo ALLDONE
