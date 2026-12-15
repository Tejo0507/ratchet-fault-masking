#!/usr/bin/env bash
cd /d/Robot_Anomaly_Detection/fault-masking || exit 1
P=/d/Robot_Anomaly_Detection/.venv/Scripts/python.exe
L=/d/Robot_Anomaly_Detection/logs_e15
mkdir -p "$L"
job() {
  exp=$1; k=$2
  o="--seeds $k --stream-seed $k --horizon 1200"
  case $exp in
    E2LFR)    a="--out E2LFR/seed$k $o --slopes 0.002 0.0005 0.0002 0.0001 --modes ratchet2e" ;;
    E2LFRZ)   a="--out E2LFRZ/seed$k $o --slopes 0 --modes ratchet2e" ;;
    E7R_dip2) a="--out E7R_dip2/seed$k $o --dip 2 --dip-at 20 --slopes 0.0005 0.0002 --modes ratchet2e" ;;
    E8_bump6) a="--out E8_bump6/seed$k $o --onset 400 --bump 6 --bump-at 150 --bump-len 50 --slopes 0.0005 0.0002 --modes ratchet2e" ;;
  esac
  $P scripts/run_owa_voraus.py $a > "$L/${exp}_$k.log" 2>&1
  echo "$exp seed$k exit $?"
}
export -f job
export P L
for k in 0 1 2 3 4 5 6 7 8 9; do for e in E2LFR E2LFRZ E7R_dip2 E8_bump6; do echo "$e $k"; done; done | xargs -P 8 -n 2 bash -c 'job "$0" "$1"'
$P scripts/run_score_owa.py --modes ratchet2e --procs 8 > "$L/scores.log" 2>&1
$P scripts/run_owa.py --dataset kuka --modes ratchet2e > "$L/kuka.log" 2>&1
$P scripts/run_owa.py --dataset me_ad_f1 --modes ratchet2e --out E1f1_owa_repro > "$L/meadf1.log" 2>&1
$P scripts/run_owa.py --dataset me_ad_f2 --modes ratchet2e > "$L/meadf2.log" 2>&1
grep -il traceback "$L"/*.log
echo ALLDONE
