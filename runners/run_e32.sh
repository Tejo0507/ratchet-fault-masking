#!/usr/bin/env bash
cd /d/Robot_Anomaly_Detection/fault-masking || exit 1
P=/d/Robot_Anomaly_Detection/.venv/Scripts/python.exe
L=/d/Robot_Anomaly_Detection/logs_e32
mkdir -p "$L"
job() {
  exp=$1; k=$2
  o="--seeds $k --stream-seed $k --horizon 1200 --modes ratchet2 --augment --r2-rearm all --r2-floor-z 3"
  case $exp in
    E2LFR)        a="--out E32_E2LFR/seed$k $o --slopes 0.002 0.0005 0.0002 0.0001" ;;
    E2LFRZ)       a="--out E32_E2LFRZ/seed$k $o --slopes 0" ;;
    E7R_dip2)     a="--out E32_E7R_dip2/seed$k $o --dip 2 --dip-at 20 --slopes 0.0005 0.0002" ;;
    E8_bump6)     a="--out E32_E8_bump6/seed$k $o --onset 400 --bump 6 --bump-at 150 --bump-len 50 --slopes 0.0005 0.0002" ;;
    E12_return)   a="--out E32_E12_return/seed$k $o --conditions notask --slopes 0 --dip 2 --dip-at 20 --recover-at 600" ;;
    E12_local_j*) j=${exp#E12_local_j}; a="--out E32_$exp/seed$k $o --conditions notask --slopes 0.0005 --wear-joints $j" ;;
  esac
  $P scripts/run_owa_voraus.py $a > "$L/${exp}_${k}.log" 2>&1
  echo "$exp seed$k exit $?"
}
export -f job
export P L
G="0.5 0.6 0.7 0.8 0.9 1.0 1.15 1.3 1.5 1.75 2.0 2.5 3.0 4.0 5.0"
$P scripts/run_owa.py --dataset me_ad_f1 --modes ratchet2 --augment --r2-rearm all --r2-floor-z 3 --scales $G --out E32_meadf1_sweep > "$L/meadf1.log" 2>&1
$P scripts/run_owa.py --dataset me_ad_f2 --modes ratchet2 --augment --r2-rearm all --r2-floor-z 3 --scales $G --out E32_meadf2_sweep > "$L/meadf2.log" 2>&1
LOC="E12_local_j1 E12_local_j2 E12_local_j3 E12_local_j4 E12_local_j5 E12_local_j6"
for k in 0 1 2 3 4 5 6 7 8 9; do
  for e in E2LFR E2LFRZ E7R_dip2 E8_bump6 E12_return $LOC; do echo "$e $k"; done
done | xargs -P 8 -n 2 bash -c 'job "$0" "$1"'
$P scripts/run_matched_fa.py --modes ratchet2_ra_fz3 --out E32_sweep.csv > "$L/scores.log" 2>&1
grep -il traceback "$L"/*.log
echo ALLDONE
