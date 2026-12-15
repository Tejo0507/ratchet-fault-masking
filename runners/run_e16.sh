#!/usr/bin/env bash
cd /d/Robot_Anomaly_Detection/fault-masking || exit 1
P=/d/Robot_Anomaly_Detection/.venv/Scripts/python.exe
L=/d/Robot_Anomaly_Detection/logs_e16
mkdir -p "$L"
job() {
  exp=$1; k=$2; v=$3
  o="--seeds $k --stream-seed $k --horizon 1200 --modes ratchet2"
  [ "$v" = aug ] && o="$o --augment"
  case $exp in
    E2LFR)        a="--out E2LFR/seed$k $o --slopes 0.002 0.0005 0.0002 0.0001" ;;
    E2LFRZ)       a="--out E2LFRZ/seed$k $o --slopes 0" ;;
    E7R_dip2)     a="--out E7R_dip2/seed$k $o --dip 2 --dip-at 20 --slopes 0.0005 0.0002" ;;
    E8_bump6)     a="--out E8_bump6/seed$k $o --onset 400 --bump 6 --bump-at 150 --bump-len 50 --slopes 0.0005 0.0002" ;;
    E12_return)   a="--out E12_return/seed$k $o --conditions notask --slopes 0 --dip 2 --dip-at 20 --recover-at 600" ;;
    E12_local_j*) j=${exp#E12_local_j}; a="--out $exp/seed$k $o --conditions notask --slopes 0.0005 --wear-joints $j" ;;
  esac
  $P scripts/run_owa_voraus.py $a > "$L/${exp}_${k}_$v.log" 2>&1
  echo "$exp seed$k $v exit $?"
}
export -f job
export P L
LOC="E12_local_j1 E12_local_j2 E12_local_j3 E12_local_j4 E12_local_j5 E12_local_j6"
{
  for k in 0 1 2 3 4 5 6 7 8 9; do
    for e in E2LFR E2LFRZ E7R_dip2 E8_bump6 E12_return $LOC; do echo "$e $k aug"; done
    for e in E12_return $LOC; do echo "$e $k plain"; done
  done
} | xargs -P 8 -n 3 bash -c 'job "$0" "$1" "$2"'
$P scripts/run_owa.py --dataset me_ad_f1 --modes ratchet2 --augment --out E1f1_owa_repro > "$L/meadf1.log" 2>&1
$P scripts/run_owa.py --dataset me_ad_f2 --modes ratchet2 --augment > "$L/meadf2.log" 2>&1
$P scripts/run_owa.py --dataset me_ad_f2 --modes ratchet2 --peer --out E13_meadf2_peer > "$L/meadf2_peer.log" 2>&1
grep -il traceback "$L"/*.log
echo ALLDONE
