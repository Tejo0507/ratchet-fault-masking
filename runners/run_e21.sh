#!/usr/bin/env bash
cd /d/Robot_Anomaly_Detection/fault-masking || exit 1
P=/d/Robot_Anomaly_Detection/.venv/Scripts/python.exe
L=/d/Robot_Anomaly_Detection/logs_e21
mkdir -p "$L"
job() {
  set=$1; exp=$2; k=$3
  case $set in A) sp="3 15 60" ;; C) sp="10 50 200" ;; esac
  o="--seeds $k --stream-seed $k --horizon 1200 --modes ratchet2 --augment --r2-spans $sp"
  case $exp in
    LFR)      a="--out E21_${set}_LFR/seed$k $o --slopes 0.002 0.0005 0.0002 0.0001" ;;
    LFRZ)     a="--out E21_${set}_LFRZ/seed$k $o --slopes 0" ;;
    bump)     a="--out E21_${set}_bump/seed$k $o --onset 400 --bump 6 --bump-at 150 --bump-len 50 --slopes 0.0005 0.0002" ;;
    local_j*) j=${exp#local_j}; a="--out E21_${set}_local_j$j/seed$k $o --conditions notask --slopes 0.0005 --wear-joints $j" ;;
  esac
  $P scripts/run_owa_voraus.py $a > "$L/${set}_${exp}_$k.log" 2>&1
  echo "$set $exp seed$k exit $?"
}
export -f job
export P L
for s in A C; do for k in 0 1 2 3 4 5 6 7 8 9; do
  for e in LFR LFRZ bump local_j1 local_j2 local_j3 local_j4 local_j5 local_j6; do echo "$s $e $k"; done
done; done | xargs -P 8 -n 3 bash -c 'job "$0" "$1" "$2"'
for s in A C; do
  case $s in A) sp="3 15 60" ;; C) sp="10 50 200" ;; esac
  $P scripts/run_owa.py --dataset me_ad_f1 --modes ratchet2 --augment --r2-spans $sp --out E21_${s}_meadf1 > "$L/${s}_meadf1.log" 2>&1
  $P scripts/run_owa.py --dataset me_ad_f2 --modes ratchet2 --augment --r2-spans $sp --out E21_${s}_meadf2 > "$L/${s}_meadf2.log" 2>&1
done
grep -il traceback "$L"/*.log
echo ALLDONE
