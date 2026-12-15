#!/usr/bin/env bash
cd /d/Robot_Anomaly_Detection/fault-masking || exit 1
P=/d/Robot_Anomaly_Detection/.venv/Scripts/python.exe
L=/d/Robot_Anomaly_Detection/logs_fin
mkdir -p "$L"
e20() {
  set=$1; k=$2
  joints=${set//-/ }
  o="--seeds $k --stream-seed $k --horizon 1200 --conditions notask --slopes 0.0005 --wear-joints $joints --r2-rearm all"
  $P scripts/run_owa_voraus.py --out FIN_E20_wear_$set/seed$k $o --modes ratchet2 --augment > "$L/e20_${set}_${k}_aug.log" 2>&1
  $P scripts/run_owa_voraus.py --out FIN_E20_wear_$set/seed$k $o --modes ratchet2 frozen > "$L/e20_${set}_${k}_plain.log" 2>&1
  echo "E20 $set seed$k exit $?"
}
e21() {
  set=$1; exp=$2; k=$3
  case $set in A) sp="3 15 60" ;; C) sp="10 50 200" ;; esac
  o="--seeds $k --stream-seed $k --horizon 1200 --modes ratchet2 --augment --r2-rearm all --r2-spans $sp"
  case $exp in
    LFR)      a="--out FIN_E21_${set}_LFR/seed$k $o --slopes 0.002 0.0005 0.0002 0.0001" ;;
    LFRZ)     a="--out FIN_E21_${set}_LFRZ/seed$k $o --slopes 0" ;;
    bump)     a="--out FIN_E21_${set}_bump/seed$k $o --onset 400 --bump 6 --bump-at 150 --bump-len 50 --slopes 0.0005 0.0002" ;;
    local_j*) j=${exp#local_j}; a="--out FIN_E21_${set}_local_j$j/seed$k $o --conditions notask --slopes 0.0005 --wear-joints $j" ;;
  esac
  $P scripts/run_owa_voraus.py $a > "$L/e21_${set}_${exp}_$k.log" 2>&1
  echo "E21 $set $exp seed$k exit $?"
}
job() { if [ "$1" = e20 ]; then e20 "$2" "$3"; else e21 "$2" "$3" "$4"; fi; }
export -f e20 e21 job
export P L
{
  for k in 0 1 2 3 4 5 6 7 8 9; do for s in 1-2 3-4 5-6 1-2-3 4-5-6; do echo "e20 $s $k x"; done; done
  for s in A C; do for k in 0 1 2 3 4 5 6 7 8 9; do
    for e in LFR LFRZ bump local_j1 local_j2 local_j3 local_j4 local_j5 local_j6; do echo "e21 $s $e $k"; done
  done; done
} | xargs -P 8 -n 4 bash -c 'job "$0" "$1" "$2" "$3"'
for s in A C; do
  case $s in A) sp="3 15 60" ;; C) sp="10 50 200" ;; esac
  $P scripts/run_owa.py --dataset me_ad_f1 --modes ratchet2 --augment --r2-rearm all --r2-spans $sp --out FIN_E21_${s}_meadf1 > "$L/e21_${s}_meadf1.log" 2>&1
  $P scripts/run_owa.py --dataset me_ad_f2 --modes ratchet2 --augment --r2-rearm all --r2-spans $sp --out FIN_E21_${s}_meadf2 > "$L/e21_${s}_meadf2.log" 2>&1
done
grep -il traceback "$L"/*.log
echo ALLDONE
