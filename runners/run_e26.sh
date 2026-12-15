#!/usr/bin/env bash
cd /d/Robot_Anomaly_Detection/fault-masking || exit 1
P=/d/Robot_Anomaly_Detection/.venv/Scripts/python.exe
L=/d/Robot_Anomaly_Detection/logs_e26
mkdir -p "$L"
job() {
  exp=$1; k=$2
  o="--seeds $k --stream-seed $k --horizon 1200 --modes ratchet2 --augment --r2-floor 2"
  case $exp in
    LFR)      a="--out E26_LFR/seed$k $o --slopes 0.002 0.0005 0.0002 0.0001" ;;
    LFRZ)     a="--out E26_LFRZ/seed$k $o --slopes 0" ;;
    bump)     a="--out E26_bump/seed$k $o --onset 400 --bump 6 --bump-at 150 --bump-len 50 --slopes 0.0005 0.0002" ;;
    return)   a="--out E26_return/seed$k $o --conditions notask --slopes 0 --dip 2 --dip-at 20 --recover-at 600" ;;
    local_j*) j=${exp#local_j}; a="--out E26_local_j$j/seed$k $o --conditions notask --slopes 0.0005 --wear-joints $j" ;;
  esac
  $P scripts/run_owa_voraus.py $a > "$L/${exp}_$k.log" 2>&1
  echo "$exp seed$k exit $?"
}
export -f job
export P L
for k in 0 1 2 3 4 5 6 7 8 9; do
  for e in LFR LFRZ bump return local_j1 local_j2 local_j3 local_j4 local_j5 local_j6; do echo "$e $k"; done
done | xargs -P 8 -n 2 bash -c 'job "$0" "$1"'
$P scripts/run_owa.py --dataset me_ad_f1 --modes ratchet2 --augment --r2-floor 2 --out E26_meadf1 > "$L/meadf1.log" 2>&1
$P scripts/run_owa.py --dataset me_ad_f2 --modes ratchet2 --augment --r2-floor 2 --out E26_meadf2 > "$L/meadf2.log" 2>&1
grep -il traceback "$L"/*.log
echo ALLDONE
