#!/usr/bin/env bash
cd /d/Robot_Anomaly_Detection/fault-masking || exit 1
P=/d/Robot_Anomaly_Detection/.venv/Scripts/python.exe
L=/d/Robot_Anomaly_Detection/logs_e12
mkdir -p "$L"
job() {
  exp=$1; k=$2
  base="--conditions notask --horizon 1200"
  case $exp in
    E12_local_j*)   j=${exp#E12_local_j};   args="$base --slopes 0.0005 --wear-joints $j" ;;
    E12_dipwear_j*) j=${exp#E12_dipwear_j}; args="$base --slopes 0.0005 --wear-joints $j --dip 2 --dip-at 20" ;;
    E12_zero)       args="$base --slopes 0" ;;
    E12_return)     args="$base --slopes 0 --dip 2 --dip-at 20 --recover-at 600" ;;
    E12_return_jit) args="$base --slopes 0 --dip 2 --dip-at 20 --recover-at 600 --dip-jitter 0.5" ;;
    E12_global)     args="$base --slopes 0.0005" ;;
  esac
  o="--out $exp/seed$k --seeds $k --stream-seed $k"
  $P scripts/run_owa_voraus.py $o $args --modes oneway frozen > "$L/${exp}_$k.log" 2>&1 &&
  $P scripts/run_owa_voraus.py $o $args --modes oneway --peer >> "$L/${exp}_$k.log" 2>&1
  echo "$exp seed$k exit $?"
}
export -f job
export P L
EXPS="E12_zero E12_return E12_return_jit E12_global"
for j in 1 2 3 4 5 6; do EXPS="$EXPS E12_local_j$j E12_dipwear_j$j"; done
for k in 0 1 2 3 4 5 6 7 8 9; do
  for e in $EXPS; do echo "$e $k"; done
done | xargs -P 8 -n 2 bash -c 'job "$0" "$1"'
$P scripts/run_owa.py --dataset me_ad_f1 --modes oneway --peer --out E12_meadf1_peer > "$L/meadf1.log" 2>&1
$P scripts/run_owa.py --dataset nist --modes oneway frozen --peer --out E12_nist_peer > "$L/nist.log" 2>&1
grep -il traceback "$L"/*.log
echo ALLDONE
