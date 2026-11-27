#!/usr/bin/env bash
# New FOLLOW-UP experiment only; never modify the frozen final-22 archive.
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-pilot}"
SOURCE=data/solomon-100.zip
OUT=results/followup_controlled_exploration_${MODE}
SEED_START=441126
ITERATIONS=600
SELECTORS=(controlled_ucb protected_random)
case "$MODE" in
  pilot)
    INSTANCES=(C108 R109 RC208)
    N_SEEDS=2
    ;;
  full)
    INSTANCES=(C101 C102 C103 C104 C105 C106 C107 C108 C109 C201 C202 C203 C204 C205 C206 C207 C208
               R101 R102 R103 R104 R105 R106 R107 R108 R109 R110 R111 R112
               R201 R202 R203 R204 R205 R206 R207 R208 R209 R210 R211
               RC101 RC102 RC103 RC104 RC105 RC106 RC107 RC108
               RC201 RC202 RC203 RC204 RC205 RC206 RC207 RC208)
    N_SEEDS=10
    ;;
  *) echo 'Usage: bash run_controlled_ablation.sh [pilot|full]' >&2; exit 2;;
esac
for f in run.py vrptw.py controlled_exploration.py audit_routes.py "$SOURCE"; do
  [[ -f "$f" ]] || { echo "Missing project file: $f" >&2; exit 1; }
done
python3 - "$SOURCE" <<'PY'
import hashlib,sys
from importlib.metadata import version
expected='8a0a72cbe6b7f8f9988ace4ebde0378ec34943acaaac47f2c408915e41887747'
assert hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest()==expected,'Solomon ZIP mismatch'
assert version('alns')=='7.0.0', 'Experiment requires alns==7.0.0'
from controlled_exploration import ControlledExploration
assert ControlledExploration('random').mode=='random'
PY
mkdir -p "$OUT" "$OUT/traces"
for inst in "${INSTANCES[@]}"; do
  for ((i=0;i<N_SEEDS;i++)); do
    seed=$((SEED_START+i))
    for selector in "${SELECTORS[@]}"; do
      base="$OUT/${inst}_${selector}_s${seed}"
      if [[ -e "$base.csv" || -e "$base.jsonl" ]]; then
        echo "Refusing to overwrite pre-existing files for $base" >&2; exit 1
      fi
      echo "RUN $inst selector=$selector seed=$seed iterations=$ITERATIONS"
      python3 run.py --source "$SOURCE" --instance "$inst" --customers 100 \
        --initializer best_of_two --selector "$selector" --runs 1 --seed "$seed" \
        --iterations "$ITERATIONS" --log-dir "$OUT/traces" --out "$base.csv" --routes-out "$base.jsonl"
      python3 audit_routes.py --source "$SOURCE" --routes "$base.jsonl" --summary "$base.csv" > "$base.audit.txt"
    done
  done
done
echo "Follow-up run outputs: $OUT"
