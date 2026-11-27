#!/usr/bin/env bash
# Frozen final Solomon-100 cohort. Do not tune methods after viewing these results.
set -euo pipefail
cd "$(dirname "$0")"

SOURCE=data/solomon-100.zip
OUT=results/final_22_best2_time20
ARCHIVE=results/vrptw_final_22_best2_time20.zip
PROTOCOL=FINAL_22_FROZEN_PROTOCOL.md
INSTANCES=(C101 C108 C109 C206 C207 C208 R101 R108 R109 R110 R111 R112 R206 R207 R208 R209 R210 R211 RC102 RC206 RC207 RC208)
SELECTORS=(ucb random always_protected_ucb)
FIRST_SEED=341126
SEEDS=10
BUDGET_SECONDS=20
HORIZON=1000

for f in "$SOURCE" run.py vrptw.py protected_ucb.py diagnostics.py audit_routes.py two_stage.py "$PROTOCOL"; do
  [[ -f "$f" ]] || { echo "ERROR: Missing $f" >&2; exit 1; }
done
python3 - "${INSTANCES[@]}" <<'PY'
import sys
names=sys.argv[1:]
assert len(names)==22 and len(set(names))==22, 'The frozen 22-item registry was altered'
assert set(names)==set('C101 C108 C109 C206 C207 C208 R101 R108 R109 R110 R111 R112 R206 R207 R208 R209 R210 R211 RC102 RC206 RC207 RC208'.split()), 'Instance registry mismatch'
PY
python3 - <<'PY'
from pathlib import Path
from run import load_text
from vrptw import parse_solomon, best_of_two_solution
p = parse_solomon(load_text(Path('data/solomon-100.zip'), 'C108'), 'C108', 100)
s = best_of_two_solution(p)
p.check(s.routes)
print(f'Precheck: best_of_two available; C108 starts with {len(s.routes)} vehicles')
PY

mkdir -p "$OUT"
# Frozen parameters + hashes. Do not combine runs produced with different code/data.
CURRENT="$OUT/.manifest.current"
{
  printf 'Study=final_22_best2_time20\n'
  printf 'Protocol=final frozen 22 with strict 19-item untouched primary analysis\n'
  printf 'Instances=%s\n' "${INSTANCES[*]}"
  printf 'Selectors=%s\n' "${SELECTORS[*]}"
  printf 'Initializer=best_of_two\nCustomers=100\n'
  printf 'Seeds=%d..%d\n' "$FIRST_SEED" "$((FIRST_SEED+SEEDS-1))"
  printf 'Time=20_seconds_ALNS_only\nAcceptance_horizon=1000_iterations\nAnytime=true\n'
  python3 --version
  python3 - <<'PY'
from importlib.metadata import version
print('alns_version=' + version('alns'))
PY
  uname -srm
  shasum -a 256 "$SOURCE" run.py vrptw.py protected_ucb.py diagnostics.py audit_routes.py two_stage.py "$PROTOCOL" "$(basename "$0")"
} > "$CURRENT"
if [[ -f "$OUT/manifest.txt" ]]; then
  if ! cmp -s "$CURRENT" "$OUT/manifest.txt"; then
    echo 'ERROR: Data, code or frozen protocol differs from the original run; refusing mixed resume.' >&2
    exit 1
  fi
else
  if find "$OUT" -maxdepth 1 -type f ! -name '.manifest.current' -print -quit | grep -q .; then
    echo 'ERROR: Existing output without a manifest; refusing to overwrite.' >&2
    exit 1
  fi
  cp "$CURRENT" "$OUT/manifest.txt"
fi
rm "$CURRENT"

# Record initialization quality for all 22 instances; no post-hoc exclusions.
if [[ ! -f "$OUT/preflight.csv" ]]; then
  python3 - "$SOURCE" "$OUT/preflight.csv.tmp" "${INSTANCES[@]}" <<'PY'
import csv, sys
from pathlib import Path
from time import perf_counter
from run import load_text
from vrptw import parse_solomon, initial_solution, solomon_i1_solution, best_of_two_solution
source, dest, *instances = sys.argv[1:]
with open(dest,'w',newline='',encoding='utf-8') as f:
    w=csv.writer(f)
    w.writerow(['instance','initializer','initial_vehicles','initial_distance','initial_wall_seconds'])
    for name in instances:
        p=parse_solomon(load_text(Path(source),name), name,100)
        measured={}
        for initializer, build in [('greedy',initial_solution),('solomon_i1',solomon_i1_solution),('best_of_two',best_of_two_solution)]:
            t=perf_counter()
            s=build(p)
            p.check(s.routes)
            measured[initializer]=(len(s.routes),s.distance())
            w.writerow([name,initializer,len(s.routes),f'{s.distance():.5f}',f'{perf_counter()-t:.5f}'])
        assert measured['best_of_two']==min(measured['greedy'],measured['solomon_i1']),name
        print(f'PREFLIGHT {name}: greedy={measured["greedy"][0]} I1={measured["solomon_i1"][0]} best2={measured["best_of_two"][0]}')
PY
  mv "$OUT/preflight.csv.tmp" "$OUT/preflight.csv"
fi

# Three policies are rotated within each seed, to reduce execution-order bias.
for idx in "${!INSTANCES[@]}"; do
  inst="${INSTANCES[idx]}"
  for ((r=0; r<SEEDS; r++)); do
    seed=$((FIRST_SEED+r))
    for ((offset=0; offset<${#SELECTORS[@]}; offset++)); do
      selector="${SELECTORS[$(((idx+r+offset)%${#SELECTORS[@]}))]}"
      key="${inst}_best_of_two_${selector}_s${seed}"
      prefix="$OUT/$key"
      csv="$prefix.csv"
      routes="$prefix.jsonl"
      audit="$prefix.audit.txt"

      if [[ -f "$prefix.ok" && ( ! -s "$csv" || ! -s "$routes" ) ]]; then
        echo "ERROR: Missing completed files for $key" >&2
        exit 1
      fi
      if [[ -s "$csv" && -s "$routes" ]]; then
        if ! python3 audit_routes.py --source "$SOURCE" --routes "$routes" --summary "$csv" > "$audit.tmp" 2>&1; then
          cat "$audit.tmp" >&2
          echo "ERROR: Existing $key failed audit; inspect before continuing." >&2
          exit 1
        fi
        mv "$audit.tmp" "$audit"
        touch "$prefix.ok"
        echo "SKIP audited $key"
        continue
      fi
      if [[ -e "$csv" || -e "$routes" ]]; then
        echo "ERROR: Incomplete output for $key; do not overwrite it without inspection." >&2
        exit 1
      fi
      rm -f "$csv.tmp" "$routes.tmp" "$audit.tmp"
      echo "RUN $key"
      python3 run.py --source "$SOURCE" --instance "$inst" --customers 100 \
        --initializer best_of_two --selector "$selector" --runs 1 --seed "$seed" \
        --time-seconds "$BUDGET_SECONDS" --iterations "$HORIZON" --anytime \
        --out "$csv.tmp" --routes-out "$routes.tmp"
      if ! python3 audit_routes.py --source "$SOURCE" --routes "$routes.tmp" \
        --summary "$csv.tmp" > "$audit.tmp" 2>&1; then
        cat "$audit.tmp" >&2
        echo "ERROR: Audit failed for $key" >&2
        exit 1
      fi
      python3 - "$csv.tmp" "$inst" "$selector" "$seed" <<'PY'
import csv,sys
file, inst, selector, seed=sys.argv[1:]
with open(file,newline='') as f: rows=list(csv.DictReader(f))
assert len(rows)==1, ('Expected one run',file)
r=rows[0]
assert (r['instance'],r['customers'],r['initializer'],r['selector'],r['seed'])==(inst,'100','best_of_two',selector,seed),file
assert float(r['time_budget_seconds'])==20 and int(r['acceptance_horizon_iterations'])==1000,file
assert r['feasible'].lower()=='true',file
PY
      mv "$csv.tmp" "$csv"
      mv "$routes.tmp" "$routes"
      mv "$audit.tmp" "$audit"
      touch "$prefix.ok"
    done
  done
done

python3 - "$OUT" <<'PY'
from pathlib import Path
import csv,sys
p=Path(sys.argv[1])
assert len(list(p.glob('*.ok')))==660,'Not all 660 runs passed independent audit'
assert len(list(p.glob('*.jsonl')))==660,'Missing route exports'
assert len(list(p.glob('*.audit.txt')))==660,'Missing independent audit logs'
files=[f for f in p.glob('*.csv') if f.name!='preflight.csv']
assert len(files)==660, 'Missing run CSVs'
for f in files:
    with f.open(newline='') as h:
        rows=list(csv.DictReader(h))
    assert len(rows)==1, f
assert (sum(1 for _ in csv.DictReader((p/'preflight.csv').open()))==66),'Preflight incomplete'
print('PASS: 660/660 audited runs; 22x3 initialization entries')
PY

zip -q -j -FS "$ARCHIVE" "$OUT"/*.csv "$OUT"/*.jsonl "$OUT"/*.audit.txt "$OUT"/manifest.txt "$PROTOCOL"
printf '\nDONE: %s\n' "$ARCHIVE"
