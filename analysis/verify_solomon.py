#!/usr/bin/env python3
"""Independently audit archived Solomon-100 VRPTW route solutions; stdlib only.

Usage: python verify_solomon.py solomon-100.zip vrptw_final_22_best2_time20.zip
This audits FINAL stored solutions, not the path taken by ALNS or iteration-level feasibility.
"""
import csv
import hashlib
import io
import json
import math
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

EXPECTED = '8a0a72cbe6b7f8f9988ace4ebde0378ec34943acaaac47f2c408915e41887747'
SEEDS = range(341126, 341136)
SELECTORS = ('ucb','random','always_protected_ucb')
PRIMARY = ('C108 C109 C206 C207 C208 R108 R109 R110 R111 R112 '
           'R206 R207 R208 R209 R210 R211 RC206 RC207 RC208').split()
SECONDARY = ('C101 R101 RC102').split()


def parse_solomon(raw):
    lines = raw.decode('utf-8-sig').splitlines()
    vehicle_idx = next(i for i,x in enumerate(lines) if x.strip() == 'VEHICLE')
    fleet_capacity = list(map(int, lines[vehicle_idx + 2].split()))
    if len(fleet_capacity) != 2:
        raise ValueError('Unexpected vehicle capacity row')
    rows = {}
    for line in lines:
        values = line.split()
        if len(values) == 7 and all(re.fullmatch(r'[-+]?\d+(?:\.\d+)?', p) for p in values):
            num = int(values[0])
            if num in rows:
                raise ValueError('Duplicate customer ID')
            rows[num] = tuple(map(float,values[1:]))
    if set(rows) != set(range(101)):
        raise ValueError(f'Expected IDs 0..100, found {sorted(rows)}')
    return fleet_capacity, rows


def check_one(routes, data, capacity, max_vehicles):
    if not isinstance(routes,list) or not routes or len(routes)>max_vehicles:
        raise ValueError('Route count outside fleet size bound')
    visited = []
    distance = 0.0
    maxload = 0.0
    for r in routes:
        if not isinstance(r,list) or not r:
            raise ValueError('Empty or invalid route')
        if any(type(i) is not int or i not in data or i == 0 for i in r):
            raise ValueError('Invalid customer ID in route')
        visited.extend(r)
        load = sum(data[i][2] for i in r)
        if load > capacity + 1e-8:
            raise ValueError(f'Exceeds capacity: {load}>{capacity}')
        maxload = max(maxload, load)
        prev = 0
        t = data[0][3]
        for node in [*r, 0]:
            x0, y0, _, _, _, s0 = data[prev]
            x1, y1, _, ready, due, _ = data[node]
            dist = math.hypot(x0-x1, y0-y1)
            distance += dist
            t = max(ready,t + s0 + dist)
            if t > due+1e-7:
                raise ValueError(f'Time-window/depot due violated at {node}: {t}>{due}')
            prev = node
    counted = Counter(visited)
    if set(counted) != set(range(1,101)) or any(c != 1 for c in counted.values()):
        raise ValueError('Coverage mismatch: duplicate or missing customer')
    return distance,maxload


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(solomon_path, experiment_path):
    issues=[]; results=[]
    data_bytes = Path(solomon_path).read_bytes()
    actual_digest=hashlib.sha256(data_bytes).hexdigest()
    if actual_digest != EXPECTED:
        raise ValueError(f'Unexpected Solomon ZIP hash {actual_digest}')
    with zipfile.ZipFile(solomon_path) as dataset, zipfile.ZipFile(experiment_path) as exp:
        manifest=exp.read('manifest.txt').decode()
        if actual_digest not in manifest:
            raise ValueError('Solomon ZIP hash does not match experimental manifest')
        sources={}
        for inst in [*PRIMARY,*SECONDARY]:
            source_name=f'In/{inst.lower()}.txt'
            raw=dataset.read(source_name)
            sources[inst]=(hashlib.sha256(raw).hexdigest(),*parse_solomon(raw))
        expected_bases={f'{inst}_best_of_two_{selector}_s{seed}' for inst in sources for selector in SELECTORS for seed in SEEDS}
        for suffix in ('.csv','.jsonl','.audit.txt'):
            present={n[:-len(suffix)] for n in exp.namelist() if n.endswith(suffix) and n != 'preflight.csv'}
            if missing := expected_bases - present:issues.append(f'Missing {suffix}: {len(missing)}')
            if extra := present - expected_bases:issues.append(f'Unexpected {suffix}: {len(extra)}')
        for base in sorted(expected_bases):
            inst,rest=base.split('_best_of_two_',1)
            selector,seedstr=rest.rsplit('_s',1)
            digest, (max_vehicles, capacity), data = sources[inst]
            try:
                route_data=[json.loads(s) for s in exp.read(base+'.jsonl').decode().splitlines() if s.strip()]
                rows=list(csv.DictReader(io.StringIO(exp.read(base+'.csv').decode())))
                require(len(route_data)==len(rows)==1, 'Expected one JSONL and one CSV record')
                r=route_data[0];c=rows[0]
                require(r['source_sha256']==digest, 'Source text SHA-256 mismatch')
                require(r['instance']==c['instance']==inst, 'Instance mismatch')
                require(r['selector']==c['selector']==selector, 'Selector mismatch')
                require(r['seed']==int(c['seed'])==int(seedstr), 'Seed mismatch')
                require(r['customers']==int(c['customers'])==100, 'Problem size mismatch')
                require(r['vehicles']==int(c['vehicles'])==len(r['routes']), 'Fleet count mismatch')
                require(r['iterations']==int(c['iterations']), 'Iteration count mismatch')
                require(c['feasible']=='True', 'Feasible flag not True')
                require(float(c['time_budget_seconds'])==20, 'Budget mismatch')
                require(int(c['acceptance_horizon_iterations'])==1000, 'Acceptance horizon mismatch')
                require(20 <= float(c['wall_seconds']) < 21, 'Unusual ALNS wall time')
                require(int(c['fleet_20s'])==r['vehicles'], 'Final 20s fleet mismatch')
                require(int(c['fleet_5s'])>=int(c['fleet_10s'])>=int(c['fleet_20s']), 'Fleet not monotone')
                require(int(c['re_calls'])<=r['iterations'], 'RE calls exceed iterations')
                calculated,maxload=check_one(r['routes'],data,capacity,max_vehicles)
                # Archived distances are rounded to 5 decimals.
                require(abs(calculated-float(c['distance']))<=5.1e-5, 'CSV distance mismatch')
                require(abs(calculated-float(r['distance']))<=5.1e-5, 'Route distance mismatch')
                require('AUDIT PASSED' in exp.read(base+'.audit.txt').decode(), 'Original audit did not pass')
                results.append(dict(instance=inst, selector=selector, seed=seedstr, vehicles=r['vehicles'],
                                    distance=calculated, max_load=maxload))
            except (AssertionError,ValueError,KeyError,IndexError) as exc:
                issues.append(f'{base}: {exc}')
    print('Source ZIP SHA-256:',actual_digest)
    print('Expected solutions:',len(expected_bases),'Audited:',len(results),'Issues:',len(issues))
    if issues:
        print('First issues:','\n'.join(issues[:15]))
        raise SystemExit(1)
    print('PRIMARY / SECONDARY route counts:',sum(r['instance'] in PRIMARY for r in results),sum(r['instance'] in SECONDARY for r in results))
    print('SUCCESS: all archived final solutions feasible against original Solomon data')
    return results

if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit('Usage: python verify_solomon.py solomon-100.zip final_experiment.zip')
    verify(sys.argv[1],sys.argv[2])
