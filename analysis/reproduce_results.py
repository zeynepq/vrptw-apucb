"""Recompute fleet endpoints, matched comparisons and ablation trace counts."""
import csv
import io
import sys
import zipfile
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
from verify_solomon import PRIMARY, SECONDARY, SELECTORS, SEEDS
from verify_ablation import INSTANCES, POLICIES, SEEDS as ABLATION_SEEDS, verify

ROOT = Path(__file__).resolve().parents[1]


def compare(rows, instances, seeds, target, controls):
    lookup = {(r['instance'], int(r['seed']), r['selector']): r for r in rows}
    assert len(lookup)==len(rows)
    results=[]
    for control in controls:
        pairs=[(lookup[i,s,target],lookup[i,s,control]) for i in instances for s in seeds]
        a=np.array([int(x['vehicles']) for x,y in pairs]); b=np.array([int(y['vehicles']) for x,y in pairs])
        # Integer fleet totals avoid floating-point artifacts in signed-rank ties.
        d=(a-b).reshape(len(instances),len(seeds)).sum(axis=1)
        wins=np.sign(d)
        p=wilcoxon(d,zero_method='wilcox',alternative='two-sided',method='approx').pvalue if np.any(d) else 1.0
        rng=np.random.default_rng(2026)
        ci=np.quantile(rng.choice(d/len(seeds),size=(20000,len(d)),replace=True).mean(axis=1),[.025,.975])
        obj=lambda r:(int(r['vehicles']),float(r['distance']))
        lex=[-1 if obj(x)<obj(y) else 1 if obj(x)>obj(y) else 0 for x,y in pairs]
        same=[float(x['distance'])-float(y['distance']) for x,y in pairs if x['vehicles']==y['vehicles']]
        results.append(p)
        print(f'{target} vs {control}: fleet {a.mean():.4f} vs {b.mean():.4f}; difference {((a-b).mean()):.4f}; CI {ci}; instance W/T/L {sum(wins<0)}/{sum(wins==0)}/{sum(wins>0)}; p={p:.6g}; lex W/T/L {lex.count(-1)}/{lex.count(0)}/{lex.count(1)}; equal-fleet distance difference {np.mean(same) if same else float("nan"):.4f} (n={len(same)})')
    order=np.argsort(results); adjusted=np.empty(len(results)); adjusted[order]=np.minimum(1,np.maximum.accumulate(np.asarray(results)[order]*np.arange(len(results),0,-1)))
    print('Holm-adjusted p-values:',dict(zip(controls,adjusted)))


def main(source):
    with zipfile.ZipFile(ROOT/'results/vrptw_final_22_best2_time20.zip') as z:
        rows=[r for n in z.namelist() if n.endswith('.csv') and n!='preflight.csv' for r in csv.DictReader(io.StringIO(z.read(n).decode()))]
    assert len(rows)==660
    print('Primary 19:'); compare(rows,PRIMARY,SEEDS,'always_protected_ucb',['ucb','random'])
    print('All 22:'); compare(rows,PRIMARY+SECONDARY,SEEDS,'always_protected_ucb',['ucb','random'])
    rows=verify(source,ROOT/'results/followup_controlled_exploration_full.zip')
    print('Ablation 56:'); compare(rows,INSTANCES,ABLATION_SEEDS,POLICIES[0],[POLICIES[1]])
    for policy in POLICIES:
        subset=[r for r in rows if r['selector']==policy]
        print(policy,'RE reducing candidates:',sum(r['re_candidate_fleet_reductions'] for r in subset),'mean ALNS time:',np.mean([float(r['wall_seconds']) for r in subset]))
    for prefix in ('C','R','RC'):
        ids=[i for i in INSTANCES if i.rstrip('0123456789')==prefix]
        means=[np.mean([int(r['vehicles']) for r in rows if r['instance'] in ids and r['selector']==p]) for p in POLICIES]
        print(prefix,'fleet difference:',means[0]-means[1])
    assert [round(np.mean([int(r['vehicles']) for r in rows if r['selector']==p]),4) for p in POLICIES]==[7.8964,7.9571]
    assert [sum(r['re_candidate_fleet_reductions'] for r in rows if r['selector']==p) for p in POLICIES]==[230,193]

if __name__=='__main__':
    if len(sys.argv)!=2: sys.exit('Usage: python analysis/reproduce_results.py SOLOMON_ZIP')
    main(sys.argv[1])
