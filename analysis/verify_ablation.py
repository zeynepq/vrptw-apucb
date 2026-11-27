"""Independently verify all fixed-iteration archived routes and operator traces."""
import csv
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path
from verify_solomon import EXPECTED, parse_solomon, check_one, require

INSTANCES = ('C101 C102 C103 C104 C105 C106 C107 C108 C109 C201 C202 C203 C204 C205 C206 C207 C208 '
             'R101 R102 R103 R104 R105 R106 R107 R108 R109 R110 R111 R112 '
             'R201 R202 R203 R204 R205 R206 R207 R208 R209 R210 R211 '
             'RC101 RC102 RC103 RC104 RC105 RC106 RC107 RC108 '
             'RC201 RC202 RC203 RC204 RC205 RC206 RC207 RC208').split()
POLICIES = ('controlled_ucb', 'protected_random')
SEEDS = range(441126, 441136)


def verify(source, archive):
    require(hashlib.sha256(Path(source).read_bytes()).hexdigest() == EXPECTED, 'Source checksum mismatch')
    records = []
    with zipfile.ZipFile(source) as data, zipfile.ZipFile(archive) as z:
        require(z.testzip() is None, 'Corrupt ZIP')
        files = [n for n in z.namelist() if not n.endswith('/')]
        require(len(files) == len(set(files)) == 4480, 'Unexpected archive file count or duplicates')
        root = 'results/followup_controlled_exploration_full/'
        expected = set()
        for inst in INSTANCES:
            raw = data.read(f'In/{inst.lower()}.txt')
            (fleet, capacity), nodes = parse_solomon(raw)
            for seed in SEEDS:
                starts = set()
                for policy in POLICIES:
                    base = root + f'{inst}_{policy}_s{seed}'
                    trace = root + f'traces/trace_{inst}_100_best_of_two_{policy}_{seed}.csv'
                    expected.update([base+'.csv', base+'.jsonl', base+'.audit.txt', trace])
                    rows = list(csv.DictReader(io.StringIO(z.read(base+'.csv').decode())))
                    routes = z.read(base+'.jsonl').decode().splitlines()
                    require(len(rows)==len(routes)==1, base)
                    c, r = rows[0], json.loads(routes[0])
                    for field, value in [('instance',inst),('selector',policy),('seed',seed),('customers',100),('iterations',600),('initializer','best_of_two')]:
                        require(str(c[field])==str(r[field])==str(value), (base,field))
                    require(r['source_sha256']==hashlib.sha256(raw).hexdigest(), base)
                    require(c['feasible']=='True' and z.read(base+'.audit.txt').startswith(b'AUDIT PASSED'),base)
                    require(int(c['vehicles'])==r['vehicles']==len(r['routes']),base)
                    distance,_ = check_one(r['routes'],nodes,capacity,fleet)
                    require(abs(distance-float(c['distance']))<=5.1e-5 and abs(distance-r['distance'])<=5.1e-5,base)
                    starts.add((c['vehicles_initial'],c['distance_initial']))
                    selections=list(csv.DictReader(io.StringIO(z.read(trace).decode())))
                    require(len(selections)==600,trace)
                    pairs=Counter(); reductions=0
                    for i,t in enumerate(selections,1):
                        require((t['instance'],t['selector'],int(t['seed']),int(t['customers']),int(t['iteration']))==(inst,policy,seed,100,i),trace)
                        d,b=int(t['destroy']),int(t['repair'])
                        require(d in range(3) and b in range(2),trace)
                        require((d==2)==(i%3==0),trace)
                        if d==2:
                            require(b==(i//3-1)%2,trace)
                            pairs[b]+=1
                            reductions+=int(int(t['vehicles_candidate'])<int(t['vehicles_current']))
                    require(pairs=={0:100,1:100},trace)
                    records.append(dict(c,re_candidate_fleet_reductions=reductions))
                require(len(starts)==1,(inst,seed))
        require(set(files)==expected,'Unexpected archive members')
    print(f'Independent audit: {len(records)} feasible final routes; {len(records)*600} trace rows verified.')
    return records

if __name__=='__main__':
    if len(sys.argv)!=3:
        sys.exit('Usage: python verify_ablation.py SOLOMON_ZIP ABLATION_ZIP')
    verify(*sys.argv[1:])
