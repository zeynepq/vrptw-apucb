"""Generate the four figures referenced by the current AP-UCB main.tex.

Run: python generate_manuscript_figures.py
The file vrptw_final_22_best2_time20.zip must be in the same folder.
Only matplotlib and numpy are required. Output: generated_figures/.
The input archive and manuscript are never changed.
"""
import csv
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PRIMARY = ("C108 C109 C206 C207 C208 R108 R109 R110 R111 R112 "
           "R206 R207 R208 R209 R210 R211 RC206 RC207 RC208").split()
ALL = ("C101 C108 C109 C206 C207 C208 R101 R108 R109 R110 R111 R112 "
       "R206 R207 R208 R209 R210 R211 RC102 RC206 RC207 RC208").split()
POLICIES = ('ucb', 'random', 'always_protected_ucb')
SEEDS = range(341126, 341136)
LABELS = ('AlphaUCB', 'Random', 'AP-UCB')
COLORS = ('#b28d42', '#838383', '#1f5e78')

def load(archive):
    groups = defaultdict(dict)
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        for name in names:
            if not name.endswith('.csv') or name == 'preflight.csv':
                continue
            rowlist = list(csv.DictReader(io.StringIO(z.read(name).decode())))
            assert len(rowlist) == 1, f'Expected one record in {name}'
            row = rowlist[0]
            inst, seed, policy = row['instance'], int(row['seed']), row['selector']
            assert inst in ALL and policy in POLICIES and seed in range(341126, 341136)
            assert row['initializer'] == 'best_of_two' and int(row['customers']) == 100
            assert float(row['time_budget_seconds']) == 20
            assert int(row['acceptance_horizon_iterations']) == 1000
            assert row['feasible'] == 'True'
            audit = name.removesuffix('.csv') + '.audit.txt'
            assert audit in names and 'AUDIT PASSED' in z.read(audit).decode(), audit
            key = (inst, seed, policy)
            assert key not in groups['rows'], f'Duplicate {key}'
            groups['rows'][key] = row
        assert len(groups['rows']) == 660, f"Expected 660 runs, got {len(groups['rows'])}"
        assert all((inst, seed, policy) in groups['rows'] for inst in ALL
                   for seed in range(341126, 341136) for policy in POLICIES)
        assert 'preflight.csv' in names
        constructors = list(csv.DictReader(io.StringIO(z.read('preflight.csv').decode())))
        assert len(constructors) == 66
        groups['preflight'] = constructors
    for inst in ALL:
        initial = {(groups['rows'][(inst, seed, p)]['vehicles_initial'],
                    groups['rows'][(inst, seed, p)]['distance_initial'])
                   for seed in range(341126, 341136) for p in POLICIES}
        assert len(initial) == 1, f'Unequal starts in {inst}'
    return groups


def validate_route_records(archive, rows):
    # Check recorded solutions, not VRPTW feasibility against missing source data.
    with zipfile.ZipFile(archive) as z:
        for (inst, seed, policy), row in rows.items():
            stem = f'{inst}_best_of_two_{policy}_s{seed}'
            record = json.loads(z.read(stem + '.jsonl').decode())
            assert record['instance'] == inst and record['seed'] == seed
            assert record['selector'] == policy
            assert record['vehicles'] == int(row['vehicles'])
            assert record['iterations'] == int(row['iterations'])
            assert abs(float(record['distance']) - float(row['distance'])) < 1e-5
            assert len(record['routes']) == int(row['vehicles'])
            customers = [c for route in record['routes'] for c in route]
            assert sorted(customers) == list(range(1, 101))
            audit = z.read(stem + '.audit.txt').decode()
            assert 'AUDIT PASSED' in audit


def summary(rows, policy):
    chosen = [rows[(inst, seed, policy)] for inst in PRIMARY for seed in SEEDS]
    return dict(
        fleet=[sum(int(r[f'fleet_{t}s']) for r in chosen)/len(chosen)
               for t in (5, 10, 20)],
        iterations=sum(int(r['iterations']) for r in chosen),
        calls=sum(int(r['re_calls']) for r in chosen),
        candidates=sum(int(r['re_candidate_fleet_reductions']) for r in chosen),
        first=sum(bool(r['first_reduction_seconds']) for r in chosen),
    )


def plot_figures(summaries, folder):
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.axisbelow': True})
    x = np.asarray([5, 10, 20])
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for policy, label, color in zip(('always_protected_ucb','random','ucb'),
                                     ('AP-UCB', 'Random', 'AlphaUCB'),
                                     (COLORS[2], COLORS[1], COLORS[0])):
        ax.plot(x, summaries[policy]['fleet'], color=color, marker='o',
                markersize=4, linewidth=1.6, label=label)
    ax.set_xticks(x)
    ax.set_xlabel('ALNS elapsed time (s)')
    ax.set_ylabel('Mean fleet size (vehicles)')
    ax.set_ylim(5.92, 6.30)  # shortcut: zoomed y axis follows supplied figure; disclose truncation in caption
    ax.set_yticks(np.arange(5.95, 6.301, 0.05))
    ax.grid(axis='y', alpha=.20)
    ax.legend(frameon=False, loc='upper right', ncol=3)
    fig.tight_layout()
    fig.savefig(folder / 'fig2.png', dpi=180)
    plt.close(fig)

    rates = [100*summaries[p]['calls']/summaries[p]['iterations'] for p in POLICIES]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    bars = ax.bar(LABELS, rates, color=COLORS, width=.52)
    ax.set_ylabel('Route-elimination selection share (%)')
    ax.set_ylim(0, 40)
    ax.grid(axis='y', alpha=.20)
    for bar, value in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width()/2, value + .7, f'{value:.2f}%',
                ha='center', va='bottom')
    fig.tight_layout()
    fig.savefig(folder / 'fig3.png', dpi=180)
    plt.close(fig)

    pos = np.arange(len(POLICIES))
    candidates = [summaries[p]['candidates'] for p in POLICIES]
    first = [summaries[p]['first'] for p in POLICIES]
    fig, ax = plt.subplots(figsize=(7.3, 4.3))
    left = ax.bar(pos - .16, candidates, width=.32, color=COLORS[2],
                  label='Fleet-reducing RE candidates')
    right = ax.bar(pos + .16, first, width=.32, color='#aaaaaa',
                   label='Runs with first fleet reduction')
    for bar in (*left, *right):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+.9,
                f'{bar.get_height():.0f}', ha='center', va='bottom')
    ax.set_xticks(pos, LABELS)
    ax.set_ylim(0, 84)
    ax.set_ylabel('Count across 190 runs')
    ax.grid(axis='y', alpha=.2)
    ax.legend(loc='upper left', frameon=False)
    fig.tight_layout()
    fig.savefig(folder / 'fig4.png', dpi=180)
    plt.close(fig)


def architecture(output):
    fig, ax = plt.subplots(figsize=(11.8, 5.2))
    ax.set(xlim=(0, 12), ylim=(0, 5.6))
    ax.axis('off')
    nodes = [
        (0.3, 3.6, 'Feasible initial solution', 'Best-of-two initializer', False),
        (4.5, 3.6, 'Operator-pair selection', 'AP-UCB: protected RE every third call', True),
        (8.7, 3.6, 'Destroy and repair', 'Fixed 3 × 2 operator portfolio', False),
        (8.7, 1.1, 'Evaluate and accept', 'Feasibility + common RRT rule', False),
        (4.5, 1.1, 'Update AlphaUCB history', 'All trials share reward statistics', False),
        (0.3, 1.1, 'Update best solution', 'Fleet size, then distance', False),
    ]
    for x, y, heading, detail, selected in nodes:
        ax.add_patch(FancyBboxPatch(
            (x, y), 3, 1, boxstyle='round,pad=0.08',
            linewidth=1.4, edgecolor='#1f5e78' if selected else '#b8c4ce',
            facecolor='#e4f1f6' if selected else '#f4f6f8'))
        ax.text(x + 1.5, y + .66, heading, ha='center', va='center',
                fontsize=10, weight='bold')
        ax.text(x + 1.5, y + .30, detail, ha='center', va='center', fontsize=8.6)

    def connect(a, b, color='#667681', rad=0):
        ax.add_patch(FancyArrowPatch(
            a, b, arrowstyle='-|>', mutation_scale=14, linewidth=1.6,
            color=color, connectionstyle=f'arc3,rad={rad}'))

    connect((3.4, 4.1), (4.4, 4.1))
    connect((7.6, 4.1), (8.6, 4.1))
    connect((10.2, 3.5), (10.2, 2.25))
    connect((8.6, 1.6), (7.6, 1.6))
    connect((4.4, 1.6), (3.4, 1.6))
    connect((1.8, 2.20), (4.42, 3.72), '#1f5e78', -.30)
    ax.text(2.45, 2.91, 'next ALNS iteration', color='#1f5e78', fontsize=8.8)
    ax.text(6, 5.1, 'Shared ALNS architecture and protected operator selection',
            ha='center', fontsize=13, weight='bold')
    ax.text(6, .28,
            'RE = route elimination; RRT = record-to-record travel. Protected trials update the same AlphaUCB learner.',
            ha='center', fontsize=8.7, color='#58616d')
    fig.savefig(output / 'fig1_architecture.pdf', bbox_inches='tight')
    fig.savefig(output / 'fig1_architecture.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    folder = Path(__file__).resolve().parent
    archive = folder.parent / 'results' / 'vrptw_final_22_best2_time20.zip'
    if not archive.is_file():
        raise SystemExit(f'Missing original experiment archive: {archive}')
    data = load(archive)
    rows = data['rows']
    validate_route_records(archive, rows)
    summaries = {policy: summary(rows, policy) for policy in POLICIES}
    assert [summaries[p]['candidates'] for p in POLICIES] == [15, 55, 70]
    assert [summaries[p]['first'] for p in POLICIES] == [49, 63, 70]
    assert [round(100 * summaries[p]['calls'] / summaries[p]['iterations'], 2)
            for p in POLICIES] == [5.77, 32.80, 33.88]
    assert [round(summaries[p]['fleet'][-1], 4) for p in POLICIES] == [6.1316, 6.0421, 5.9842]
    out = folder / 'generated_figures'
    out.mkdir(exist_ok=True)
    architecture(out)
    plot_figures(summaries, out)
    print('Verified 660 runs and the values reported for Figures 2–4.')
    print('Output directory:', out)
    print('fig1_architecture.pdf, fig2.png, fig3.png, fig4.png')

if __name__ == "__main__":
    main()
