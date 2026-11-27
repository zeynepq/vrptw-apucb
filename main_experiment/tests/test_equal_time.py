"""Time-budget mode must use ALNS's clock stop and preserve auditable output."""
import csv
import json
import sys
import types

import pytest

from audit_routes import audit
from run import main
from test_vrptw import DATA, fixture
from vrptw import solve


def install_alns(monkeypatch):
    package = types.ModuleType('alns')
    select = types.ModuleType('alns.select')
    accept = types.ModuleType('alns.accept')
    stop = types.ModuleType('alns.stop')

    class Selector:
        def __init__(self, *args):
            assert args[-2:] == (3, 2)

        def __call__(self, rng, best, current):
            return (0, 0)

        def update(self, candidate, d_idx, r_idx, outcome):
            pass

    class MaxRuntime:
        def __init__(self, seconds):
            self.seconds = seconds

    class MaxIterations:
        def __init__(self, iterations):
            self.iterations = iterations

    class Engine:
        def __init__(self, rng):
            self.destroy = []
            self.repair = []

        def add_destroy_operator(self, operator):
            self.destroy.append(operator)

        def add_repair_operator(self, operator):
            self.repair.append(operator)

        def iterate(self, initial, selector, acceptance, stopping):
            assert isinstance(stopping, MaxRuntime)
            assert stopping.seconds == 0.25
            assert len(self.destroy) == 3 and len(self.repair) == 2
            return types.SimpleNamespace(
                best_state=initial,
                statistics=types.SimpleNamespace(objectives=[1] * 8),
            )

    package.ALNS = Engine
    select.RandomSelect = select.RouletteWheel = select.AlphaUCB = Selector
    accept.RecordToRecordTravel = lambda *args, **kwargs: None
    stop.MaxRuntime = MaxRuntime
    stop.MaxIterations = MaxIterations
    for name, module in [('alns', package), ('alns.select', select),
                         ('alns.accept', accept), ('alns.stop', stop)]:
        monkeypatch.setitem(sys.modules, name, module)


def test_time_budget_uses_native_stop_and_actual_iterations(monkeypatch):
    install_alns(monkeypatch)
    record = solve(fixture(), 'random', 123, 1000, time_seconds=0.25)
    assert record['iterations'] == 7
    assert record['time_budget_seconds'] == 0.25
    assert record['acceptance_horizon_iterations'] == 1000
    with pytest.raises(ValueError, match='time_seconds'):
        solve(fixture(), 'random', 123, 1000, time_seconds=float('nan'))
    with pytest.raises(ValueError, match='time_seconds'):
        solve(fixture(), 'random', 123, 1000, time_seconds=0)


def test_cli_time_mode_exports_auditable_rows(monkeypatch, tmp_path):
    install_alns(monkeypatch)
    csv_path = tmp_path / 'out.csv'
    jsonl_path = tmp_path / 'routes.jsonl'
    monkeypatch.setattr(sys, 'argv', [
        'run.py', '--source', str(DATA), '--instance', 'toy', '--customers', '6',
        '--selector', 'random', '--runs', '2', '--iterations', '1000',
        '--time-seconds', '0.25', '--out', str(csv_path),
        '--routes-out', str(jsonl_path),
    ])
    main()
    with csv_path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    routes = [json.loads(line) for line in jsonl_path.read_text().splitlines()]
    assert len(rows) == len(routes) == 2
    assert all(int(row['iterations']) == 7 and float(row['time_budget_seconds']) == 0.25 for row in rows)
    assert all(route['iterations'] == 7 and route['acceptance_horizon_iterations'] == 1000 for route in routes)
    assert audit(DATA, jsonl_path, csv_path) == 2
