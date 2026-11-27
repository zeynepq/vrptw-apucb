"""Pre-registered time observations and balanced four-policy runner."""
import csv
import sys
from types import SimpleNamespace

import pytest

from diagnostics import AnytimeStop, CountingSelector
from run import main
from test_vrptw import DATA


def test_anytime_observation_and_rare_destroy_counts(monkeypatch):
    import diagnostics

    moments = iter([100, 105.1, 110.2, 120.3])
    monkeypatch.setattr(diagnostics, 'perf_counter', lambda: next(moments))

    class Selector:
        def __call__(self, rng, best, curr):
            return 2, 0

        def update(self, candidate, d_idx, r_idx, outcome):
            pass

    counts = CountingSelector(Selector(), initial_vehicles=5)
    stop = AnytimeStop(lambda *args: False, 5, counts)
    fleet5 = SimpleNamespace(routes=[[] for _ in range(5)])
    fleet4 = SimpleNamespace(routes=[[] for _ in range(4)])
    counts(None, fleet5, fleet5)
    counts.update(fleet4, 2, 0, 0)
    assert not stop(None, fleet5, fleet5)
    counts(None, fleet5, fleet5)
    stop(None, fleet5, fleet5)
    counts(None, fleet5, fleet5)
    stop(None, fleet4, fleet4)
    counts(None, fleet4, fleet4)
    stop(None, fleet4, fleet4)

    assert counts.calls == counts.re_calls == 4
    assert counts.re_calls_before_first_reduction == 3
    assert counts.re_candidate_fleet_reductions == 1
    assert stop.fleet_at == {5: 5, 10: 4, 20: 4}
    assert stop.first_reduction_iteration == 3
    assert stop.first_reduction_seconds == pytest.approx(10.2)


def test_validation_group_rotates_methods_and_seeds(monkeypatch, tmp_path):
    import run
    called = []

    def fake_solve(problem, selector, seed, iterations, **kwargs):
        called.append((seed, selector))
        assert kwargs['time_seconds'] == 20
        assert kwargs['anytime'] == {}
        assert iterations == 1000
        return {'instance': 'toy', 'customers': 6, 'selector': selector,
                'seed': seed, 'iterations': 3, 'vehicles': 2, 'distance': 20,
                'wall_seconds': 20.01, 'fleet_5s': 3, 'fleet_10s': 2,
                'fleet_20s': 2}

    monkeypatch.setattr(run, 'solve', fake_solve)
    output = tmp_path / 'out.csv'
    monkeypatch.setattr(sys, 'argv', [
        'run.py', '--source', str(DATA), '--instance', 'toy', '--customers', '6',
        '--selector', 'validation', '--runs', '2', '--iterations', '1000',
        '--time-seconds', '20', '--anytime', '--seed', '44', '--out', str(output),
    ])
    main()
    names = ['random', 'ucb', 'protected_ucb', 'always_protected_ucb']
    assert called == ([(44, name) for name in names] +
                      [(45, name) for name in names[1:] + names[:1]])
    with output.open(newline='') as f:
        assert len(list(csv.DictReader(f))) == 8


def test_anytime_requires_time_budget(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['run.py', '--anytime'])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


def test_anytime_fields_are_connected_to_solver(monkeypatch):
    """The ALNS engine must receive both lightweight observers, not just unit classes."""
    from test_equal_time import install_alns
    from test_vrptw import fixture
    import diagnostics
    import vrptw

    install_alns(monkeypatch)
    fake_times = iter([0, 5.2, 10.4, 20.2])
    monkeypatch.setattr(diagnostics, 'perf_counter', lambda: next(fake_times))
    from alns import stop as stop_module
    from alns import ALNS as OriginalEngine
    stop_module.MaxRuntime.__call__ = lambda self, *args: False

    class Engine(OriginalEngine):
        def iterate(self, initial, selector, acceptance, stopping):
            assert isinstance(stopping, AnytimeStop)
            stopping(None, initial, initial)
            for _ in range(3):
                d_idx, r_idx = selector(None, initial, initial)
                selector.update(initial, d_idx, r_idx, 2)
                stopping(None, initial, initial)
            return SimpleNamespace(best_state=initial,
                                   statistics=SimpleNamespace(objectives=[0] * 4))

    monkeypatch.setattr(sys.modules['alns'], 'ALNS', Engine)
    data = {}
    row = vrptw.solve(fixture(), 'protected_ucb', 42, 1000,
                      time_seconds=20, anytime=data)
    assert row['iterations'] == 3
    assert row['re_calls'] >= 1
    assert row['re_candidate_fleet_reductions'] == 0
    assert [row[f'fleet_{t}s'] for t in (5, 10, 20)] == [row['vehicles_initial']] * 3
    assert row['first_reduction_seconds'] is None
