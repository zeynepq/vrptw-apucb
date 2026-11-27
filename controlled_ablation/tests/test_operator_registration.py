"""Selector and operator wiring with a small stand-in for unavailable ALNS package."""
import sys
import types

import pytest

from vrptw import initial_solution, solve
from test_vrptw import fixture


@pytest.mark.parametrize('scheme', ['random', 'roulette', 'ucb', 'contextual', 'contextual_shared', 'protected_ucb', 'always_protected_ucb'])
def test_all_selectors_can_use_route_elimination(scheme, monkeypatch):
    select = types.ModuleType('alns.select')
    accept = types.ModuleType('alns.accept')
    stop = types.ModuleType('alns.stop')
    pkg = types.ModuleType('alns')

    class Select:
        def __init__(self, *args):
            assert args[-2:] == (3, 2)

        def __call__(self, rng, best, curr):
            return 2, 1  # Newly registered destroy, existing regret repair.

        def update(self, candidate, d_idx, r_idx, outcome):
            assert (d_idx, r_idx) == (2, 1)

    class Engine:
        def __init__(self, rng):
            self.rng = rng
            self.destroy = []
            self.repair = []

        def add_destroy_operator(self, op):
            self.destroy.append(op)

        def add_repair_operator(self, op):
            self.repair.append(op)

        def iterate(self, state, selector, acceptance, stop_condition):
            assert len(self.destroy) == 3
            assert len(self.repair) == 2
            assert self.destroy[2].__name__ == 'route_elimination'
            d_idx, r_idx = selector(self.rng, state, state)
            damaged = self.destroy[d_idx](state, self.rng)
            restored = self.repair[r_idx](damaged, self.rng)
            restored.objective()  # Complete and feasible, whether restored or improved.
            selector.update(restored, d_idx, r_idx, 1)
            return types.SimpleNamespace(best_state=restored)

    pkg.ALNS = Engine
    select.AlphaUCB = Select
    select.RouletteWheel = Select
    select.RandomSelect = Select
    accept.RecordToRecordTravel = lambda *args, **kwargs: object()
    stop.MaxIterations = lambda n: n
    for name, module in [('alns', pkg), ('alns.select', select),
                         ('alns.accept', accept), ('alns.stop', stop)]:
        monkeypatch.setitem(sys.modules, name, module)

    routes = []
    result = solve(fixture(), scheme, 2026, 10, routes_out=routes)
    assert len(routes) == result["vehicles"]
    assert result['feasible']
    assert result['selector'] == scheme
