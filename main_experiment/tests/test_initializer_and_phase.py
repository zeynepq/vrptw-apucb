"""Focused checks for the two new experimental controls."""
from types import ModuleType
import sys

import pytest
from vrptw import Customer, Problem, initial_solution, solomon_i1_solution, best_of_two_solution


def problem():
    nodes = [Customer(0, 0, 0, 0, 0, 1000, 0)]
    nodes.extend(Customer(i, i * 2, i % 3, 1, 0, 1000, 0) for i in range(1, 7))
    return Problem('toy', 6, 3, tuple(nodes))


def test_i1_is_feasible_deterministic_and_respects_capacity():
    p = problem()
    first = solomon_i1_solution(p)
    p.check(first.routes)
    assert first.routes == solomon_i1_solution(p).routes
    assert len(first.routes) >= 2
    assert len(initial_solution(p).routes) >= 2


def test_i1_fails_loudly_if_the_fleet_is_insufficient():
    p = problem()
    p.fleet = 1
    with pytest.raises(ValueError, match='more than the available fleet'):
        solomon_i1_solution(p)


def test_two_stage_timing_and_update(monkeypatch):
    import two_stage

    class DummyBandit:
        def __init__(self, scores, alpha, destroys, repairs):
            assert (destroys, repairs) == (2, 2)
            self.updates = []
        def __call__(self, rng, best, curr):
            return 1, 1
        def update(self, candidate, d_idx, r_idx, outcome):
            self.updates.append((d_idx, r_idx, outcome))

    alns = ModuleType('alns')
    select = ModuleType('alns.select')
    select.AlphaUCB = DummyBandit
    monkeypatch.setitem(sys.modules, 'alns', alns)
    monkeypatch.setitem(sys.modules, 'alns.select', select)
    moments = iter([100.0, 104.99, 105.0, 118.0])
    monkeypatch.setattr(two_stage, 'perf_counter', lambda: next(moments))
    policy = two_stage.TwoStageUCB(20.0)
    assert policy(None, None, None) == (2, 0)
    policy.update(None, 2, 0, 0)
    assert policy(None, None, None) == (2, 1)
    assert policy(None, None, None) == (1, 1)
    policy.update(None, 1, 1, 2)
    assert policy(None, None, None) == (1, 1)
    assert policy.bandit.updates == [(1, 1, 2)]


def test_two_stage_requires_positive_time_budget():
    from two_stage import TwoStageUCB
    for seconds in (None, 0, -1, float('nan')):
        with pytest.raises(ValueError, match='positive'):
            TwoStageUCB(seconds)


def test_best_of_two_is_feasible_deterministic_and_lexicographically_best():
    p = problem()
    greedy, i1 = initial_solution(p), solomon_i1_solution(p)
    best = best_of_two_solution(p)
    p.check(best.routes)
    assert (len(best.routes), best.distance()) == min(
        (len(greedy.routes), greedy.distance()),
        (len(i1.routes), i1.distance()),
    )
    assert best.routes == best_of_two_solution(p).routes


def test_best_of_two_keeps_greedy_if_i1_is_worse(monkeypatch):
    p = problem()
    candidates = sorted((initial_solution(p), solomon_i1_solution(p)),
                        key=lambda state: (len(state.routes), state.distance()))
    import vrptw
    monkeypatch.setattr(vrptw, "initial_solution", lambda _: candidates[0])
    monkeypatch.setattr(vrptw, "solomon_i1_solution", lambda _: candidates[1])
    assert best_of_two_solution(p) is candidates[0]
