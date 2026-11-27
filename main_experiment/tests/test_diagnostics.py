"""Tracing must observe, never change, the search; the analysis must detect planted effects."""
import sys
import types
from enum import IntEnum

import numpy as np
import pytest

from analyze_trace import NCTX, heterogeneity, load, to_arrays
from contextual import constraint_context
from diagnostics import LoggingSelector, context_features, write_trace
from vrptw import (Customer, Problem, expensive_removal, greedy_repair, initial_solution,
                   random_removal, regret_repair, route_elimination, solve)


def small_problem():
    spec = [(2, 1), (4, 2), (6, 0), (-3, 2), (-5, -1), (0, -4), (3, -3), (-2, -5)]
    customers = [Customer(0, 0, 0, 0, 0, 500, 0)]
    for i, (x, y) in enumerate(spec, 1):
        customers.append(Customer(i, x, y, 3, 0, 60 + 30 * i, 5))
    return Problem("small", 8, 10, tuple(customers))


def test_features_agree_with_constraint_context():
    problem = small_problem()
    state = initial_solution(problem)
    rng = np.random.default_rng(5)
    states = [state]
    for destroy in (random_removal, expensive_removal, route_elimination):
        for repair in (greedy_repair, regret_repair):
            states.append(repair(destroy(state, rng), rng))
    for s in states:
        max_load, near_due = context_features(s)
        context = constraint_context(s)
        assert (max_load >= 0.8) == bool(context & 1)
        assert (near_due >= 0.25) == bool(context & 2)


def test_logging_selector_forwards_and_records():
    class Outcome(IntEnum):
        REJECT = 3

    class Inner:
        context_counts = [1, 2, 3, 4]

        def __init__(self):
            self.updates = []

        def __call__(self, rng, best, curr):
            return 2, 1

        def update(self, candidate, d_idx, r_idx, outcome):
            self.updates.append((d_idx, r_idx, outcome))

    state = initial_solution(small_problem())
    trace, inner = [], Inner()
    selector = LoggingSelector(inner, trace)
    assert selector(None, state, state) == (2, 1)
    selector.update(state, 2, 1, Outcome.REJECT)
    assert inner.updates == [(2, 1, Outcome.REJECT)]
    assert selector.context_counts == [1, 2, 3, 4]
    (record,) = trace
    assert record["iteration"] == 1 and (record["destroy"], record["repair"]) == (2, 1)
    assert type(record["outcome"]) is int and record["outcome"] == 3
    assert record["context"] in range(NCTX)
    assert record["vehicles_current"] == record["vehicles_candidate"] == len(state.routes)
    assert record["distance_current"] == record["distance_candidate"] == round(state.distance(), 8)


@pytest.mark.parametrize("scheme", ["random", "roulette", "contextual", "contextual_shared"])
def test_trace_does_not_change_results(scheme, monkeypatch):
    class Select:
        def __init__(self, *args):
            pass

        def __call__(self, rng, best, curr):
            return int(rng.integers(3)), int(rng.integers(2))

        def update(self, candidate, d_idx, r_idx, outcome):
            pass

    class Engine:
        def __init__(self, rng):
            self.rng, self.destroy, self.repair = rng, [], []

        def add_destroy_operator(self, op):
            self.destroy.append(op)

        def add_repair_operator(self, op):
            self.repair.append(op)

        def iterate(self, state, selector, acceptance, stop):
            best = state
            for _ in range(stop):
                d, r = selector(self.rng, best, state)
                cand = self.repair[r](self.destroy[d](state, self.rng), self.rng)
                outcome = 1 if cand.objective() < state.objective() else 3
                selector.update(cand, d, r, outcome)
                if cand.objective() <= state.objective():
                    state = cand
                if state.objective() < best.objective():
                    best = state
            return types.SimpleNamespace(best_state=best)

    modules = {name: types.ModuleType(name)
               for name in ("alns", "alns.select", "alns.accept", "alns.stop")}
    modules["alns"].ALNS = Engine
    for name in ("AlphaUCB", "RouletteWheel", "RandomSelect"):
        setattr(modules["alns.select"], name, Select)
    modules["alns.accept"].RecordToRecordTravel = lambda *a, **k: object()
    modules["alns.stop"].MaxIterations = lambda n: n
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    problem, trace = small_problem(), []
    plain = solve(problem, scheme, 7, 40)
    traced = solve(problem, scheme, 7, 40, trace=trace)
    for row in (plain, traced):
        row.pop("wall_seconds")
        row.pop("init_wall_seconds", None)
    assert plain == traced
    assert [r["iteration"] for r in trace] == list(range(1, 41))
    assert {r["outcome"] for r in trace} <= {1, 3}


def test_write_and_load_roundtrip(tmp_path):
    records = [{"iteration": i, "context": i % 4, "max_load": 0.5, "near_due_share": 0.1,
                "vehicles_current": 5, "destroy": i % 3, "repair": i % 2, "outcome": i % 4,
                "vehicles_candidate": 5 if i % 5 else "",
                "distance_current": 100.0, "distance_candidate": 99.0 if i % 5 else ""}
               for i in range(1, 21)]
    write_trace(tmp_path / "trace_x.csv", records, instance="small", customers=8,
                selector="random", seed=1)
    assert load(tmp_path, ["ucb"]) == []
    data = to_arrays(load(tmp_path, ["random"]))
    assert len(data["ctx"]) == 20 and data["runs"] == 1
    assert data["veh_cand"][4] == -1 and data["veh_cand"][0] == 5
    assert np.isnan(data["dist_cand"][4]) and data["dist_cand"][0] == 99.0
    assert set(data["phase"]) == {0, 1, 2, 3, 4}


def test_report_flags_collapsed_contexts(tmp_path, capsys):
    from analyze_trace import main

    records = [{"iteration": i, "context": 1, "max_load": 0.9, "near_due_share": 0.2,
                "vehicles_current": 5, "destroy": i % 3, "repair": i % 2, "outcome": i % 4,
                "vehicles_candidate": 5, "distance_current": 100.0,
                "distance_candidate": 100.0} for i in range(1, 201)]
    write_trace(tmp_path / "trace_a.csv", records, instance="s", customers=8,
                selector="random", seed=1)
    assert main([str(tmp_path), "--selectors", "random", "--permutations", "20"]) == 0
    assert "not testable" in capsys.readouterr().out
    assert main([str(tmp_path), "--selectors", "ucb"]) == 1


def synthetic(rng, n, effect, phase_confound=False):
    pair = rng.integers(0, 6, n)
    phase = rng.integers(0, 5, n)
    if phase_confound:
        ctx = np.where(rng.random(n) < 0.7, phase % NCTX, rng.integers(0, NCTX, n))
    else:
        ctx = rng.integers(0, NCTX, n)
    base = 1.0 + (4 - phase) * 0.5
    reward = base + effect * (ctx == pair % NCTX) + rng.normal(0, 0.5, n)
    return ctx, pair * 5 + phase, reward


def test_heterogeneity_detects_planted_context_effect():
    ctx, strata, reward = synthetic(np.random.default_rng(1), 4000, effect=1.0)
    _, p = heterogeneity(ctx, strata, reward, permutations=300, rng=np.random.default_rng(2))
    assert p < 0.01


def test_heterogeneity_null_and_phase_confound_are_not_flagged():
    for confound in (False, True):
        ctx, strata, reward = synthetic(np.random.default_rng(3), 4000, effect=0.0,
                                        phase_confound=confound)
        _, p = heterogeneity(ctx, strata, reward, permutations=300, rng=np.random.default_rng(4))
        assert p > 0.01


def test_report_displays_operator_preferences_and_real_changes(tmp_path, capsys):
    from analyze_trace import main

    records = []
    # Two contexts have different best pairs, with enough observations in each cell.
    for ctx in (0, 1):
        for pair in range(6):
            for t in range(30):
                records.append({
                    "iteration": len(records) + 1, "context": ctx,
                    "max_load": 0.5 + ctx * 0.4, "near_due_share": 0.1,
                    "vehicles_current": 5, "destroy": pair // 2, "repair": pair % 2,
                    "outcome": 0 if pair == ctx else 3,
                    "vehicles_candidate": 4 if pair == ctx else 5,
                    "distance_current": 100.0, "distance_candidate": 95.0 if pair == ctx else 100.0,
                })
    write_trace(tmp_path / "trace_test.csv", records, instance="s", customers=8,
                selector="random", seed=2)
    assert main([str(tmp_path), "--permutations", "20"]) == 0
    output = capsys.readouterr().out
    assert "ctx0: rand+greedy" in output
    assert "ctx1: rand+regret" in output
    assert "distinct context winners: 2" in output
    assert "context visits: ctx0 180 (50.0%)" in output
    assert "true candidate improvement rate" in output
    assert "vehicle reductions 60/360" in output
    assert "unchanged objective value 300/360" in output
