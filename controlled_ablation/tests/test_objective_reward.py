"""Objective-based bandit rewards must preserve the existing exploration quota."""
import sys
import types

from protected_ucb import ObjectiveRewardProtectedUCB, ObjectiveRewardUCB


def setup_ucb(monkeypatch):
    module = types.ModuleType("alns.select")

    class FakeUCB:
        def __init__(self, scores, alpha, nd, nr):
            assert list(scores) == [5, 2, 0, 0]
            assert (alpha, nd, nr) == (0.5, 3, 2)
            self.updates = []

        def __call__(self, rng, best, curr):
            return 0, 0

        def update(self, candidate, d, r, outcome):
            self.updates.append((d, r, outcome))

    module.AlphaUCB = FakeUCB
    monkeypatch.setitem(sys.modules, "alns.select", module)


def state(vehicles, distance):
    return types.SimpleNamespace(routes=[[] for _ in range(vehicles)],
                                 distance=lambda: distance)


def test_reward_respects_lexicographic_objective_and_noops(monkeypatch):
    setup_ucb(monkeypatch)
    policy = ObjectiveRewardProtectedUCB()
    current = state(10, 1000)
    cases = [(state(9, 1300), 0),    # Fewer vehicles wins despite longer distance.
             (state(10, 999.9), 1),  # Same fleet, shorter route distance.
             (state(10, 1000), 3),   # No-op, even if accepted by ALNS.
             (state(10, 1001), 3),   # Accepted worsening must not be rewarded.
             (state(11, 900), 3)]    # More vehicles loses despite shorter distance.
    for candidate, expected in cases:
        choice = policy(None, current, current)
        policy.update(candidate, *choice, 2)
        assert policy.bandit.updates[-1][2] == expected
    assert policy.protected_calls == 1


def test_reward_only_control_never_forces_protection(monkeypatch):
    setup_ucb(monkeypatch)
    reward_only = ObjectiveRewardUCB()
    protected = ObjectiveRewardProtectedUCB()
    current = state(10, 1000)
    for _ in range(9):
        a = reward_only(None, current, current)
        b = protected(None, current, current)
        assert a == (0, 0)
        reward_only.update(current, *a, 2)
        protected.update(current, *b, 2)
    assert reward_only.protected_calls == 0
    assert protected.protected_calls == 3
    assert len(reward_only.bandit.updates) == len(protected.bandit.updates) == 9
    assert all(item[2] == 3 for item in reward_only.bandit.updates)


def test_new_selectors_registered_without_changing_validation_suite():
    from pathlib import Path
    run = (Path(__file__).resolve().parents[1] / "run.py").read_text()
    vrptw = (Path(__file__).resolve().parents[1] / "vrptw.py").read_text()
    assert '"objective_reward_ucb"' in run
    assert '"objective_reward_protected_ucb"' in run
    assert '"objective_reward_ucb": ObjectiveRewardUCB' in vrptw
    assert '"objective_reward_protected_ucb": ObjectiveRewardProtectedUCB' in vrptw
    assert 'schemes = ["random", "ucb", "protected_ucb", "always_protected_ucb"]' in run


def test_reward_ablation_balances_method_order(monkeypatch, tmp_path):
    import run
    calls = []

    def fake_solve(problem, selector, seed, iterations, **kwargs):
        calls.append((seed, selector))
        assert iterations == 10
        return {"instance": "toy", "customers": 6, "selector": selector,
                "seed": seed, "iterations": 10, "vehicles": 2, "distance": 30,
                "wall_seconds": 0.1, "feasible": True}

    monkeypatch.setattr(run, "solve", fake_solve)
    monkeypatch.setattr(sys, "argv", [
        "run.py", "--source", str((__import__('pathlib').Path(__file__).parent.parent / "data/toy.txt")),
        "--instance", "toy", "--customers", "6",
        "--selector", "reward_ablation", "--runs", "2",
        "--iterations", "10", "--seed", "123",
        "--out", str(tmp_path / "out.csv")])
    run.main()
    names = ["ucb", "always_protected_ucb", "objective_reward_ucb",
             "objective_reward_protected_ucb"]
    assert calls == ([(123, name) for name in names] +
                     [(124, name) for name in names[1:] + names[:1]])
