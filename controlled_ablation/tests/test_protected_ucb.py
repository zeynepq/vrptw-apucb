"""Protecting a rare high-value operator must not alter the ALNS update path."""
import sys
import types

from protected_ucb import ProtectedUCB


def fake_alns(monkeypatch):
    module = types.ModuleType("alns.select")

    class FakeUCB:
        def __init__(self, scores, alpha, nd, nr):
            assert nd == 3 and nr == 2
            self.updates = []

        def __call__(self, rng, best, curr):
            return 0, 0

        def update(self, candidate, d, r, outcome):
            self.updates.append((d, r, outcome))

    module.AlphaUCB = FakeUCB
    monkeypatch.setitem(sys.modules, "alns.select", module)


def state(n):
    return types.SimpleNamespace(routes=[[] for _ in range(n)])


def test_exposure_until_first_vehicle_reduction(monkeypatch):
    fake_alns(monkeypatch)
    policy = ProtectedUCB()
    curr, best = state(10), state(10)
    actions = []
    for i in range(9):
        pair = policy(None, best, curr)
        actions.append(pair)
        policy.update(curr, *pair, 2)
    assert actions == [(0, 0), (0, 0), (2, 0), (0, 0), (0, 0), (2, 1),
                       (0, 0), (0, 0), (2, 0)]
    assert policy.bandit.updates == [(d, r, 2) for d, r in actions]
    assert policy.protected_calls == 3

    # After the first fleet reduction, the ordinary AlphaUCB owns every call.
    best = state(9)
    for _ in range(6):
        pair = policy(None, best, curr)
        assert pair == (0, 0)
        policy.update(curr, *pair, 3)
    assert policy.protected_calls == 3
    assert len(policy.bandit.updates) == 15


def test_single_route_disables_protection(monkeypatch):
    fake_alns(monkeypatch)
    policy = ProtectedUCB()
    for _ in range(6):
        assert policy(None, state(1), state(1)) == (0, 0)
        policy.update(state(1), 0, 0, 2)
    assert policy.protected_calls == 0


def test_selector_exposed_in_runner():
    # Guards the caller interface without installing the optional ALNS dependency.
    from pathlib import Path
    source = (Path(__file__).resolve().parents[1] / 'run.py').read_text()
    solver = (Path(__file__).resolve().parents[1] / 'vrptw.py').read_text()
    assert '"protected_ucb"' in source
    assert '"always_protected_ucb"' in source
    assert '"always_protected_ucb": AlwaysProtectedUCB' in solver
    assert '"protected_ucb": ProtectedUCB' in solver


def test_always_protected_keeps_exposure_after_fleet_reduction(monkeypatch):
    from protected_ucb import AlwaysProtectedUCB

    fake_alns(monkeypatch)
    conditional = ProtectedUCB()
    continuous = AlwaysProtectedUCB()
    start, improved = state(10), state(9)
    for i in range(12):
        best = start if i < 6 else improved
        expected = (2, ((i // 3) % 2)) if i in (2, 5) else (0, 0)
        assert conditional(None, best, start) == expected
        actual = continuous(None, best, start)
        if (i + 1) % 3 == 0:
            assert actual == (2, (i // 3) % 2)
        else:
            assert actual == (0, 0)
        conditional.update(start, *expected, 2)
        continuous.update(start, *actual, 2)

    assert conditional.protected_calls == 2
    assert continuous.protected_calls == 4
    assert len(conditional.bandit.updates) == len(continuous.bandit.updates) == 12


def test_always_protected_single_route_never_forces(monkeypatch):
    from protected_ucb import AlwaysProtectedUCB

    fake_alns(monkeypatch)
    policy = AlwaysProtectedUCB()
    for _ in range(6):
        assert policy(None, state(1), state(1)) == (0, 0)
    assert policy.protected_calls == 0
