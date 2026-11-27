"""Only the time-dependent protected exposure changes; all UCB updates survive."""
import sys
import types
from unittest.mock import patch

import pytest
from protected_ucb import TimeTaperedUCB


def test_time_tapered_policy_stays_protected_but_reduces_late_quota(monkeypatch):
    module = types.ModuleType("alns.select")

    class FakeUCB:
        def __init__(self, scores, alpha, nd, nr):
            assert (alpha, nd, nr) == (0.5, 3, 2)
            self.updates = []

        def __call__(self, rng, best, curr):
            return 0, 0

        def update(self, candidate, d, r, outcome):
            self.updates.append((d, r, outcome))

    module.AlphaUCB = FakeUCB
    monkeypatch.setitem(sys.modules, 'alns.select', module)
    start = types.SimpleNamespace(routes=[None]*10)
    reduced = types.SimpleNamespace(routes=[None]*9)
    with patch('time.perf_counter', return_value=0):
        policy = TimeTaperedUCB(20)
        first = [policy(None, start, start) for _ in range(6)]
    with patch('time.perf_counter', return_value=11):
        late = [policy(None, reduced, start) for _ in range(12)]
    assert [i for i, a in enumerate(first, start=1) if a[0]==2] == [3, 6]
    assert [i for i, a in enumerate(late, start=7) if a[0]==2] == [12,18]
    assert [a[1] for a in first+late if a[0]==2] == [0,1,0,1]
    for a in first+late:
        policy.update(start,*a, 2)
    assert len(policy.bandit.updates)==18
    assert policy.protected_calls==4


def test_one_route_and_budget_validation(monkeypatch):
    with pytest.raises(ValueError):
        TimeTaperedUCB(None)
    with pytest.raises(ValueError):
        TimeTaperedUCB(0)
    module=types.ModuleType('alns.select')
    class FakeUCB:
        def __init__(self,*args): pass
        def __call__(self,*args): return 0,0
    module.AlphaUCB=FakeUCB
    monkeypatch.setitem(sys.modules,'alns.select',module)
    policy=TimeTaperedUCB(20)
    one=types.SimpleNamespace(routes=[None])
    with patch('time.perf_counter',return_value=0):
        assert [policy(None,one,one) for _ in range(6)]==[(0,0)]*6
    assert policy.protected_calls==0


def test_cli_and_solver_register_new_policy():
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    assert '"time_tapered_ucb"' in (root/'run.py').read_text()
    assert '"time_tapered_ucb": lambda: TimeTaperedUCB(time_seconds)' in (root/'vrptw.py').read_text()
