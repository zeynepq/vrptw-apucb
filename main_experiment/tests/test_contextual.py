import sys
import types
from pathlib import Path

from contextual import ContextualSelector, SharedContextualSelector, constraint_context
from vrptw import initial_solution, parse_solomon


def toy_state():
    path = Path(__file__).resolve().parents[1] / 'data' / 'toy.txt'
    return initial_solution(parse_solomon(path.read_text(), 'toy', 6))


def test_constraint_context_is_valid_without_mutation():
    state = toy_state()
    original = [r.copy() for r in state.routes]
    assert constraint_context(state) in range(4)
    assert state.routes == original


def test_contextual_selector_updates_selected_bandit(monkeypatch):
    class FakeBandit:
        def __init__(self, *args):
            self.calls = 0
            self.updates = []

        def __call__(self, rng, best, curr):
            self.calls += 1
            return 0, 1

        def update(self, candidate, destroy, repair, outcome):
            self.updates.append((destroy, repair, outcome))

    package = types.ModuleType('alns')
    select = types.ModuleType('alns.select')
    select.AlphaUCB = FakeBandit
    monkeypatch.setitem(sys.modules, 'alns', package)
    monkeypatch.setitem(sys.modules, 'alns.select', select)

    selector = ContextualSelector()
    state = toy_state()
    context = constraint_context(state)
    assert selector(None, state, state) == (0, 1)
    selector.update(state, 0, 1, 2)
    assert selector.bandits[context].calls == 1
    assert selector.bandits[context].updates == [(0, 1, 2)]
    assert sum(b.calls for b in selector.bandits) == 1
    assert sum(selector.context_counts) == 1


def test_shared_contextual_uses_shared_then_local_bandit(monkeypatch):
    class FakeBandit:
        created = []

        def __init__(self, *args):
            self.number = len(self.created)
            self.created.append(self)
            self.updates = []
            self.calls = 0

        def __call__(self, rng, best, curr):
            self.calls += 1
            return self.number, 0

        def update(self, candidate, destroy, repair, outcome):
            self.updates.append((destroy, repair, outcome))

    package = types.ModuleType('alns')
    select = types.ModuleType('alns.select')
    select.AlphaUCB = FakeBandit
    monkeypatch.setitem(sys.modules, 'alns', package)
    monkeypatch.setitem(sys.modules, 'alns.select', select)

    state = toy_state()
    selector = SharedContextualSelector()
    context = constraint_context(state)
    # Four local bandits (0-3), shared bandit (4); 3 destroy x 2 repair.
    for _ in range(12):
        assert selector(None, state, state) == (4, 0)
        selector.update(state, 0, 0, 2)
    assert selector(None, state, state) == (context, 0)
    selector.update(state, 0, 0, 1)
    assert selector.context_counts[context] == 13
    assert len(selector.shared.updates) == 13
    assert len(selector.bandits[context].updates) == 13
    assert selector.shared.calls == 12
    assert selector.bandits[context].calls == 1
    assert all(not b.updates for i, b in enumerate(selector.bandits) if i != context)


def test_shared_history_applies_to_new_context(monkeypatch):
    class FakeBandit:
        created = []

        def __init__(self, *args):
            self.index = len(self.created)
            self.created.append(self)
            self.updates = []

        def __call__(self, rng, best, curr):
            return self.index, 0

        def update(self, candidate, d_idx, r_idx, outcome):
            self.updates.append(outcome)

    package = types.ModuleType('alns')
    select = types.ModuleType('alns.select')
    select.AlphaUCB = FakeBandit
    monkeypatch.setitem(sys.modules, 'alns', package)
    monkeypatch.setitem(sys.modules, 'alns.select', select)
    import contextual

    active = [0]
    monkeypatch.setattr(contextual, 'constraint_context', lambda state: active[0])
    selector = SharedContextualSelector()
    state = toy_state()
    for _ in range(13):
        selector(None, state, state)
        selector.update(state, 0, 1, 2)
    active[0] = 1
    assert selector(None, state, state) == (4, 0)
    selector.update(state, 0, 1, 1)
    assert len(selector.shared.updates) == 14
    assert len(selector.bandits[0].updates) == 13
    assert selector.bandits[1].updates == [1]
    assert selector.context_counts == [13, 1, 0, 0]


def test_contextual_bandits_have_three_destroy_two_repair(monkeypatch):
    class FakeBandit:
        def __init__(self, scores, alpha, num_destroy, num_repair):
            self.dims = (num_destroy, num_repair)

    package = types.ModuleType('alns')
    select = types.ModuleType('alns.select')
    select.AlphaUCB = FakeBandit
    monkeypatch.setitem(sys.modules, 'alns', package)
    monkeypatch.setitem(sys.modules, 'alns.select', select)
    for klass in (ContextualSelector, SharedContextualSelector):
        selection = klass()
        assert all(b.dims == (3, 2) for b in selection.bandits)
        if isinstance(selection, SharedContextualSelector):
            assert selection.shared.dims == (3, 2)
