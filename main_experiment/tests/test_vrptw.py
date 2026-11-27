from pathlib import Path
from zipfile import ZipFile

import pytest
import numpy as np
from vrptw import (Customer, Problem, State, choices, parse_solomon, initial_solution,
                   random_removal, expensive_removal, route_elimination,
                   greedy_repair, regret_repair)
from run import load_text

DATA = Path(__file__).resolve().parents[1] / 'data' / 'toy.txt'


def fixture():
    return parse_solomon(DATA.read_text(), 'toy', 6)


def test_parse_and_feasibility():
    p = fixture()
    assert (p.fleet, p.capacity, len(p.customers)) == (4, 10, 7)
    assert p.feasible((1, 2))
    assert not p.feasible((3, 1))  # Misses the due time of customer 1.
    assert not p.feasible((1, 2, 5, 6))  # Exceeds capacity.


def test_initial_solution_complete():
    p = fixture()
    s = initial_solution(p)
    assert len(s.routes) <= 4
    assert s.objective() > 0
    assert sorted(n for route in s.routes for n in route) == list(range(1, 7))


def test_no_dropped_or_duplicate_customers():
    p = fixture()
    with pytest.raises(ValueError, match='exactly once'):
        State(p, [[1], [2]]).objective()
    with pytest.raises(ValueError, match='exactly once'):
        State(p, [[1, 1, 2, 3, 4, 5, 6]]).objective()


def test_lexicographic_weight():
    p = fixture()
    # Distance cannot overturn a one-vehicle difference in the objective.
    assert p.fleet_weight > (len(p.customers) - 1 + p.fleet) * max(map(max, p.distance)) - 1e-8


@pytest.mark.parametrize('destroy', [random_removal, expensive_removal, route_elimination])
@pytest.mark.parametrize('repair', [greedy_repair, regret_repair])
def test_destroy_repair_feasible(destroy, repair):
    s = initial_solution(fixture())
    original = [r.copy() for r in s.routes]
    rng = np.random.default_rng(2026)
    damaged = destroy(s, rng)
    assert damaged.unassigned
    assert s.routes == original
    fixed = repair(damaged, rng)
    assert not fixed.unassigned
    assert fixed.objective() > 0
    assert s.routes == original


def test_zip_loader(tmp_path):
    zip_path = tmp_path / 'sample.zip'
    with ZipFile(zip_path, 'w') as z:
        z.writestr('folder/R101.txt', DATA.read_text())
    assert 'VEHICLE' in load_text(zip_path, 'R101')
    with pytest.raises(ValueError, match='Expected one'):
        load_text(zip_path, 'C101')


def test_route_elimination_reduces_vehicles_when_feasible():
    p = Problem('wide', 4, 10, (
        Customer(0, 0, 0, 0, 0, 200, 0),
        Customer(1, 1, 0, 1, 0, 200, 0),
        Customer(2, 2, 0, 1, 0, 200, 0),
        Customer(3, 3, 0, 1, 0, 200, 0),
    ))
    original = State(p, [[1], [2, 3]])
    original.objective()
    rng = np.random.default_rng(12)
    damaged = route_elimination(original, rng)
    assert damaged.eliminate_route
    assert damaged.unassigned == [1]
    assert len(damaged.routes) == 1
    assert not any(i == len(damaged.routes) for _, i, _ in choices(damaged, 1))
    repaired = greedy_repair(damaged, rng)
    assert len(repaired.routes) == 1
    assert not repaired.eliminate_route
    assert repaired.backup is None
    assert repaired.objective() < original.objective()
    assert original.routes == [[1], [2, 3]]


@pytest.mark.parametrize('repair', [greedy_repair, regret_repair])
def test_failed_route_elimination_restores_parent(repair):
    original = initial_solution(fixture())
    assert len(original.routes) == 2
    rng = np.random.default_rng(99)
    damaged = route_elimination(original, rng)
    assert damaged.eliminate_route
    assert len(damaged.routes) == 1
    assert all(i < len(damaged.routes)
               for node in damaged.unassigned for _, i, _ in choices(damaged, node))
    restored = repair(damaged, rng)
    assert restored.routes == original.routes
    assert restored.unassigned == []
    assert not restored.eliminate_route
    assert restored.objective() == original.objective()


def test_route_elimination_single_route_falls_back_to_random_removal():
    p = Problem('wide', 2, 10, (
        Customer(0, 0, 0, 0, 0, 200, 0),
        Customer(1, 1, 0, 1, 0, 200, 0),
        Customer(2, 2, 0, 1, 0, 200, 0),
    ))
    state = State(p, [[1, 2]])
    rng = np.random.default_rng(99)
    damaged = route_elimination(state, rng)
    assert not damaged.eliminate_route
    assert damaged.unassigned
    assert greedy_repair(damaged, rng).objective() > 0
