"""The independent checker must reject corrupt routes and mismatched outputs."""
import csv
import hashlib
import json
from pathlib import Path

import pytest

from audit_routes import audit, check_routes
from run import main
from vrptw import initial_solution, parse_solomon

DATA = Path(__file__).resolve().parents[1] / "data/toy.txt"


def valid():
    text = DATA.read_text()
    problem = parse_solomon(text, "toy", 6)
    state = initial_solution(problem)
    return text, [r.copy() for r in state.routes], state.distance()


def test_independent_checker_matches_solver_on_toy():
    text, routes, distance = valid()
    vehicles, audited_distance = check_routes(text, 6, routes)
    assert vehicles == len(routes)
    assert abs(audited_distance - distance) < 1e-10


@pytest.mark.parametrize("routes, failure", [
    ([[1, 2], [3, 4], [5]], "Missing customers"),
    ([[1, 1, 2], [3, 4], [5, 6]], "visited more than once"),
    ([[1, 2, 5, 6], [3, 4]], "capacity exceeded"),
    ([[3, 1], [2], [4], [5, 6]], "time window missed"),
    ([[1], [], [2, 3, 4, 5, 6]], "empty or malformed"),
    ([[True, 2], [3, 4], [5, 6]], "invalid customer ID"),
])
def test_corrupted_routes_are_rejected(routes, failure):
    with pytest.raises(ValueError, match=failure):
        check_routes(DATA.read_text(), 6, routes)


def test_audit_checks_source_and_csv_match(tmp_path):
    text, routes, distance = valid()
    record = {"source_sha256": hashlib.sha256(text.encode()).hexdigest(),
              "instance": "toy", "customers": 6, "selector": "random", "seed": 123,
              "iterations": 10, "vehicles": len(routes), "distance": round(distance, 5),
              "routes": routes}
    routes_file = tmp_path / "routes.jsonl"
    summary_file = tmp_path / "results.csv"
    routes_file.write_text(json.dumps(record) + "\n")
    with summary_file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*record.keys(), "feasible"])
        writer.writeheader()
        writer.writerow({**record, "feasible": "True"})
    assert audit(DATA, routes_file, summary_file) == 1

    routes_file.write_text(json.dumps({**record, "source_sha256": "wrong"}) + "\n")
    with pytest.raises(ValueError, match="source hash mismatch"):
        audit(DATA, routes_file, summary_file)

    routes_file.write_text(json.dumps({**record, "distance": distance + 3}) + "\n")
    with pytest.raises(ValueError, match="distance disagrees"):
        audit(DATA, routes_file, summary_file)

    routes_file.write_text(json.dumps({**record, "distance": float("nan")}) + "\n")
    with pytest.raises(ValueError, match="distance disagrees"):
        audit(DATA, routes_file, summary_file)

    routes_file.write_text(json.dumps(record) + "\n")  # Restore valid archive.
    with summary_file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*record.keys(), "feasible"])
        writer.writeheader()
        writer.writerow({**record, "seed": 999, "feasible": "True"})
    with pytest.raises(ValueError, match="Run not found"):
        audit(DATA, routes_file, summary_file)


def test_runner_exports_route_jsonl_without_changing_rows(tmp_path, monkeypatch):
    text, routes, dist = valid()

    def fake_solve(problem, selector, seed, iterations, trace=None, routes_out=None):
        if routes_out is not None:
            routes_out.extend([r.copy() for r in routes])
        return {"instance": "toy", "customers": 6, "selector": selector, "seed": seed,
                "iterations": iterations, "vehicles_initial": len(routes),
                "distance_initial": round(dist, 5), "vehicles": len(routes),
                "distance": round(dist, 5), "wall_seconds": 0.01,
                "feasible": True, "contexts_used": ""}

    import run
    monkeypatch.setattr(run, "solve", fake_solve)
    out = tmp_path / "results.csv"
    routes_file = tmp_path / "routes.jsonl"
    monkeypatch.setattr("sys.argv", ["run.py", "--source", str(DATA), "--instance", "toy",
                                  "--customers", "6", "--runs", "2", "--iterations", "10",
                                  "--selector", "random", "--out", str(out),
                                  "--routes-out", str(routes_file)])
    main()
    assert audit(DATA, routes_file, out) == 2
    exported = [json.loads(line) for line in routes_file.read_text().splitlines()]
    assert [r["seed"] for r in exported] == [2026, 2027]
    assert exported[0]["routes"] == routes


def test_rejects_depot_return_after_deadline():
    text = """DEMO
VEHICLE
NUMBER CAPACITY
1 10
CUSTOMER
CUST NO. XCOORD. YCOORD. DEMAND READY TIME DUE DATE SERVICE TIME
0 0 0 0 0 10 0
1 8 0 1 0 100 0
"""
    with pytest.raises(ValueError, match="depot closing time"):
        check_routes(text, 1, [[1]])
