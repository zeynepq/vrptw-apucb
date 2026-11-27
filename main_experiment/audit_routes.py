"""Independent route feasibility audit against the original Solomon text.

Does not call vrptw.Problem.feasible/check/travel or the ALNS solver.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from math import hypot, isfinite
from pathlib import Path

from run import load_text

EPS = 1e-7
KEYS = ("instance", "customers", "selector", "seed", "iterations")


def read_solomon(text: str, customers: int):
    """Parse Solomon source independently of the solver's Problem parser."""
    section = None
    fleet = capacity = None
    points = []
    for line in text.splitlines():
        value = line.strip()
        if value.upper() in ("VEHICLE", "CUSTOMER"):
            section = value.upper()
            continue
        parts = value.split()
        if section == "VEHICLE" and fleet is None and len(parts) == 2:
            try:
                fleet, capacity = int(parts[0]), float(parts[1])
            except ValueError:
                continue
        elif section == "CUSTOMER" and len(parts) == 7:
            try:
                idx = int(parts[0])
                nums = [float(x) for x in parts[1:]]
            except ValueError:
                continue
            points.append((idx, *nums))
    if fleet is None or fleet < 1 or not isfinite(capacity) or capacity <= 0:
        raise ValueError("Invalid vehicle/capacity metadata")
    if customers < 1 or len(points) < customers + 1:
        raise ValueError("Not enough customers in source data")
    points = points[:customers + 1]
    if [p[0] for p in points] != list(range(customers + 1)):
        raise ValueError("Nonconsecutive customer IDs in source data")
    if any(not all(isfinite(v) for v in p[1:]) for p in points):
        raise ValueError("Non-finite Solomon input")
    if any(p[3] < 0 or p[4] > p[5] or p[6] < 0 for p in points):
        raise ValueError("Invalid demands, time windows or service times")
    return fleet, capacity, points


def check_routes(text: str, customers: int, routes):
    """Check a full route set; recompute Euclidean travel distances and arrival times."""
    fleet, capacity, points = read_solomon(text, customers)
    if not isinstance(routes, list) or not routes or len(routes) > fleet:
        raise ValueError("Empty/invalid route set or exceeded fleet limit")
    depot = points[0]
    total_distance = 0.0
    seen = set()
    for ridx, route in enumerate(routes, 1):
        if not isinstance(route, list) or not route:
            raise ValueError(f"Route {ridx}: empty or malformed")
        load = 0.0
        clock = max(0.0, depot[4])  # depot.ready
        prev = depot
        for node in route:
            if type(node) is not int or not 1 <= node <= customers:
                raise ValueError(f"Route {ridx}: invalid customer ID {node!r}")
            if node in seen:
                raise ValueError(f"Customer {node} visited more than once")
            seen.add(node)
            customer = points[node]
            load += customer[3]  # demand
            if load > capacity + EPS:
                raise ValueError(f"Route {ridx}: capacity exceeded")
            travel = hypot(prev[1] - customer[1], prev[2] - customer[2])
            total_distance += travel
            clock = max(clock + travel, customer[4])  # travel + waiting
            if clock > customer[5] + EPS:
                raise ValueError(f"Route {ridx}: time window missed for customer {node}")
            clock += customer[6]  # service duration
            prev = customer
        back = hypot(prev[1] - depot[1], prev[2] - depot[2])
        total_distance += back
        if clock + back > depot[5] + EPS:
            raise ValueError(f"Route {ridx}: depot closing time exceeded")
    if len(seen) != customers:
        missing = sorted(set(range(1, customers + 1)) - seen)
        raise ValueError(f"Missing customers: {missing}")
    return len(routes), total_distance


def _distance_matches(reported, actual):
    value = float(reported)
    return isfinite(value) and abs(value - actual) <= 1e-4


def _key(row):
    return (str(row["instance"]), int(row["customers"]), str(row["selector"]),
            int(row["seed"]), int(row["iterations"]))


def audit(source: Path, routes_path: Path, summary: Path | None = None):
    """Audit each exported run and, optionally, reconcile it to the ordinary CSV."""
    expected = None
    if summary is not None:
        with summary.open(newline="", encoding="utf-8") as f:
            expected = {}
            for row in csv.DictReader(f):
                key = _key(row)
                if key in expected:
                    raise ValueError(f"Duplicate summary run: {key}")
                expected[key] = row

    checked = set()
    sources = {}
    count = 0
    with routes_path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                key = _key(record)
                if key in checked:
                    raise ValueError(f"Duplicate route run: {key}")
                checked.add(key)
                instance, n, _, _, _ = key
                if instance not in sources:
                    text = load_text(source, instance)
                    sources[instance] = (text, hashlib.sha256(text.encode("utf-8")).hexdigest())
                text, digest = sources[instance]
                if record["source_sha256"] != digest:
                    raise ValueError("Solomon source hash mismatch")
                vehicles, distance = check_routes(text, n, record["routes"])
                if int(record["vehicles"]) != vehicles:
                    raise ValueError("Exported vehicle count disagrees with routes")
                if not _distance_matches(record["distance"], distance):
                    raise ValueError("Exported route distance disagrees with geometry")
                if expected is not None:
                    if key not in expected:
                        raise ValueError("Run not found in summary CSV")
                    row = expected[key]
                    if int(row["vehicles"]) != vehicles or not _distance_matches(row["distance"], distance):
                        raise ValueError("Summary CSV disagrees with audited routes")
                    if row["feasible"].lower() != "true":
                        raise ValueError("Summary CSV does not mark run feasible")
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"{routes_path}:{line_no}: {exc}") from exc
            count += 1
    if not count:
        raise ValueError("No route records to audit")
    if expected is not None and checked != set(expected):
        raise ValueError(f"Route archive missing {len(set(expected) - checked)} summary runs")
    return count


def main(argv=None):
    p = argparse.ArgumentParser(description="Independent Solomon VRPTW route audit")
    p.add_argument("--source", type=Path, default=Path("data/solomon-100.zip"))
    p.add_argument("--routes", type=Path, required=True, help="JSONL generated by run.py --routes-out")
    p.add_argument("--summary", type=Path, help="Corresponding run.py CSV; checks matching runs")
    args = p.parse_args(argv)
    try:
        n = audit(args.source, args.routes, args.summary)
    except (ValueError, OSError) as exc:
        p.exit(1, f"AUDIT FAILED: {exc}\n")
    print(f"AUDIT PASSED: {n} route sets independently checked (visits, capacity, time windows, depot, distance).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
