"""Trace-only diagnostics for operator selectors.

`LoggingSelector` wraps any selector, forwards every call unchanged and appends one record per
iteration: the constraint context the selector faced, the continuous features behind it, the
chosen operator pair and the ALNS outcome. It never touches the RNG or the state, so a run with
tracing is identical to a run without it.
"""
from __future__ import annotations

import csv
from time import perf_counter
from pathlib import Path

TRACE_FIELDS = ["iteration", "context", "max_load", "near_due_share", "vehicles_current",
                "destroy", "repair", "outcome", "vehicles_candidate",
                "distance_current", "distance_candidate"]


def context_features(state):
    """Continuous inputs of `contextual.constraint_context`.

    Returns (largest route load / capacity, share of customers served near their due time).
    The thresholds used by constraint_context are 0.8 and 0.25.
    """
    problem = state.problem
    n_customers = sum(map(len, state.routes))
    if n_customers == 0:
        return 0.0, 0.0
    max_load = max((sum(problem.customers[node].demand for node in route)
                    for route in state.routes), default=0.0) / problem.capacity
    near_due = 0
    for route in state.routes:
        clock = max(0.0, problem.customers[0].ready)
        previous = 0
        for node in route:
            customer = problem.customers[node]
            clock = max(clock + problem.distance[previous][node], customer.ready)
            near_due += clock >= customer.due - 0.25 * max(customer.due - customer.ready, 1)
            clock += customer.service
            previous = node
    return max_load, near_due / n_customers


class LoggingSelector:
    """Pass-through wrapper that records (context, operator, outcome) for every iteration."""

    def __init__(self, inner, trace: list):
        self._inner = inner
        self.trace = trace
        self._pending = None
        self._iteration = 0

    def __call__(self, rng, best, curr):
        from contextual import constraint_context

        choice = self._inner(rng, best, curr)
        d_idx, r_idx = choice
        max_load, near_due = context_features(curr)
        self._iteration += 1
        self._pending = {
            "iteration": self._iteration,
            "context": constraint_context(curr),
            "max_load": round(max_load, 6),
            "near_due_share": round(near_due, 6),
            "vehicles_current": len(curr.routes),
            "distance_current": round(curr.distance(), 8),
            "destroy": int(d_idx),
            "repair": int(r_idx),
        }
        return choice

    def update(self, candidate, d_idx, r_idx, outcome):
        record, self._pending = self._pending, None
        if record is not None:
            routes = getattr(candidate, "routes", None)
            record["outcome"] = int(outcome)
            record["vehicles_candidate"] = len(routes) if routes is not None else ""
            record["distance_candidate"] = round(candidate.distance(), 8) if routes is not None else ""
            self.trace.append(record)
        self._inner.update(candidate, d_idx, r_idx, outcome)

    def __getattr__(self, name):
        # Only called for attributes not found on the wrapper (e.g. context_counts).
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)


def write_trace(path, rows, **meta):
    """Write trace rows to CSV, prefixing each row with the constant `meta` columns."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[*meta, *TRACE_FIELDS])
        writer.writeheader()
        for row in rows:
            writer.writerow({**meta, **row})


class CountingSelector:
    """Cheap operator-use counters; no context calculation or per-iteration file I/O."""

    def __init__(self, inner, initial_vehicles):
        self.inner = inner
        self.initial_vehicles = initial_vehicles
        self.calls = 0
        self.re_calls = 0
        self.re_calls_before_first_reduction = 0
        self.re_candidate_fleet_reductions = 0
        self._current_vehicles = None

    def __call__(self, rng, best, curr):
        d_idx, r_idx = self.inner(rng, best, curr)
        self.calls += 1
        if d_idx == 2:  # Registered route-elimination operator.
            self.re_calls += 1
            self.re_calls_before_first_reduction += len(best.routes) >= self.initial_vehicles
        self._current_vehicles = len(curr.routes)
        return d_idx, r_idx

    def update(self, candidate, d_idx, r_idx, outcome):
        if d_idx == 2 and len(candidate.routes) < self._current_vehicles:
            self.re_candidate_fleet_reductions += 1
        self.inner.update(candidate, d_idx, r_idx, outcome)


class AnytimeStop:
    """Observe elapsed time and incumbent fleet at ALNS's normal stop checks."""

    def __init__(self, inner, initial_vehicles, selector, checkpoints=(5, 10, 20)):
        self.inner = inner
        self.initial_vehicles = initial_vehicles
        self.selector = selector
        self.checkpoints = checkpoints
        self.started = None
        self.first_reduction_seconds = None
        self.first_reduction_iteration = None
        self.fleet_at = {}

    def __call__(self, rng, best, current):
        now = perf_counter()
        if self.started is None:
            self.started = now
        elapsed = now - self.started
        fleet = len(best.routes)
        if fleet < self.initial_vehicles and self.first_reduction_seconds is None:
            self.first_reduction_seconds = elapsed
            self.first_reduction_iteration = self.selector.calls
        for checkpoint in self.checkpoints:
            if elapsed >= checkpoint and checkpoint not in self.fleet_at:
                self.fleet_at[checkpoint] = fleet
        return self.inner(rng, best, current)
