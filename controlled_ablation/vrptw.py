"""Small, strictly feasible VRPTW model and ALNS destroy/repair operators."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot, isfinite


@dataclass(frozen=True)
class Customer:
    id: int
    x: float
    y: float
    demand: float
    ready: float
    due: float
    service: float


@dataclass
class Problem:
    name: str
    fleet: int
    capacity: float
    customers: tuple[Customer, ...]
    distance: tuple[tuple[float, ...], ...] = field(init=False)
    fleet_weight: float = field(init=False)

    def __post_init__(self):
        if not self.customers or self.customers[0].id != 0:
            raise ValueError("Depot 0 is required")
        if self.fleet < 1 or self.capacity <= 0:
            raise ValueError("Invalid fleet or capacity")
        if any(c.id != i or c.demand < 0 or c.ready > c.due or c.service < 0
               for i, c in enumerate(self.customers)):
            raise ValueError("Invalid or nonconsecutive customer records")
        self.distance = tuple(tuple(hypot(a.x - b.x, a.y - b.y)
                                    for b in self.customers) for a in self.customers)
        max_dist = max(max(row) for row in self.distance)
        self.fleet_weight = (len(self.customers) - 1 + self.fleet) * max_dist + 1
        for node in range(1, len(self.customers)):
            if not self.feasible((node,)):
                raise ValueError(f"Customer {node} is not feasible alone")

    def feasible(self, route):
        if not route:
            return True
        time = max(0.0, self.customers[0].ready)
        load = 0.0
        previous = 0
        for node in route:
            if not 1 <= node < len(self.customers):
                return False
            c = self.customers[node]
            load += c.demand
            if load > self.capacity + 1e-9:
                return False
            time = max(time + self.distance[previous][node], c.ready)
            if time > c.due + 1e-9:
                return False
            time += c.service
            previous = node
        return time + self.distance[previous][0] <= self.customers[0].due + 1e-9

    def check(self, routes):
        routes = [route for route in routes if route]
        if len(routes) > self.fleet:
            raise ValueError("Fleet limit exceeded")
        served = [node for route in routes for node in route]
        if sorted(served) != list(range(1, len(self.customers))):
            raise ValueError("Every customer must appear exactly once")
        if any(not self.feasible(route) for route in routes):
            raise ValueError("Infeasible capacity or time window")

    def travel(self, route):
        if not route:
            return 0.0
        nodes = (0, *route, 0)
        return sum(self.distance[a][b] for a, b in zip(nodes, nodes[1:]))


def parse_solomon(content: str, name: str = "instance", customers: int = 25) -> Problem:
    if customers < 1:
        raise ValueError("Customer count must be positive")
    section = ""
    fleet = capacity = None
    records = []
    for line in content.splitlines():
        value = line.strip()
        if value.upper() == "VEHICLE":
            section = "vehicle"
            continue
        if value.upper() == "CUSTOMER":
            section = "customer"
            continue
        parts = value.split()
        if section == "vehicle" and len(parts) == 2 and fleet is None:
            try:
                fleet = int(parts[0])
                capacity = float(parts[1])
            except ValueError:
                pass
        elif section == "customer" and len(parts) == 7:
            try:
                numbers = [float(part) for part in parts]
                if not numbers[0].is_integer():
                    raise ValueError("Noninteger customer ID")
                records.append(Customer(int(numbers[0]), *numbers[1:]))
            except ValueError:
                pass
    if fleet is None or len(records) <= customers:
        raise ValueError("Missing vehicle metadata or insufficient customers")
    return Problem(name, fleet, capacity, tuple(records[:customers + 1]))


@dataclass
class State:
    problem: Problem
    routes: list[list[int]]
    unassigned: list[int] = field(default_factory=list)
    backup: list[list[int]] | None = None
    eliminate_route: bool = False

    def copy(self):
        return State(self.problem, [r.copy() for r in self.routes],
                     self.unassigned.copy(),
                     None if self.backup is None else [r.copy() for r in self.backup],
                     self.eliminate_route)

    def objective(self):
        if self.unassigned:
            raise ValueError("Cannot score a partial solution")
        self.problem.check(self.routes)
        return len(self.routes) * self.problem.fleet_weight + self.distance()

    def distance(self):
        return sum(self.problem.travel(route) for route in self.routes)


def choices(state: State, customer: int):
    p = state.problem
    out = []
    for i, route in enumerate(state.routes):
        old = p.travel(route)
        for position in range(len(route) + 1):
            new = route[:position] + [customer] + route[position:]
            if p.feasible(new):
                out.append((p.travel(new) - old, i, position))
    if not state.eliminate_route and len(state.routes) < p.fleet and p.feasible((customer,)):
        out.append((p.fleet_weight + p.travel((customer,)), len(state.routes), 0))
    return sorted(out)


def insert(state: State, customer: int, option):
    _, route_idx, pos = option
    if route_idx == len(state.routes):
        state.routes.append([customer])
    else:
        state.routes[route_idx].insert(pos, customer)
    state.unassigned.remove(customer)


def initial_solution(p: Problem) -> State:
    state = State(p, [], list(range(1, len(p.customers))))
    for customer in sorted(state.unassigned.copy(), key=lambda i: (p.customers[i].due, i)):
        options = choices(state, customer)
        if not options:
            raise ValueError("Greedy initialization failed; use a different initial constructor")
        insert(state, customer, options[0])
    state.objective()
    return state



def solomon_i1_solution(p: Problem) -> State:
    """Solomon I1 distance-based insertion (alpha=1, mu=lambda=1).

    Seed each new route with the farthest unrouted customer. Within a route,
    choose the feasible insertion maximizing depot distance minus added travel.
    No search parameters are tuned to the benchmark instances.
    """
    unrouted = set(range(1, len(p.customers)))
    routes = []
    while unrouted:
        if len(routes) >= p.fleet:
            raise ValueError("Solomon I1 needs more than the available fleet")
        seed = max(unrouted, key=lambda i: (p.distance[0][i], -i))
        route = [seed]
        unrouted.remove(seed)
        while unrouted:
            best = None
            for node in sorted(unrouted):
                for pos in range(len(route) + 1):
                    trial = route[:pos] + [node] + route[pos:]
                    if not p.feasible(trial):
                        continue
                    before = route[pos - 1] if pos else 0
                    after = route[pos] if pos < len(route) else 0
                    delta = (p.distance[before][node] + p.distance[node][after]
                             - p.distance[before][after])
                    rank = (p.distance[0][node] - delta, -node, -pos)
                    if best is None or rank > best[0]:
                        best = (rank, node, pos)
            if best is None:
                break
            _, node, pos = best
            route.insert(pos, node)
            unrouted.remove(node)
        routes.append(route)
    state = State(p, routes)
    state.objective()
    return state


def best_of_two_solution(p: Problem) -> State:
    """Best feasible greedy/I1 start, ordered by fleet then distance."""
    return min((initial_solution(p), solomon_i1_solution(p)),
               key=lambda state: (len(state.routes), state.distance()))


def _remove(state: State, ids: list[int]):
    out = state.copy()
    out.backup = [r.copy() for r in out.routes]
    selected = set(ids)
    out.routes = [[node for node in route if node not in selected] for route in out.routes]
    out.routes = [route for route in out.routes if route]
    out.unassigned.extend(ids)
    return out


def random_removal(state: State, rng):
    nodes = [node for r in state.routes for node in r]
    k = min(len(nodes), max(1, round(len(nodes) * 0.2)))
    selected = [int(i) for i in rng.choice(nodes, size=k, replace=False)]
    return _remove(state, selected)


def expensive_removal(state: State, rng):
    p = state.problem
    savings = []
    for route in state.routes:
        nodes = (0, *route, 0)
        for pos, node in enumerate(route, 1):
            a, b = nodes[pos - 1], nodes[pos + 1]
            gain = p.distance[a][node] + p.distance[node][b] - p.distance[a][b]
            savings.append((gain, node))
    k = min(len(savings), max(1, round(len(savings) * 0.2)))
    return _remove(state, [node for _, node in sorted(savings, reverse=True)[:k]])


def route_elimination(state: State, rng):
    if len(state.routes) < 2:
        return random_removal(state, rng)
    fewest = min(map(len, state.routes))
    candidates = [i for i, route in enumerate(state.routes) if len(route) == fewest]
    removed = _remove(state, state.routes[int(rng.choice(candidates))].copy())
    removed.eliminate_route = True  # Do not recreate the removed route during repair.
    return removed


def _repair(state: State, regret: bool):
    out = state.copy()
    while out.unassigned:
        candidates = []
        for node in out.unassigned:
            options = choices(out, node)
            if options:
                best = options[0]
                priority = ((options[1][0] - best[0]) if len(options) > 1
                            else out.problem.fleet_weight) if regret else -best[0]
                candidates.append((priority, -node, node, best))
        if not candidates:
            if out.backup is None:
                raise ValueError("Repair failed without a known valid parent")
            restored = State(out.problem, out.backup)
            restored.objective()
            return restored
        _, _, node, option = max(candidates)
        insert(out, node, option)
    out.backup = None
    out.eliminate_route = False
    out.objective()
    return out


def greedy_repair(state: State, rng):
    return _repair(state, False)


def regret_repair(state: State, rng):
    return _repair(state, True)


def solve(problem: Problem, selector: str, seed: int, iterations: int,
          trace: list | None = None, routes_out: list | None = None,
          time_seconds: float | None = None, anytime: dict | None = None,
          initializer: str = "greedy"):
    # The third-party ALNS engine owns iterations, operator selection, and acceptance.
    # If `trace` is a list, one record per iteration is appended (see diagnostics.py);
    # tracing never changes the search.
    try:
        from alns import ALNS
        from alns.accept import RecordToRecordTravel
        from alns.select import AlphaUCB, RandomSelect, RouletteWheel
        from alns.stop import MaxIterations
    except ImportError as exc:
        raise RuntimeError("Install dependencies: python3 -m pip install -r requirements.txt") from exc
    from numpy.random import default_rng
    from time import perf_counter

    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    if time_seconds is not None and (not isfinite(time_seconds) or time_seconds <= 0):
        raise ValueError("time_seconds must be finite and > 0")
    if anytime is not None and time_seconds is None:
        raise ValueError("anytime recording requires time_seconds")
    initializers = {"greedy": initial_solution, "solomon_i1": solomon_i1_solution,
                    "best_of_two": best_of_two_solution}
    if initializer not in initializers:
        raise ValueError("Unknown initializer")
    initialization_start = perf_counter()
    state = initializers[initializer](problem)
    initialization_seconds = perf_counter() - initialization_start
    scores = [5, 2, 1, 0.5]
    from contextual import ContextualSelector, SharedContextualSelector
    from two_stage import TwoStageUCB
    from protected_ucb import (AlwaysProtectedUCB, ProtectedUCB,
                               ObjectiveRewardProtectedUCB, ObjectiveRewardUCB,
                               TimeTaperedUCB)
    from controlled_exploration import ControlledExploration

    selectors = {
        "random": lambda: RandomSelect(3, 2),
        "roulette": lambda: RouletteWheel(scores, 0.8, 3, 2),
        "ucb": lambda: AlphaUCB(scores, 0.5, 3, 2),
        "protected_ucb": ProtectedUCB,
        "always_protected_ucb": AlwaysProtectedUCB,
        "controlled_ucb": lambda: ControlledExploration("ucb"),
        "protected_random": lambda: ControlledExploration("random"),
        "time_tapered_ucb": lambda: TimeTaperedUCB(time_seconds),
        "two_stage_25": lambda: TwoStageUCB(time_seconds),
        "objective_reward_ucb": ObjectiveRewardUCB,
        "objective_reward_protected_ucb": ObjectiveRewardProtectedUCB,
        "contextual": ContextualSelector,
        "contextual_shared": SharedContextualSelector,
    }
    if selector not in selectors:
        raise ValueError("Unknown selection scheme")
    engine = ALNS(default_rng(seed))
    engine.add_destroy_operator(random_removal)
    engine.add_destroy_operator(expensive_removal)
    engine.add_destroy_operator(route_elimination)
    engine.add_repair_operator(greedy_repair)
    engine.add_repair_operator(regret_repair)
    start = perf_counter()
    # Distance-scale threshold prevents arbitrary increases in vehicle count.
    threshold = 0.10 * state.distance()
    accept = RecordToRecordTravel(threshold, 0, threshold / iterations, cmp_best=False)
    op_select = selectors[selector]()
    run_select = op_select
    if trace is not None:
        from diagnostics import LoggingSelector
        run_select = LoggingSelector(op_select, trace)
    if time_seconds is None:
        stop = MaxIterations(iterations)
    else:
        from alns.stop import MaxRuntime
        stop = MaxRuntime(time_seconds)
    if anytime is not None:
        from diagnostics import AnytimeStop, CountingSelector
        run_select = CountingSelector(run_select, len(state.routes))
        stop = AnytimeStop(stop, len(state.routes), run_select)
    result = engine.iterate(state, run_select, accept, stop)
    seconds = perf_counter() - start
    best = result.best_state
    best.objective()  # Validate no dropped customers or constraint violations.
    if routes_out is not None:
        routes_out.extend(route.copy() for route in best.routes)
    actual_iterations = (len(result.statistics.objectives) - 1
                         if time_seconds is not None else iterations)
    row = {
        "instance": problem.name, "customers": len(problem.customers) - 1,
        "initializer": initializer, "init_wall_seconds": round(initialization_seconds, 5),
        "selector": selector, "seed": seed, "iterations": actual_iterations,
        "vehicles_initial": len(state.routes), "distance_initial": round(state.distance(), 5),
        "vehicles": len(best.routes), "distance": round(best.distance(), 5),
        "wall_seconds": round(seconds, 5), "feasible": True,
        "contexts_used": sum(n > 0 for n in op_select.context_counts)
        if selector in ("contextual", "contextual_shared") else "",
    }
    if time_seconds is not None:
        row["time_budget_seconds"] = time_seconds
        row["acceptance_horizon_iterations"] = iterations
    if anytime is not None:
        # No improvement is represented by empty values (right-censored event).
        anytime.update({
            "first_reduction_seconds": stop.first_reduction_seconds,
            "first_reduction_iteration": stop.first_reduction_iteration,
            "re_calls": run_select.re_calls,
            "re_calls_before_first_reduction": run_select.re_calls_before_first_reduction,
            "re_candidate_fleet_reductions": run_select.re_candidate_fleet_reductions,
        })
        anytime.update({f"fleet_{t}s": stop.fleet_at.get(t, len(best.routes))
                        for t in (5, 10, 20) if t <= time_seconds})
        row.update(anytime)
    return row
