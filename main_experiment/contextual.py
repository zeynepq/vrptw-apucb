"""Lightweight capacity/time-window contextual selector, using ALNS' AlphaUCB."""


def constraint_context(state):
    """Four fixed contexts: capacity pressure (bit 0), time-window pressure (bit 1)."""
    problem = state.problem
    n_customers = sum(map(len, state.routes))
    if n_customers == 0:
        return 0

    cap_tight = any(
        sum(problem.customers[node].demand for node in route) >= 0.8 * problem.capacity
        for route in state.routes
    )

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
    time_tight = near_due / n_customers >= 0.25
    return int(cap_tight) + 2 * int(time_tight)


class ContextualSelector:
    """Independent AlphaUCB bandits per VRPTW constraint-pressure context."""

    def __init__(self, scores=(5, 2, 1, 0.5), alpha=0.5):
        from alns.select import AlphaUCB

        self.num_destroy, self.num_repair = 3, 2
        self.bandits = [AlphaUCB(scores, alpha, self.num_destroy, self.num_repair)
                        for _ in range(4)]
        self.active = None
        self.context_counts = [0] * 4

    def __call__(self, rng, best, curr):
        self.active = constraint_context(curr)
        self.context_counts[self.active] += 1
        return self.bandits[self.active](rng, best, curr)

    def update(self, candidate, d_idx, r_idx, outcome):
        if self.active is None:
            raise RuntimeError("Select an operator before updating")
        self.bandits[self.active].update(candidate, d_idx, r_idx, outcome)


class SharedContextualSelector(ContextualSelector):
    """Use shared AlphaUCB until a context has seen each pair twice on average."""

    def __init__(self, scores=(5, 2, 1, 0.5), alpha=0.5):
        super().__init__(scores, alpha)
        from alns.select import AlphaUCB

        self.shared = AlphaUCB(scores, alpha, self.num_destroy, self.num_repair)

    def __call__(self, rng, best, curr):
        self.active = constraint_context(curr)
        prior_visits = self.context_counts[self.active]
        self.context_counts[self.active] += 1
        # shortcut: fixed 2 visits per pair is a cold-start rule, revisit if contexts stay sparse.
        local_ready = prior_visits >= 2 * self.num_destroy * self.num_repair
        bandit = self.bandits[self.active] if local_ready else self.shared
        return bandit(rng, best, curr)

    def update(self, candidate, d_idx, r_idx, outcome):
        super().update(candidate, d_idx, r_idx, outcome)
        self.shared.update(candidate, d_idx, r_idx, outcome)
