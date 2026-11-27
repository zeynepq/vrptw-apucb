"""Pre-registered phase-structured ALNS operator-selection control."""
from math import isfinite
from time import perf_counter


class TwoStageUCB:
    """First 25%: route elimination; remaining 75%: 2-destroy UCB.

    This is a compact phase-structured control, not Bent–Van Hentenryck's solver.
    Acceptance and the lexicographic objective remain the same as other methods.
    """

    def __init__(self, time_seconds):
        if time_seconds is None or not isfinite(time_seconds) or time_seconds <= 0:
            raise ValueError("two_stage_25 needs a positive --time-seconds budget")
        from alns.select import AlphaUCB

        self.bandit = AlphaUCB((5, 2, 1, 0.5), 0.5, 2, 2)
        self.cutoff = 0.25 * time_seconds
        self.start = None
        self.fleet_calls = 0
        self.fleet_phase = True

    def __call__(self, rng, best, curr):
        now = perf_counter()
        if self.start is None:
            self.start = now
        self.fleet_phase = now - self.start < self.cutoff
        if self.fleet_phase:
            repair = self.fleet_calls % 2
            self.fleet_calls += 1
            return 2, repair  # route elimination is registered as destroy index 2.
        return self.bandit(rng, best, curr)

    def update(self, candidate, d_idx, r_idx, outcome):
        if not self.fleet_phase:
            self.bandit.update(candidate, d_idx, r_idx, outcome)
