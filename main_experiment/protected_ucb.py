"""Protected AlphaUCB selectors and objective-aware reward controls."""


class ProtectedUCB:
    """Reserve every third pre-reduction action for route elimination.

    All other selections and all updates use the existing ALNS AlphaUCB.
    """

    def __init__(self, scores=(5, 2, 1, 0.5), alpha=0.5):
        from alns.select import AlphaUCB

        self.bandit = AlphaUCB(scores, alpha, 3, 2)
        self.initial_vehicles = None
        self.calls = 0
        self.protected_calls = 0

    def __call__(self, rng, best, curr):
        if self.initial_vehicles is None:
            self.initial_vehicles = len(curr.routes)
        self.calls += 1
        if self._should_protect(best) and self.calls % 3 == 0:
            # shortcut: route elimination is operator index 2 in vrptw.solve;
            # revisit when the registered operator portfolio changes.
            repair = self.protected_calls % 2
            self.protected_calls += 1
            return 2, repair
        return self.bandit(rng, best, curr)

    def _should_protect(self, best):
        return self.initial_vehicles > 1 and len(best.routes) >= self.initial_vehicles

    def update(self, candidate, d_idx, r_idx, outcome):
        self.bandit.update(candidate, d_idx, r_idx, outcome)


class AlwaysProtectedUCB(ProtectedUCB):
    """Identical exposure and learning, but never stop after fleet reduction."""

    def _should_protect(self, best):
        return self.initial_vehicles > 1


class TimeTaperedUCB(AlwaysProtectedUCB):
    """Keep one-in-three route-elimination exposure early, one-in-six late."""

    def __init__(self, time_seconds):
        from math import isfinite
        if time_seconds is None or not isfinite(time_seconds) or time_seconds <= 0:
            raise ValueError("time_tapered_ucb needs a positive --time-seconds budget")
        super().__init__()
        self._start = None
        self._half_budget = time_seconds / 2
        self._second_half = False

    def __call__(self, rng, best, curr):
        from time import perf_counter
        now = perf_counter()
        if self._start is None:
            self._start = now
        self._second_half = now - self._start >= self._half_budget
        return super().__call__(rng, best, curr)

    def _should_protect(self, best):
        return super()._should_protect(best) and (
            not self._second_half or self.calls % 6 == 0
        )


class ObjectiveRewardProtectedUCB(AlwaysProtectedUCB):
    """Keep the fleet-protection quota, reward only genuine objective gains.

    ALNS outcome classes determine acceptance, but not the bandit reward here.
    The existing AlphaUCB still learns over the same six operator pairs.
    """

    def __init__(self):
        super().__init__(scores=(5, 2, 0, 0))
        self._current = None

    def __call__(self, rng, best, curr):
        self._current = (len(curr.routes), curr.distance())
        return super().__call__(rng, best, curr)

    def update(self, candidate, d_idx, r_idx, outcome):
        vehicles, distance = self._current
        if len(candidate.routes) < vehicles:
            reward_class = 0  # ALNS Outcome.BEST: primary objective improves.
        elif len(candidate.routes) == vehicles and candidate.distance() < distance - 1e-9:
            reward_class = 1  # ALNS Outcome.BETTER: distance improves.
        else:
            reward_class = 3  # ALNS Outcome.REJECT: zero reward for no gain.
        super().update(candidate, d_idx, r_idx, reward_class)


class ObjectiveRewardUCB(ObjectiveRewardProtectedUCB):
    """Reward-only ablation: the same signal without forced operator exposure."""

    def _should_protect(self, best):
        return False
