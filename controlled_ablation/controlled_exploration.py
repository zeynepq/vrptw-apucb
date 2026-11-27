"""Controlled AP-UCB ablation selectors for the project's alns==7.0.0 engine.

Run the two selector variants in a separate experiment; do not replace AP-UCB.

Index contract: 3 destroy ops [RR, ER, RE], RE is index 2;
2 repair ops [GI, RI], indexed 0 and 1 respectively.
"""


class ControlledExploration:
    """Same every-third-call RE quota; learn or sample only non-RE actions otherwise."""

    def __init__(self, mode):
        if mode not in ('ucb', 'random'):
            raise ValueError('mode must be ucb or random')
        self.mode = mode
        self.calls = 0
        self.protected_calls = 0
        self.initial_vehicles = None
        self.bandit = None
        if mode == 'ucb':
            from alns.select import AlphaUCB

            self.bandit = AlphaUCB([5, 2, 1, 0.5], 0.5, 3, 2)
            # shortcut: alns 7.0.0 disallows a fully masked destroy row at init; revisit on upgrade.
            self.bandit.op_coupling[2, :] = False

    def __call__(self, rng, best, curr):
        if self.initial_vehicles is None:
            self.initial_vehicles = len(curr.routes)
        self.calls += 1
        if self.initial_vehicles > 1 and self.calls % 3 == 0:
            repair = self.protected_calls % 2
            self.protected_calls += 1
            return 2, repair
        if self.bandit is not None:
            return self.bandit(rng, best, curr)
        return int(rng.integers(0, 2)), int(rng.integers(0, 2))

    def update(self, candidate, d_idx, r_idx, outcome):
        if self.bandit is not None:
            self.bandit.update(candidate, d_idx, r_idx, outcome)
