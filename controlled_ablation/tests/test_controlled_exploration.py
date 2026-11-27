"""Dependency-free unit tests for protected quota and ALNS update contract."""
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
from controlled_exploration import ControlledExploration


class MockUCB:
    def __init__(self, scores, alpha, nd, nr, op_coupling=None):
        assert (scores, alpha, nd, nr) == ([5, 2, 1, 0.5], 0.5, 3, 2)
        assert op_coupling is None  # 7.0.0 forbids an initially all-False row.
        self.op_coupling = np.ones((3, 2), dtype=bool)
        self.updates=[]
    def __call__(self, rng, best, curr):
        assert not self.op_coupling[2].any()
        return 1, 1
    def update(self, cand, d, r, outcome):
        self.updates.append((d,r,outcome))


def state(n):
    return types.SimpleNamespace(routes=[[] for _ in range(n)])


class ControlledSelectorTest(unittest.TestCase):
    def test_masked_ucb_schedule_and_rewards(self):
        with patch.dict(sys.modules, {'alns.select': types.SimpleNamespace(AlphaUCB=MockUCB)}):
            policy = ControlledExploration('ucb')
        s=state(8)
        actions=[]
        for t in range(12):
            a=policy(np.random.default_rng(42), s, s)
            actions.append(a)
            policy.update(s, *a, 0)
        self.assertEqual([a for i,a in enumerate(actions,1) if i%3==0], [(2,0),(2,1),(2,0),(2,1)])
        self.assertTrue(all(a==(1,1) for i,a in enumerate(actions,1) if i%3))
        self.assertEqual(policy.bandit.updates,[(d,r,0) for d,r in actions])
        self.assertFalse(policy.bandit.op_coupling[2].any())

    def test_random_has_same_quota_and_no_nonquota_re(self):
        rng=np.random.default_rng(91)
        policy=ControlledExploration('random')
        actions=[policy(rng, state(9), state(9)) for _ in range(300)]
        self.assertEqual(policy.protected_calls,100)
        self.assertEqual(sum(d==2 for d,_ in actions),100)
        self.assertEqual([r for d,r in actions if d==2], [i%2 for i in range(100)])
        self.assertTrue(all(d in (0,1) and r in (0,1) for i,(d,r) in enumerate(actions,1) if i%3))
        self.assertIsNone(policy.update(state(9),2,0,0))

    def test_600_equal_protected_pairs(self):
        rng = np.random.default_rng(9)
        with patch.dict(sys.modules, {'alns.select': types.SimpleNamespace(AlphaUCB=MockUCB)}):
            learners = (ControlledExploration('ucb'), ControlledExploration('random'))
        for learner in learners:
            actions = [learner(rng, state(8), state(8)) for _ in range(600)]
            protected = [action for action in actions if action[0] == 2]
            self.assertEqual(len(protected), 200)
            self.assertEqual(protected.count((2, 0)), 100)
            self.assertEqual(protected.count((2, 1)), 100)

    def test_one_route_disables_forced_re(self):
        rng=np.random.default_rng(3)
        policy=ControlledExploration('random')
        actions=[policy(rng, state(1), state(1)) for _ in range(18)]
        self.assertEqual(policy.protected_calls,0)
        self.assertTrue(all(d!=2 for d,_ in actions))

    def test_rejects_invalid_mode(self):
        with self.assertRaises(ValueError):
            ControlledExploration('invalid')


if __name__=='__main__':
    unittest.main()
