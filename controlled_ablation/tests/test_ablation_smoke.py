"""Integration smoke test using the project's installed alns==7.0.0 runtime."""
from importlib.metadata import version
from pathlib import Path
import unittest

from run import load_text
from vrptw import parse_solomon, solve


class ControlledAblationSmokeTest(unittest.TestCase):
    def test_real_alns_three_iterations(self):
        self.assertEqual(version('alns'), '7.0.0')
        source = Path('data/solomon-100.zip')
        self.assertTrue(source.is_file(), f'Missing {source}')
        problem = parse_solomon(load_text(source, 'C108'), 'C108', 100)
        for policy in ('controlled_ucb', 'protected_random'):
            with self.subTest(policy=policy):
                routes = []
                row = solve(problem, policy, 441126, 3,
                            routes_out=routes, initializer='best_of_two')
                problem.check(routes)
                self.assertEqual(row['iterations'], 3)
                self.assertEqual(row['selector'], policy)
                self.assertEqual(row['vehicles'], len(routes))
                self.assertTrue(row['feasible'])


if __name__ == '__main__':
    unittest.main()
