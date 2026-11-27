import unittest
from verify_solomon import check_one


class TestIndependentAudit(unittest.TestCase):
    def test_customer_coverage(self):
        nodes = {i: (0, 0, 1 if i else 0, 0, 100, 0) for i in range(101)}
        routes = [list(range(1,101))]
        self.assertEqual(check_one(routes,nodes,100,1),(0,100))
        for broken in ([routes[0][:-1]], [routes[0]+[1]]):
            with self.assertRaises(ValueError):
                check_one(broken,nodes,101,1)

    def test_capacity_and_windows(self):
        nodes = {i: (0,0,1 if i else 0,0,100,0) for i in range(101)}
        routes = [list(range(1,101))]
        with self.assertRaises(ValueError):
            check_one(routes,nodes,99,1)
        nodes[1] = (101,0,1,0,100,0)
        with self.assertRaises(ValueError):
            check_one(routes,nodes,100,1)
