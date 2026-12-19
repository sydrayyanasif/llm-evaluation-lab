import unittest

import experiment as e


class Tests(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(e.evidence("cost 24", "cost 22")[1], 1)

    def test_no_pair_leakage(self):
        data = [{"question": str(i % 10)} for i in range(30)]
        a, b = e.split(data)
        self.assertFalse(set(a % 10) & set(b % 10))

    def test_perfect(self):
        self.assertEqual(e.measure(e.np.array([0, 1]), e.np.array([0.1, 0.8]))["F1"], 1)
