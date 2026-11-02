import unittest

import numpy as np

from sc4000.metrics import layout_score, order_from_scores, tile_score


class MetricTests(unittest.TestCase):
    def test_tile_score_is_one_when_optimum_is_in_top_five(self):
        runtime = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
        self.assertEqual(tile_score(runtime, np.arange(6)), 1.0)

    def test_tile_score_penalises_missing_optimum(self):
        runtime = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
        self.assertEqual(tile_score(runtime, np.array([1, 2, 3, 4, 5, 0])), 0.0)

    def test_layout_score_direction(self):
        runtime = np.array([10.0, 20.0, 30.0])
        self.assertAlmostEqual(layout_score(runtime, np.array([0, 1, 2])), 1.0)
        self.assertAlmostEqual(layout_score(runtime, np.array([2, 1, 0])), -1.0)

    def test_order_from_scores_is_stable(self):
        scores = np.array([2.0, 1.0, 1.0])
        np.testing.assert_array_equal(order_from_scores(scores), [1, 2, 0])


if __name__ == "__main__":
    unittest.main()

