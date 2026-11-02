import unittest

import numpy as np

from sc4000.data import graph_hash, target_runtime


class DataTests(unittest.TestCase):
    def test_tile_runtime_is_normalised(self):
        graph = {
            "config_runtime": np.array([20.0, 15.0]),
            "config_runtime_normalizers": np.array([10.0, 5.0]),
        }
        np.testing.assert_array_equal(target_runtime(graph), [2.0, 3.0])

    def test_layout_runtime_is_unchanged(self):
        graph = {"config_runtime": np.array([20.0, 15.0])}
        np.testing.assert_array_equal(target_runtime(graph), [20.0, 15.0])

    def test_graph_hash_depends_only_on_graph_arrays(self):
        graph = {
            "node_opcode": np.array([1, 2]),
            "edge_index": np.array([[1, 0]]),
            "node_feat": np.array([[1, 2], [3, 4]]),
        }
        with_runtime = {**graph, "config_runtime": np.array([123.0])}
        self.assertEqual(graph_hash(graph), graph_hash(with_runtime))


if __name__ == "__main__":
    unittest.main()

