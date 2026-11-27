
import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath("src"))

from evaluation import calculate_rmse, calculate_mae


class TestEvaluation(unittest.TestCase):

    def test_rmse(self):
        actual = [3, 4, 5]
        predicted = [3, 5, 5]

        result = calculate_rmse(actual, predicted)

        self.assertAlmostEqual(result, 0.57735, places=4)

    def test_mae(self):
        actual = [3, 4, 5]
        predicted = [3, 5, 5]

        result = calculate_mae(actual, predicted)

        self.assertAlmostEqual(result, 1 / 3, places=4)

    def test_perfect_prediction(self):
        actual = [3, 4, 5]

        self.assertEqual(
            calculate_rmse(actual, actual), 0.0
        )

        self.assertEqual(
            calculate_mae(actual, actual), 0.0
        )

    def test_numpy_arrays(self):
        actual = np.array([2, 4, 5])
        predicted = np.array([3, 4, 4])

        self.assertGreater(
            calculate_rmse(actual, predicted), 0
        )

        self.assertGreater(
            calculate_mae(actual, predicted), 0
        )


if __name__ == "__main__":
    unittest.main()
