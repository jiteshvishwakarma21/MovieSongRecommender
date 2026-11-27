
import unittest
import numpy as np

from src.similarity import (
    dot_product,
    l1_norm,
    l2_norm,
    cosine_similarity
)


class TestSimilarity(unittest.TestCase):

    def test_dot_product(self):
        a = np.array([2, 3])
        b = np.array([4, 5])

        self.assertEqual(dot_product(a, b), 23)

    def test_l1_norm(self):
        a = np.array([2, -3, 4])

        self.assertEqual(l1_norm(a), 9)

    def test_l2_norm(self):
        a = np.array([3, 4])

        self.assertEqual(l2_norm(a), 5)

    def test_cosine_similarity(self):
        a = np.array([5, 4, 1, 3, 2])
        b = np.array([4, 5, 1, 2, 3])

        score = cosine_similarity(a, b)

        self.assertGreaterEqual(score, -1)
        self.assertLessEqual(score, 1)

    def test_insufficient_ratings(self):
        a = np.array([5, 4, 1])
        b = np.array([4, 5, 1])

        score = cosine_similarity(a, b)

        self.assertEqual(score, 0)


if __name__ == "__main__":
    unittest.main()
