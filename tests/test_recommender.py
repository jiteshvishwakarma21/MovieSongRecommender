
import unittest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.abspath("src"))

from recommender import predict_rating, recommend_movies


class TestRecommender(unittest.TestCase):

    def setUp(self):
        # Sample ratings for three users and three movies
        self.ratings = pd.DataFrame(
            [
                [5.0, np.nan, np.nan],
                [4.0, 5.0, 3.0],
                [2.0, 1.0, np.nan]
            ],
            index=[0, 1, 2],
            columns=[101, 102, 103]
        )

        self.similarity = pd.DataFrame(
            [
                [1.0, 0.8, 0.2],
                [0.8, 1.0, 0.0],
                [0.2, 0.0, 1.0]
            ],
            index=[0, 1, 2],
            columns=[0, 1, 2]
        )

        self.movies = pd.DataFrame({
            "movieId": [101, 102, 103],
            "title": ["Movie A", "Movie B", "Movie C"]
        })

        self.movie_means = self.ratings.mean()
        self.global_mean = 3.5

    def test_prediction_is_valid(self):
        prediction, method = predict_rating(
            0, 102, self.ratings, self.similarity,
            self.movie_means, self.global_mean
        )

        self.assertGreaterEqual(prediction, 0.5)
        self.assertLessEqual(prediction, 5.0)
        self.assertIn(
            method,
            ["cosine", "movie_mean", "global_mean"]
        )

    def test_recommendations_are_generated(self):
        results = recommend_movies(
            self.ratings,
            self.similarity,
            0,
            self.movies,
            top_n=2
        )

        self.assertEqual(len(results), 2)
        self.assertIn("title", results.columns)
        self.assertIn("predicted_rating", results.columns)

    def test_already_rated_movies_are_excluded(self):
        results = recommend_movies(
            self.ratings,
            self.similarity,
            0,
            self.movies,
            top_n=3
        )

        self.assertNotIn(101, results["movieId"].values)

    def test_recommendations_are_sorted(self):
        results = recommend_movies(
            self.ratings,
            self.similarity,
            0,
            self.movies,
            top_n=3
        )

        scores = results["predicted_rating"].tolist()

        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_invalid_user(self):
        with self.assertRaises(ValueError):
            recommend_movies(
                self.ratings,
                self.similarity,
                99,
                self.movies
            )


if __name__ == "__main__":
    unittest.main()
