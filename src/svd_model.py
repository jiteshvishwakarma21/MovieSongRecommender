
"""
Movie and Song Recommender System
Module: SVD Recommendation Model

Implements Singular Value Decomposition using NumPy.

A = U * Sigma * V_transpose

Uses a low-rank approximation to reconstruct
the user-item ratings matrix.
"""

import numpy as np
import pandas as pd


class SVDRecommender:

    def __init__(self, n_components=20):

        self.n_components = n_components
        self.user_means = None
        self.movie_means = None
        self.global_mean = None
        self.user_ids = None
        self.movie_ids = None
        self.user_index = None
        self.movie_index = None
        self.predicted_matrix = None

    def fit(self, rating_matrix):

        """
        Train the SVD model.

        Missing ratings are replaced with the user's
        average rating before decomposition.

        The reconstructed matrix is used for prediction.
        """

        self.user_ids = rating_matrix.index
        self.movie_ids = rating_matrix.columns

        self.user_index = {
            user_id: index
            for index, user_id in enumerate(self.user_ids)
        }

        self.movie_index = {
            movie_id: index
            for index, movie_id in enumerate(self.movie_ids)
        }

        ratings = rating_matrix.to_numpy(dtype=float)

        self.global_mean = float(np.nanmean(ratings))

        self.user_means = np.nanmean(
            ratings,
            axis=1
        )

        self.movie_means = np.nanmean(
            ratings,
            axis=0
        )

        # Replace undefined means safely
        self.user_means = np.where(
            np.isfinite(self.user_means),
            self.user_means,
            self.global_mean
        )

        self.movie_means = np.where(
            np.isfinite(self.movie_means),
            self.movie_means,
            self.global_mean
        )

        # Fill missing values using user averages
        filled_ratings = np.where(
            np.isfinite(ratings),
            ratings,
            self.user_means[:, None]
        )

        # Center each user's ratings
        centered_matrix = (
            filled_ratings - self.user_means[:, None]
        )

        print("\nPerforming Singular Value Decomposition...")

        # SVD using NumPy
        U, singular_values, VT = np.linalg.svd(
            centered_matrix,
            full_matrices=False
        )

        k = min(
            self.n_components,
            len(singular_values)
        )

        # Keep only the top k singular components
        U_k = U[:, :k]
        S_k = singular_values[:k]
        VT_k = VT[:k, :]

        # Low-rank reconstruction
        reconstructed = (
            U_k * S_k
        ) @ VT_k

        # Restore user average ratings
        reconstructed += self.user_means[:, None]

        self.predicted_matrix = np.clip(
            reconstructed,
            0.5,
            5.0
        )

        print(f"SVD completed using {k} components.")

        return self

    def predict(self, user_id, movie_id):

        """
        Predict a rating for a user and movie.

        Uses SVD when both are known to the model.
        Otherwise uses movie mean or global mean.
        """

        if (
            user_id in self.user_index
            and movie_id in self.movie_index
        ):

            row = self.user_index[user_id]
            column = self.movie_index[movie_id]

            prediction = self.predicted_matrix[
                row, column
            ]

            return float(prediction), "svd"

        if movie_id in self.movie_index:

            column = self.movie_index[movie_id]

            return float(
                np.clip(self.movie_means[column], 0.5, 5.0)
            ), "movie_mean"

        return float(
            np.clip(self.global_mean, 0.5, 5.0)
        ), "global_mean"


if __name__ == "__main__":

    from data_loader import (
        load_dataset,
        clean_dataset,
        create_rating_matrix
    )

    ratings, movies = load_dataset()

    ratings, movies = clean_dataset(
        ratings, movies
    )

    matrix = create_rating_matrix(ratings)

    model = SVDRecommender(n_components=20)

    model.fit(matrix)

    user_id = 1
    movie_id = 1

    prediction, method = model.predict(
        user_id,
        movie_id
    )

    print("\nSVD PREDICTION DEMONSTRATION")
    print("-" * 40)
    print("User ID:", user_id)
    print("Movie ID:", movie_id)
    print("Predicted Rating:", round(prediction, 4))
    print("Prediction Method:", method)
