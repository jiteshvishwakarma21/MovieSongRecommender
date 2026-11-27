
"""
Movie and Song Recommender System
Module: Model Comparison

Compares:
1. User-based Cosine Similarity
2. Low-rank SVD

Both models use the same train-test split.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from data_loader import (
    load_dataset,
    clean_dataset,
    create_rating_matrix
)

from similarity import compute_user_similarity

from recommender import predict_rating

from svd_model import SVDRecommender


def calculate_rmse(actual, predicted):

    return float(
        np.sqrt(
            np.mean(
                (np.asarray(actual) - np.asarray(predicted)) ** 2
            )
        )
    )


def calculate_mae(actual, predicted):

    return float(
        np.mean(
            np.abs(
                np.asarray(actual) - np.asarray(predicted)
            )
        )
    )


def evaluate():

    print("\n" + "=" * 65)
    print("       COSINE SIMILARITY VS SVD EVALUATION")
    print("=" * 65)

    ratings, movies = load_dataset()

    ratings, movies = clean_dataset(
        ratings, movies
    )

    train, test = train_test_split(
        ratings,
        test_size=0.2,
        random_state=42
    )

    train_matrix = create_rating_matrix(train)

    movie_means = train.groupby(
        "movieId"
    )["rating"].mean()

    global_mean = float(train["rating"].mean())

    # ------------------------------------------
    # COSINE MODEL
    # ------------------------------------------

    print("\nTraining Cosine Similarity Model...")

    similarity_matrix = compute_user_similarity(
        train_matrix
    )

    cosine_predictions = []
    cosine_methods = []

    # ------------------------------------------
    # SVD MODEL
    # ------------------------------------------

    print("\nTraining SVD Model...")

    svd_model = SVDRecommender(
        n_components=20
    )

    svd_model.fit(train_matrix)

    svd_predictions = []
    svd_methods = []

    actual = []

    # ------------------------------------------
    # EVALUATE BOTH MODELS ON SAME TEST DATA
    # ------------------------------------------

    print("\nEvaluating both models...")

    for row in test.itertuples(index=False):

        # Cosine prediction
        cosine_prediction, cosine_method = predict_rating(
            user_id=row.userId,
            movie_id=row.movieId,
            rating_matrix=train_matrix,
            similarity_matrix=similarity_matrix,
            movie_means=movie_means,
            global_mean=global_mean,
            neighbors=20
        )

        # SVD prediction
        svd_prediction, svd_method = svd_model.predict(
            row.userId,
            row.movieId
        )

        actual.append(float(row.rating))

        cosine_predictions.append(cosine_prediction)
        cosine_methods.append(cosine_method)

        svd_predictions.append(svd_prediction)
        svd_methods.append(svd_method)

    # ------------------------------------------
    # METRICS
    # ------------------------------------------

    cosine_rmse = calculate_rmse(
        actual,
        cosine_predictions
    )

    cosine_mae = calculate_mae(
        actual,
        cosine_predictions
    )

    svd_rmse = calculate_rmse(
        actual,
        svd_predictions
    )

    svd_mae = calculate_mae(
        actual,
        svd_predictions
    )

    cosine_direct = cosine_methods.count("cosine")
    svd_direct = svd_methods.count("svd")

    print("\n" + "=" * 65)
    print("                    FINAL COMPARISON")
    print("=" * 65)

    print(f"\nTest ratings: {len(test):,}")

    print("\nCOSINE SIMILARITY")
    print("-" * 40)
    print(f"RMSE: {cosine_rmse:.4f}")
    print(f"MAE: {cosine_mae:.4f}")
    print(f"Direct predictions: {cosine_direct:,}")

    print("\nSVD")
    print("-" * 40)
    print(f"RMSE: {svd_rmse:.4f}")
    print(f"MAE: {svd_mae:.4f}")
    print(f"Direct predictions: {svd_direct:,}")

    winner = (
        "Cosine Similarity"
        if cosine_rmse < svd_rmse
        else "SVD"
    )

    print("\nBetter RMSE result:", winner)

    # ------------------------------------------
    # SAVE RESULTS
    # ------------------------------------------

    comparison = pd.DataFrame({
        "Model": [
            "Cosine Similarity",
            "SVD"
        ],
        "RMSE": [
            cosine_rmse,
            svd_rmse
        ],
        "MAE": [
            cosine_mae,
            svd_mae
        ],
        "Direct Predictions": [
            cosine_direct,
            svd_direct
        ]
    })

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    comparison.to_csv(
        output_dir / "model_comparison.csv",
        index=False
    )

    detailed = pd.DataFrame({
        "userId": test["userId"].to_numpy(),
        "movieId": test["movieId"].to_numpy(),
        "actual_rating": actual,
        "cosine_prediction": cosine_predictions,
        "cosine_method": cosine_methods,
        "svd_prediction": svd_predictions,
        "svd_method": svd_methods
    })

    detailed.to_csv(
        output_dir / "model_predictions.csv",
        index=False
    )

    print("\nComparison saved to outputs/model_comparison.csv")
    print("Detailed predictions saved to outputs/model_predictions.csv")


if __name__ == "__main__":
    evaluate()
