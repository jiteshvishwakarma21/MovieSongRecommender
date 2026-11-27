
"""
Movie and Song Recommender System
Module: Data Visualization

Creates four project visualizations:
1. RMSE and MAE comparison
2. Actual vs predicted ratings
3. Rating distribution
4. User similarity heatmap
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from data_loader import (
    load_dataset,
    clean_dataset,
    create_rating_matrix
)

from similarity import compute_user_similarity


# Create output directory
OUTPUT_DIR = Path("outputs/plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def plot_model_comparison():

    data = pd.read_csv("outputs/model_comparison.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.barplot(
        data=data,
        x="Model",
        y="RMSE",
        ax=axes[0]
    )

    axes[0].set_title("RMSE Comparison")
    axes[0].set_ylabel("RMSE (Lower is Better)")

    sns.barplot(
        data=data,
        x="Model",
        y="MAE",
        ax=axes[1]
    )

    axes[1].set_title("MAE Comparison")
    axes[1].set_ylabel("MAE (Lower is Better)")

    fig.suptitle(
        "Cosine Similarity vs SVD Performance",
        fontsize=14
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "model_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved: model_comparison.png")


def plot_actual_vs_predicted():

    data = pd.read_csv("outputs/model_predictions.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    models = [
        ("cosine_prediction", "Cosine Similarity"),
        ("svd_prediction", "SVD")
    ]

    for ax, (column, title) in zip(axes, models):

        ax.scatter(
            data["actual_rating"],
            data[column],
            alpha=0.15,
            s=12
        )

        ax.plot(
            [0.5, 5],
            [0.5, 5],
            linestyle="--"
        )

        ax.set_xlabel("Actual Rating")
        ax.set_ylabel("Predicted Rating")
        ax.set_title(title)
        ax.set_xlim(0.5, 5)
        ax.set_ylim(0.5, 5)

    fig.suptitle(
        "Actual vs Predicted Movie Ratings",
        fontsize=14
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "actual_vs_predicted.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved: actual_vs_predicted.png")


def plot_rating_distribution():

    ratings, movies = load_dataset()

    ratings, movies = clean_dataset(
        ratings,
        movies
    )

    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=ratings,
        x="rating",
        bins=np.arange(0.25, 5.76, 0.5),
        kde=False
    )

    plt.title("Distribution of Movie Ratings")
    plt.xlabel("Movie Rating")
    plt.ylabel("Number of Ratings")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "rating_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved: rating_distribution.png")


def plot_user_similarity():

    ratings, movies = load_dataset()

    ratings, movies = clean_dataset(
        ratings,
        movies
    )

    matrix = create_rating_matrix(ratings)

    similarity = compute_user_similarity(matrix)

    # Display the first 20 users
    sample = similarity.iloc[:20, :20]

    plt.figure(figsize=(12, 9))

    sns.heatmap(
        sample,
        cmap="coolwarm",
        vmin=0,
        vmax=1
    )

    plt.title("User-User Cosine Similarity Heatmap")
    plt.xlabel("User ID")
    plt.ylabel("User ID")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "user_similarity_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved: user_similarity_heatmap.png")


def create_results_table():

    comparison = pd.read_csv(
        "outputs/model_comparison.csv"
    )

    comparison.to_csv(
        "outputs/model_results_table.csv",
        index=False
    )

    print("\nMODEL RESULTS TABLE")
    print("=" * 55)

    print(comparison.to_string(index=False))

    print("\nSaved: outputs/model_results_table.csv")


def main():

    print("\nGENERATING PROJECT VISUALIZATIONS")

    plot_model_comparison()

    plot_actual_vs_predicted()

    plot_rating_distribution()

    plot_user_similarity()

    create_results_table()

    print("\nAll visualizations generated successfully.")

    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
