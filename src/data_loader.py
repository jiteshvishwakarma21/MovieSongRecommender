
"""
Movie and Song Recommender System
Module: Data Loader

Purpose:
1. Load MovieLens CSV files.
2. Clean and validate the data.
3. Generate the User-Item Ratings Matrix.
"""

import numpy as np
import pandas as pd
from pathlib import Path


def load_dataset(data_dir="data/raw"):

    """Load ratings and movie information."""

    data_path = Path(data_dir)

    ratings_file = data_path / "ratings.csv"
    movies_file = data_path / "movies.csv"

    if not ratings_file.exists():
        raise FileNotFoundError(
            f"Ratings file not found: {ratings_file}"
        )

    if not movies_file.exists():
        raise FileNotFoundError(
            f"Movies file not found: {movies_file}"
        )

    ratings = pd.read_csv(ratings_file)
    movies = pd.read_csv(movies_file)

    return ratings, movies


def clean_dataset(ratings, movies):

    """Clean and validate both datasets."""

    ratings = ratings.copy()
    movies = movies.copy()

    # Remove duplicate records
    ratings = ratings.drop_duplicates(
        subset=["userId", "movieId", "timestamp"]
    )

    movies = movies.drop_duplicates(subset=["movieId"])

    # Remove rows with missing essential values
    ratings = ratings.dropna(
        subset=["userId", "movieId", "rating"]
    )

    movies = movies.dropna(
        subset=["movieId", "title"]
    )

    # Validate rating values
    ratings = ratings[
        ratings["rating"].between(0.5, 5.0)
    ]

    # Keep only ratings for movies in the movie dataset
    ratings = ratings[
        ratings["movieId"].isin(movies["movieId"])
    ]

    return ratings, movies


def create_rating_matrix(ratings):

    """
    Create a User-Item Rating Matrix.

    Rows    = Users
    Columns = Movies
    Values  = Ratings

    Missing ratings are represented by NaN.
    """

    rating_matrix = ratings.pivot_table(
        index="userId",
        columns="movieId",
        values="rating",
        aggfunc="mean"
    )

    rating_matrix = rating_matrix.sort_index()
    rating_matrix = rating_matrix.sort_index(axis=1)

    return rating_matrix


def display_statistics(ratings, movies, matrix):

    """Display dataset information."""

    print("\n" + "=" * 55)
    print("       MOVIE RECOMMENDER - DATASET SUMMARY")
    print("=" * 55)

    print(f"\nTotal ratings: {len(ratings):,}")

    print(f"Total users: {ratings['userId'].nunique():,}")

    print(f"Total movies: {movies['movieId'].nunique():,}")

    print(
        f"Average rating: "
        f"{ratings['rating'].mean():.2f} / 5"
    )

    print(
        f"Rating matrix dimensions: "
        f"{matrix.shape[0]} users x {matrix.shape[1]} movies"
    )

    print(
        f"Missing entries: "
        f"{matrix.isna().sum().sum():,}"
    )

    print("\nSample ratings:")
    print(ratings.head())

    print("\nSample movies:")
    print(movies.head())

    print("\nRating Matrix Preview:")
    print(matrix.iloc[:5, :5])

    print("\n" + "=" * 55)


def main():

    ratings, movies = load_dataset()

    ratings, movies = clean_dataset(
        ratings, movies
    )

    rating_matrix = create_rating_matrix(ratings)

    display_statistics(
        ratings,
        movies,
        rating_matrix
    )


if __name__ == "__main__":
    main()
