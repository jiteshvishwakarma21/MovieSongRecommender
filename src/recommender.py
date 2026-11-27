
"""
Movie and Song Recommender System
Module: Recommendation Engine

Features:
1. User-based recommendations
2. Item-based recommendations
3. Top-N movie recommendations
4. Individual rating prediction
5. Cosine similarity-based predictions
6. Fallback prediction using movie and global averages
"""

import numpy as np
import pandas as pd

from data_loader import (
    load_dataset,
    clean_dataset,
    create_rating_matrix
)

from similarity import (
    compute_user_similarity,
    find_similar_movies
)


# --------------------------------------------------
# 1. PREDICT AN INDIVIDUAL USER-MOVIE RATING
# --------------------------------------------------

def predict_rating(
    user_id,
    movie_id,
    rating_matrix,
    similarity_matrix,
    movie_means,
    global_mean,
    neighbors=20
):
    """
    Predict the rating for one user and one movie.

    Uses ratings from similar users.

    Formula:

    Predicted Rating =
        Sum(Similarity * Rating)
        -------------------------
           Sum(Similarity)

    If no suitable neighbours exist:
        1. Use movie average rating.
        2. Otherwise use global average rating.
    """

    if (
        user_id in rating_matrix.index
        and movie_id in rating_matrix.columns
    ):

        # Get similarity scores for the selected user
        similarities = similarity_matrix.loc[user_id].drop(
            index=user_id
        )

        # Find users who rated the target movie
        movie_ratings = rating_matrix[movie_id].dropna()

        common_users = similarities.index.intersection(
            movie_ratings.index
        )

        scores = similarities.loc[common_users]

        # Select the most similar positive-similarity users
        scores = scores[
            scores > 0
        ].sort_values(
            ascending=False
        ).head(neighbors)

        if not scores.empty:

            values = movie_ratings.loc[scores.index]

            numerator = np.dot(
                scores.to_numpy(),
                values.to_numpy()
            )

            denominator = scores.sum()

            if denominator > 0:

                prediction = numerator / denominator

                return (
                    float(np.clip(prediction, 0.5, 5.0)),
                    "cosine"
                )

    # Fallback 1: Movie average
    if movie_id in movie_means.index:

        return (
            float(movie_means.loc[movie_id]),
            "movie_mean"
        )

    # Fallback 2: Global average
    return float(global_mean), "global_mean"


# --------------------------------------------------
# 2. USER-BASED MOVIE RECOMMENDATIONS
# --------------------------------------------------

def recommend_movies(
    rating_matrix,
    similarity_matrix,
    user_id,
    movies,
    top_n=5,
    neighbors=20
):
    """
    Recommend movies based on similar users.

    Steps:
    1. Find similar users.
    2. Identify their movie ratings.
    3. Calculate weighted predicted ratings.
    4. Exclude movies already rated by the selected user.
    5. Return top-N recommendations.
    """

    if user_id not in rating_matrix.index:

        raise ValueError(
            f"User ID {user_id} not found in rating matrix."
        )

    # Find similarity scores for selected user
    user_scores = similarity_matrix.loc[user_id].drop(
        index=user_id
    )

    # Select the most similar users
    user_scores = user_scores.sort_values(
        ascending=False
    )

    user_scores = user_scores[
        user_scores > 0
    ].head(neighbors)

    if user_scores.empty:

        return pd.DataFrame(
            columns=[
                "movieId",
                "predicted_rating",
                "title"
            ]
        )

    # Get ratings of similar users
    neighbor_ratings = rating_matrix.loc[
        user_scores.index
    ].to_numpy(dtype=float)

    weights = user_scores.to_numpy(dtype=float)

    # Identify available ratings
    observed = np.isfinite(neighbor_ratings)

    # Replace missing ratings with zero for multiplication
    values = np.nan_to_num(
        neighbor_ratings,
        nan=0.0
    )

    # Calculate weighted rating predictions
    numerator = (
        values * weights[:, None]
    ).sum(axis=0)

    denominator = (
        observed * weights[:, None]
    ).sum(axis=0)

    predictions = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0
    )

    # Exclude movies already rated by selected user
    user_ratings = rating_matrix.loc[user_id]

    unseen_movies = user_ratings.isna().to_numpy()

    valid_movies = (
        unseen_movies &
        (denominator > 0)
    )

    # Construct recommendation results
    recommendations = pd.DataFrame({
        "movieId": rating_matrix.columns[valid_movies],
        "predicted_rating": predictions[valid_movies]
    })

    # Sort by predicted rating
    recommendations = recommendations.sort_values(
        by="predicted_rating",
        ascending=False
    )

    # Attach movie titles
    recommendations = recommendations.merge(
        movies[["movieId", "title"]],
        on="movieId",
        how="left"
    )

    return recommendations.head(
        top_n
    ).reset_index(drop=True)


# --------------------------------------------------
# 3. ITEM-BASED RECOMMENDATIONS
# --------------------------------------------------

def recommend_similar_movies(
    rating_matrix,
    movies,
    movie_id,
    top_n=5
):
    """
    Find movies similar to a selected movie.

    Uses item-item cosine similarity.
    """

    similar_movies = find_similar_movies(
        rating_matrix=rating_matrix,
        movie_id=movie_id,
        top_n=top_n
    )

    similar_movies = similar_movies.merge(
        movies[["movieId", "title"]],
        on="movieId",
        how="left"
    )

    return similar_movies


# --------------------------------------------------
# 4. MAIN APPLICATION
# --------------------------------------------------

def main():

    print("\n" + "=" * 65)
    print("       MOVIE AND SONG RECOMMENDER SYSTEM")
    print("       Using NumPy and Cosine Similarity")
    print("=" * 65)

    # Load dataset
    print("\nLoading MovieLens dataset...")

    ratings, movies = load_dataset()

    ratings, movies = clean_dataset(
        ratings,
        movies
    )

    # Create rating matrix
    rating_matrix = create_rating_matrix(
        ratings
    )

    print("Dataset loaded successfully.")

    print(
        f"Total users: {rating_matrix.shape[0]}"
    )

    print(
        f"Total rated movies: {rating_matrix.shape[1]}"
    )

    # Calculate movie averages
    movie_means = ratings.groupby(
        "movieId"
    )["rating"].mean()

    global_mean = float(
        ratings["rating"].mean()
    )

    # Calculate user similarity
    print("\nCalculating user-user similarity...")

    similarity_matrix = compute_user_similarity(
        rating_matrix
    )

    print("Similarity calculation completed.")

    # --------------------------------------------------
    # USER-BASED RECOMMENDATIONS
    # --------------------------------------------------

    selected_user = 1

    print("\n" + "=" * 65)

    print(
        f"TOP 5 MOVIE RECOMMENDATIONS FOR USER {selected_user}"
    )

    print("=" * 65)

    recommendations = recommend_movies(
        rating_matrix=rating_matrix,
        similarity_matrix=similarity_matrix,
        user_id=selected_user,
        movies=movies,
        top_n=5,
        neighbors=20
    )

    if recommendations.empty:

        print("No recommendations available.")

    else:

        print(
            recommendations.to_string(
                index=False
            )
        )

    # --------------------------------------------------
    # ITEM-BASED RECOMMENDATIONS
    # --------------------------------------------------

    selected_movie = 1

    print("\n" + "=" * 65)

    print(
        f"TOP 5 MOVIES SIMILAR TO MOVIE ID {selected_movie}"
    )

    print("=" * 65)

    similar_movies = recommend_similar_movies(
        rating_matrix=rating_matrix,
        movies=movies,
        movie_id=selected_movie,
        top_n=5
    )

    if similar_movies.empty:

        print("No similar movies found.")

    else:

        print(
            similar_movies.to_string(
                index=False
            )
        )

    # --------------------------------------------------
    # INDIVIDUAL RATING PREDICTION
    # --------------------------------------------------

    selected_user = 1
    selected_movie = 10

    print("\n" + "=" * 65)
    print("INDIVIDUAL MOVIE RATING PREDICTION")
    print("=" * 65)

    prediction, method = predict_rating(
        user_id=selected_user,
        movie_id=selected_movie,
        rating_matrix=rating_matrix,
        similarity_matrix=similarity_matrix,
        movie_means=movie_means,
        global_mean=global_mean,
        neighbors=20
    )

    movie_title = movies.loc[
        movies["movieId"] == selected_movie,
        "title"
    ]

    title = (
        movie_title.iloc[0]
        if not movie_title.empty
        else "Unknown Movie"
    )

    print("User ID:", selected_user)
    print("Movie:", title)
    print("Predicted Rating:", round(prediction, 2))
    print("Prediction Method:", method)

    print("\n" + "=" * 65)
    print("RECOMMENDATION SYSTEM EXECUTION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
