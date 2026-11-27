
"""
Similarity calculations using NumPy.
"""

import numpy as np
import pandas as pd


# Calculate dot product
def dot_product(a, b):
    return np.sum(a * b)


# Calculate L1 norm
def l1_norm(a):
    return np.sum(np.abs(a))


# Calculate L2 norm
def l2_norm(a):
    return np.sqrt(np.sum(a ** 2))


# Calculate cosine similarity
def cosine_similarity(a, b, min_common=5):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    # Find common rated items
    mask = np.isfinite(a) & np.isfinite(b)

    a = a[mask]
    b = b[mask]

    # Require at least 5 common ratings
    if len(a) < min_common:
        return 0.0

    # Mean-centering
    a = a - np.mean(a)
    b = b - np.mean(b)

    numerator = dot_product(a, b)
    denominator = l2_norm(a) * l2_norm(b)

    if denominator == 0:
        return 0.0

    return float(numerator / denominator)


# Calculate similarity between all users
def compute_user_similarity(rating_matrix):

    users = rating_matrix.index
    ratings = rating_matrix.to_numpy(dtype=float)

    size = len(users)
    similarity = np.zeros((size, size))

    for i in range(size):
        for j in range(i, size):

            score = cosine_similarity(
                ratings[i],
                ratings[j]
            )

            similarity[i, j] = score
            similarity[j, i] = score

    return pd.DataFrame(
        similarity,
        index=users,
        columns=users
    )


# Find movies similar to a selected movie
def find_similar_movies(rating_matrix, movie_id, top_n=5):

    if movie_id not in rating_matrix.columns:
        raise ValueError("Movie ID not found.")

    target = rating_matrix[movie_id].to_numpy()
    results = []

    for other_id in rating_matrix.columns:

        if other_id == movie_id:
            continue

        other = rating_matrix[other_id].to_numpy()

        score = cosine_similarity(target, other)

        if score > 0:
            results.append((other_id, score))

    results.sort(key=lambda x: x[1], reverse=True)

    return pd.DataFrame(
        results[:top_n],
        columns=["movieId", "similarity"]
    )


# Test mathematical calculations
if __name__ == "__main__":

    a = np.array([5, 4, 1])
    b = np.array([4, 5, 1])

    print("\nMATHEMATICAL DEMONSTRATION")
    print("-" * 40)

    print("Dot Product:", dot_product(a, b))
    print("L1 Norm:", l1_norm(a))
    print("L2 Norm:", round(l2_norm(a), 4))
    print("Cosine Similarity:", round(
        cosine_similarity(a, b), 4
    ))

    print("-" * 40)
