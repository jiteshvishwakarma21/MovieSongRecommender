# Movie Recommender System Using Cosine Similarity

## 1. Project Overview

This project is a Movie Recommendation System developed using Python and NumPy.

It recommends movies to users based on ratings given by other users. It uses Cosine Similarity to find users and movies with similar rating patterns.

The project also compares Cosine Similarity with Singular Value Decomposition (SVD) to understand which method produces more accurate rating predictions.

**Dataset:** MovieLens Small Dataset

## 2. Objectives

- Build a user-item movie rating matrix.
- Handle missing and unrated entries.
- Implement Dot Product, L1 Norm and L2 Norm.
- Calculate Cosine Similarity from scratch.
- Find similar users and similar movies.
- Generate top-N movie recommendations.
- Evaluate predictions using RMSE and MAE.
- Compare Cosine Similarity with a low-rank SVD model.

## 3. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter/VS Code

## 4. Dataset

The project uses the MovieLens Small Dataset.

It contains movie information and user ratings.

Main files:

- `movies.csv` – Contains movie IDs, titles and genres.
- `ratings.csv` – Contains user IDs, movie IDs, ratings and timestamps.

The rating matrix is created using users as rows and movies as columns. Missing ratings are represented using NaN.

## 5. Project Structure

```text
MovieSongRecommender/
│
├── data/
│   └── raw/
│       ├── movies.csv
│       └── ratings.csv
│
├── src/
│   ├── data_loader.py
│   ├── similarity.py
│   ├── recommender.py
│   ├── evaluation.py
│   ├── svd_model.py
│   └── visualization.py
│
├── tests/
│   ├── test_similarity.py
│   ├── test_recommender.py
│   └── test_evaluation.py
│
├── outputs/
│   ├── plots/
│   ├── model_comparison.csv
│   ├── model_predictions.csv
│   └── model_results_table.csv
│
├── main.py
├── requirements.txt
└── README.md
```

## 6. Mathematical Concepts

### Dot Product

The dot product is calculated by multiplying corresponding vector values and adding the results.

### L1 Norm

L1 Norm is the sum of the absolute values of all vector elements.

### L2 Norm

L2 Norm is the square root of the sum of squared vector elements.

### Cosine Similarity

Cosine Similarity measures the similarity between two vectors using their dot product and L2 norms.

\[
Cosine(A,B)=\frac{A\cdot B}{||A||_2||B||_2}
\]

The implementation uses common rated entries and mean-centers the ratings before calculating similarity.

## 7. Recommendation Methods

### User-Based Recommendation

The system finds users with similar rating patterns and uses their ratings to recommend movies.

### Item-Based Recommendation

The system compares movie rating patterns to identify movies similar to a selected movie.

### Rating Prediction

The system predicts a user's rating using a weighted average of ratings from similar users. If suitable neighbours are unavailable, it uses a movie average or global average.

## 8. SVD Model

Singular Value Decomposition is used to create a low-rank approximation of the rating matrix.

The project uses 20 components for its SVD model and compares its predictions with the Cosine Similarity model.

## 9. Model Evaluation

The models are evaluated using an 80:20 train-test split with a fixed random state of 42.

The same test ratings are used to compare both models.

### Evaluation Results

| Model | RMSE | MAE |
|---|---:|---:|
| Cosine Similarity | 0.9834 | 0.7590 |
| SVD | 0.9303 | 0.7177 |

SVD performed better in this experiment because it achieved lower RMSE and MAE.

RMSE measures prediction error while giving greater weight to larger errors. MAE measures the average absolute prediction error. Lower values indicate better performance.

## 10. Visualizations

The project generates the following plots:

1. Model Comparison
2. Actual vs Predicted Ratings
3. Rating Distribution
4. User Similarity Heatmap

The plots are saved inside `outputs/plots/`.

## 11. Installation and Execution

Clone the repository and open the project folder.

Create a virtual environment:

```bash
python3 -m venv venv
```

Activate it on macOS:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the recommendation system:

```bash
python src/recommender.py
```

Run model evaluation:

```bash
python src/evaluation.py
```

Generate visualizations:

```bash
python src/visualization.py
```

Run unit tests:

```bash
python -m unittest discover -s tests -v
```

## 12. Unit Testing

The project contains 14 unit tests covering:

- Dot Product
- L1 and L2 Norms
- Cosine Similarity
- Rating Prediction
- Movie Recommendations
- RMSE and MAE calculations

All 14 tests passed during the latest test run.

## 13. Conclusion

This project demonstrates how mathematical concepts such as vectors, dot products, norms, matrices and cosine similarity can be used to develop a movie recommendation system.

The experiment also compares a similarity-based approach with a low-rank SVD approach. In the current evaluation, SVD achieved lower prediction error than Cosine Similarity.

The project helped demonstrate the use of mathematical techniques in a practical recommendation application.