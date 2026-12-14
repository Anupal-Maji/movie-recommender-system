import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. Load MovieLens (small)
movies = pd.read_csv('movies.csv')
ratings = pd.read_csv('ratings.csv')

# 2. Data analysis
print('Ratings:', len(ratings), '| Users:', ratings.userId.nunique(), '| Movies:', ratings.movieId.nunique())

genre_movies = movies.genres.str.split('|').explode().value_counts()
print('\nMost common genres (movies):\n', genre_movies.head(10))

merged = ratings.merge(movies, on='movieId')
genre_ratings = merged.assign(genre=merged.genres.str.split('|')).explode('genre')['genre'].value_counts()
print('\nMost-rated genres (ratings):\n', genre_ratings.head(10))

print('\nRating distribution:\n', ratings.rating.value_counts().sort_index())
print('\nMost active users:\n', ratings.userId.value_counts().head(10))

# 3. Keep movies with at least 20 ratings (keeps the similarity matrices small)
counts = ratings.movieId.value_counts()
ratings = ratings[ratings.movieId.isin(counts[counts >= 20].index)]
print('\nAfter filtering:', len(ratings), 'ratings,', ratings.movieId.nunique(), 'movies')

# 4. Split and build the user x movie matrix from training data only
train, test = train_test_split(ratings, test_size=0.2, random_state=42)
R_df = train.pivot_table(index='userId', columns='movieId', values='rating', fill_value=0)
R = R_df.values
M = (R > 0).astype(float)                      # 1 where a rating exists
user_pos = {u: i for i, u in enumerate(R_df.index)}
movie_pos = {m: j for j, m in enumerate(R_df.columns)}
global_mean = train.rating.mean()

# 5. Two collaborative filtering models
def user_based(R, M):
    S = cosine_similarity(R)                   # user-user similarity
    np.fill_diagonal(S, 0)
    return S @ R, np.abs(S) @ M

def item_based(R, M):
    S = cosine_similarity(R.T)                 # movie-movie similarity
    np.fill_diagonal(S, 0)
    return R @ S, M @ np.abs(S)

def full_predictions(model):
    num, den = model(R, M)
    safe_den = np.where(den > 0, den, 1)
    pred = np.where(den > 0, num / safe_den, global_mean)
    return np.clip(pred, 0.5, 5)

# 6. Evaluate on the held-out test ratings
results = {}
baseline_mae = None
for name, model in [('User-based', user_based), ('Item-based', item_based)]:
    P = full_predictions(model)
    t = test[test.userId.isin(user_pos) & test.movieId.isin(movie_pos)]
    ui = t.userId.map(user_pos).values
    mi = t.movieId.map(movie_pos).values
    pred = P[ui, mi]
    actual = t.rating.values
    mae = mean_absolute_error(actual, pred)
    rmse = np.sqrt(mean_squared_error(actual, pred))
    acc = np.mean((pred >= 3.5) == (actual >= 4))   # liked vs not liked
    coverage = len(t) / len(test)
    baseline_mae = mean_absolute_error(actual, np.full(len(actual), global_mean))
    results[name] = (mae, rmse, acc, P)
    print(f'\n=== {name} ===')
    print(f'MAE: {mae:.3f} | RMSE: {rmse:.3f}')
    print(f'Like/dislike accuracy: {acc:.3f}')
    print(f'Test coverage: {coverage:.1%}')

print(f'\nBaseline MAE (always predict the average rating): {baseline_mae:.3f}')

# 7. Pick the better model by MAE and recommend 5 unseen movies
best = min(results, key=lambda k: results[k][0])
print('\nBest model:', best)

titles = movies.set_index('movieId').title

def recommend(uid, P, n=5):
    i = user_pos[uid]
    scores = P[i].copy()
    scores[R[i] > 0] = -np.inf                 # skip movies the user already rated
    top = np.argsort(scores)[::-1][:n]
    return [(titles[R_df.columns[j]], round(scores[j], 2)) for j in top]

sample_user = R_df.index[0]
print(f'\nTop 5 recommendations for user {sample_user}:')
for model_name in results:
    print(f'  {model_name}:')
    for title, score in recommend(sample_user, results[model_name][3]):
        print(f'    {title}  (predicted {score})')