\# Movie Ratings Analysis and Recommender



Analyses MovieLens ratings and recommends 5 movies per user using user-based and item-based collaborative filtering.



\## Setup

1\. Download `ml-latest-small.zip` from https://files.grouplens.org/datasets/movielens/ml-latest-small.zip

2\. Copy `movies.csv` and `ratings.csv` into this folder.

3\. Install: `pip install -r requirements.txt`

4\. Run: `python movie\_recommender.py`



\## Method

\- Data analysis: top genres, rating distribution, most active users

\- Models: cosine-similarity user-based and item-based collaborative filtering

\- Evaluation: MAE, RMSE, like/dislike accuracy, compared against an average-rating baseline

