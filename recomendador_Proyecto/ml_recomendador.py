import pandas as pd
import random

ratings = pd.read_csv(
    'u.data',
    sep='\t',
    names=['userId', 'movieId', 'rating', 'timestamp']
)

movies = pd.read_csv(
    'u.item',
    sep='|',
    encoding='latin-1',
    names=[
        'movieId', 'title', 'release_date', 'video_release_date', 'url',
        'unknown','Action','Adventure','Animation','Children','Comedy','Crime',
        'Documentary','Drama','Fantasy','Film-Noir','Horror','Musical','Mystery',
        'Romance','Sci-Fi','Thriller','War','Western'
    ]
)

movies = movies[['movieId', 'title']]
df = pd.merge(ratings, movies, on='movieId').drop(columns=['timestamp'])

print("DATA UNIDA:")
print(df.head())

user_ratings = df.pivot_table(
    index='userId',
    columns='title',
    values='rating',
    aggfunc='mean'
)

user_ratings = user_ratings.dropna(thresh=10, axis=1).fillna(0)
print("\nMATRIZ user_ratings:")
print(user_ratings)

item_similarity_df = user_ratings.corr(method='pearson')

print("\nMATRIZ DE SIMILITUD:")
print(item_similarity_df.head())

def get_similar_movies(movie_name, user_rating):
    if movie_name not in item_similarity_df.columns:
        print(f"\nERROR: La película no existe en la matriz: {movie_name}")
        return pd.Series(dtype=float)

    similarity_vector = item_similarity_df[movie_name]
    weighted_similarity = similarity_vector * (user_rating - 2.5)
    return weighted_similarity.sort_values(ascending=False)


all_movies = list(item_similarity_df.columns)
random_movies = random.sample(all_movies, 5)
action_lover = [(movie, random.randint(1,5)) for movie in random_movies]

print("\nPELÍCULAS ELEGIDAS ALEATORIAMENTE:")
for m, r in action_lover:
    print(f"{m}  →  Rating: {r}")


similar_movies_list = []

for movie, rating in action_lover:
    similar_score = get_similar_movies(movie, rating)
    df_temp = pd.DataFrame(similar_score).T
    similar_movies_list.append(df_temp)

similar_movies = pd.concat(similar_movies_list, ignore_index=True)
final_recommendations = similar_movies.sum().sort_values(ascending=False)
final_recommendations = final_recommendations.drop(
    [m for m, r in action_lover if m in final_recommendations.index]
)

print("\n\nRECOMENDACIONES FINALES (TOP 30)\n")
print(final_recommendations.head(30))

