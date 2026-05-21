import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
movies = pd.read_csv("movies.csv")

# Keep important columns
movies = movies[['title', 'genres']]

# Fill empty values
movies['genres'] = movies['genres'].fillna('')

# Convert text into numbers
cv = CountVectorizer()

count_matrix = cv.fit_transform(movies['genres'])

# Calculate similarity
similarity = cosine_similarity(count_matrix)

# Recommendation function
def recommend(movie_name):

    movie_index = movies[movies['title'] == movie_name].index[0]

    distances = similarity[movie_index]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    print("\nRecommended Movies:\n")

    for i in movie_list:
        print(movies.iloc[i[0]].title)

# User input
movie_name = input("Enter your favorite movie: ")

recommend(movie_name);