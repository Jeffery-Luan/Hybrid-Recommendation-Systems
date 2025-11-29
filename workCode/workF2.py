import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import numpy as np

import numpy as np
import random


def recommend_multi_random(isbns, cosine_sim, book_indices,
                           books , num_recommendations=10):
    all_recommendations = []
    for isbn in isbns:
        if isbn not in book_indices:
            continue
        idx = book_indices[isbn]
        sim_scores = list(enumerate(cosine_sim[idx]))
        # Get the top N recommendations with the highest similarity
        top_indices = np.argpartition([s[1] for s in sim_scores],
                                      -num_recommendations)[
                      -num_recommendations:]
        # Add to total recommendation list
        all_recommendations.extend(
            [books['ISBN'].iloc[sim_scores[i][0]] for i in top_indices])

    # Randomly select final recommendations from the merged recommendation list
    if len(all_recommendations) > num_recommendations:
        return random.sample(all_recommendations, num_recommendations)
    else:
        return all_recommendations


def recommend_multi_sorted(isbns, cosine_sim, book_indices,
                           books, num_recommendations=10):
    recommendations = {}
    for isbn in isbns:
        if isbn not in book_indices:
            continue
        idx = book_indices[isbn]
        sim_scores = list(enumerate(cosine_sim[idx]))
        # Only get the top N recommendations with the highest similarity for aggregation
        top_indices = np.argpartition([s[1] for s in sim_scores],
                                      -num_recommendations)[
                      -num_recommendations:]
        for i in top_indices:
            isbn_rec = books['ISBN'].iloc[sim_scores[i][0]]
            if isbn_rec not in recommendations:
                recommendations[isbn_rec] = sim_scores[i][1]
            else:
                recommendations[isbn_rec] += sim_scores[i][1]

    # Sort by cumulative similarity score
    sorted_recommendations = sorted(recommendations.items(),
                                    key=lambda x: x[1], reverse=True)
    top_recommendations = [rec[0] for rec in
                           sorted_recommendations[:num_recommendations]]
    return top_recommendations


def recommend_multi(isbns, cosine_sim, book_indices, ratings, user_id, books,num_recommendations=10):
    # Get the ISBN collection of books that the user has rated
    user_rated_isbns = set(ratings[ratings['User-ID'] == user_id]['ISBN'])
    recommendations = {}

    # Iterate through the list of ISBNs that the user is interested in
    for isbn in isbns:
        # Make sure the book is in the index map
        if isbn in book_indices:
            idx = book_indices[isbn]
            # Get the similarity score array of the current book
            sim_scores = cosine_sim[idx]
            # Use argsort to get the index with the highest similarity score from high to low
            top_indices = np.argsort(sim_scores)[-num_recommendations:]

            # Cumulative similarity score
            for i in top_indices:
                recommendations[i] = recommendations.get(i, 0) + sim_scores[i]

    # Sort recommendations by score and get the ISBN of the recommended book
    sorted_recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
    recommended_isbns = [books['ISBN'].iloc[i[0]] for i in sorted_recommendations]

    # Filter out books that users have rated
    filtered_recommendations = [isbn for isbn in recommended_isbns if isbn not in user_rated_isbns][
                               :num_recommendations]

    if len(filtered_recommendations) < num_recommendations:
        additional_isbns = [isbn for isbn in recommended_isbns if isbn in user_rated_isbns]
        filtered_recommendations.extend(additional_isbns[:num_recommendations - len(filtered_recommendations)])

    assert (len(filtered_recommendations) == num_recommendations or filtered_recommendations == [])
    return filtered_recommendations

def recommend_multi2(isbns, cosine_sim, book_indices, ratings, user_id, num_recommendations=10):
    user_ratings = ratings[ratings['User-ID'] == user_id]
    user_rated_isbns = set(user_ratings['ISBN'])
    recommendations = {}

    # Iterate through the list of ISBNs that the user is interested in
    for isbn in isbns:
        if isbn in book_indices:
            idx = book_indices[isbn]
            sim_scores = cosine_sim[idx]
            user_rating = user_ratings[user_ratings['ISBN'] == isbn]['Book-Rating'].iloc[0]
            normalized_rating = (user_rating - 1) / 9  # Normalize ratings from 1-10 to 0-1

            # Get the similarity score array of the current book
            top_indices = np.argsort(sim_scores)[-num_recommendations:]

            # Cumulative weighted similarity score
            for i in top_indices:
                if i not in user_rated_isbns:  # Only consider books that have not been rated by users
                    recommendations[i] = recommendations.get(i, 0) + sim_scores[i] * normalized_rating

    # Normalized recommendation score
    if recommendations:
        max_score = max(recommendations.values())
        min_score = min(recommendations.values())
        for key in recommendations:
            recommendations[key] = (recommendations[key] - min_score) / (max_score - min_score) if max_score > min_score else 1

    # Sort recommendations by score and get the ISBN of the recommended book
    sorted_recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
    recommended_isbns = [(book_indices.index[i[0]], i[1]) for i in sorted_recommendations][:num_recommendations]

    return recommended_isbns


def recommend_multi3(isbns, cosine_sim, book_indices, ratings, user_id, num_recommendations=10):
    user_ratings = ratings[ratings['User-ID'] == user_id]
    user_rated_isbns = set(user_ratings['ISBN'])
    recommendations = {}

    # Iterate through the list of ISBNs that the user is interested in
    for isbn in isbns:
        if isbn in book_indices:
            idx = book_indices[isbn]
            sim_scores = cosine_sim[idx]
            user_rating = user_ratings[user_ratings['ISBN'] == isbn]['Book-Rating'].iloc[0]
            normalized_rating = (user_rating - 1) / 9  # Normalize ratings from 1-10 to 0-1

            # Get the similarity score array of the current book
            top_indices = np.argsort(sim_scores)[-num_recommendations:]

            # Cumulative weighted similarity score
            for i in top_indices:
                if i not in user_rated_isbns:  # Only consider books that have not been rated by users
                    recommendations[i] = recommendations.get(i, 0) + sim_scores[i] * normalized_rating

    # Normalized recommendation score 
    if recommendations:
        mean_score = np.mean(list(recommendations.values()))
        std_score = np.std(list(recommendations.values()))
        for key in recommendations:
            if std_score > 0:
                recommendations[key] = (recommendations[key] - mean_score) / std_score
            else:
                recommendations[key] = 0  # If the standard deviation is zero, set the score to 0

    # Sort recommendations by score and get the ISBN of the recommended book
    sorted_recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
    recommended_isbns = [(book_indices.index[i[0]], i[1]) for i in sorted_recommendations][:num_recommendations]

    return recommended_isbns


def recommend_multi3(isbns, cosine_sim, book_indices, ratings, user_id, num_recommendations=10):
    user_ratings = ratings[ratings['User-ID'] == user_id]
    user_rated_isbns = set(user_ratings['ISBN'])
    if(user_rated_isbns == set()):
        return []
    recommendations = {}

    # Iterate through the list of ISBNs that the user is interested in
    for isbn in isbns:
        if isbn in book_indices:
            idx = book_indices[isbn]
            sim_scores = cosine_sim[idx]
            user_rating = user_ratings[user_ratings['ISBN'] == isbn]['Book-Rating'].iloc[0]
            normalized_rating = (user_rating - 1) / 9  # Normalize ratings from 1-10 to 0-1

            # Get the similarity score array of the current book
            top_indices = np.argsort(sim_scores)[-num_recommendations:]

            # Cumulative weighted similarity score
            for i in top_indices:
                if i not in user_rated_isbns:  # Only consider books that have not been rated by users
                    recommendations[i] = recommendations.get(i, 0) + sim_scores[i] * normalized_rating

    # Normalized recommendation score
    if recommendations:
        max_score = max(recommendations.values())
        min_score = min(recommendations.values())
        for key in recommendations:
            recommendations[key] = (recommendations[key] - min_score) / (max_score - min_score) if max_score > min_score else 1

    # Sort recommendations by score and get the ISBN of the recommended book
    sorted_recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
    recommended_isbns = [(book_indices.index[i[0]], i[1]) for i in sorted_recommendations][:num_recommendations]

    return recommended_isbns


def recommend_multi_scaled(isbns, cosine_sim, book_indices, ratings, user_id, books,num_recommendations=10):
    user_rated_isbns = set(ratings[ratings['User-ID'] == user_id]['ISBN'])
    recommendations = {}

    for isbn in isbns:
        if isbn not in book_indices:
            continue
        idx = book_indices[isbn]
        sim_scores = list(enumerate(cosine_sim[idx]))
        # Increase the number of alternatives
        top_indices = np.argpartition([s[1] for s in sim_scores], -num_recommendations * 3)[-num_recommendations * 3:]
        for i in top_indices:
            recommended_idx = sim_scores[i][0]
            recommendations[recommended_idx] = recommendations.get(recommended_idx, 0) + sim_scores[i][1]

    sorted_recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
    recommended_isbns = [books['ISBN'].iloc[i[0]] for i in sorted_recommendations]

    filtered_recommendations = [isbn for isbn in recommended_isbns if isbn not in user_rated_isbns][
                               :num_recommendations]

    scores = [recommendations[book_indices[isbn]] for isbn in filtered_recommendations]
    max_score = max(scores) if scores else 0
    min_score = min(scores) if scores else 0
    scaled_scores = [(score - min_score) / (max_score - min_score) * 100 if max_score > min_score else 100 for score in
                     scores]

    return list(zip(filtered_recommendations, scaled_scores))


def recommend_multi_scaled2(isbns, cosine_sim, book_indices, ratings, user_id, books,num_recommendations=10):
    user_rated_isbns = set(ratings[ratings['User-ID'] == user_id]['ISBN'])
    recommendations = {}

    # Iterate through each ISBN and aggregate the similarity scores
    for isbn in isbns:
        if isbn not in book_indices:
            continue
        idx = book_indices[isbn]
        sim_scores = list(enumerate(cosine_sim[idx]))
        # Increase the number of alternatives to ensure there are enough recommendations after filtering
        top_indices = np.argpartition([s[1] for s in sim_scores], -num_recommendations * 3)[-num_recommendations * 3:]
        for i in top_indices:
            recommended_idx = sim_scores[i][0]
            recommendations[recommended_idx] = recommendations.get(recommended_idx, 0) + sim_scores[i][1]

    # Increase the number of alternatives to ensure there are enough recommendations after filtering
    sorted_recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
    recommended_isbns = [books['ISBN'].iloc[i[0]] for i in sorted_recommendations]

    # Filter out books that users have rated
    filtered_recommendations = [isbn for isbn in recommended_isbns if isbn not in user_rated_isbns][
                               :num_recommendations]

    # Extract recommended scores and scale by new rules
    scores = [recommendations[book_indices[isbn]] for isbn in filtered_recommendations]
    max_score = max(scores) if scores else 0
    # The minimum score is set to 0, and the scale is scaled according to the maximum score
    scaled_scores = [(score / max_score) * 100 if max_score > 0 else 0 for score in scores]

    return list(zip(filtered_recommendations, scaled_scores))

import numpy as np

def recommend_multi_scaled3(isbns, cosine_sim, book_indices, ratings, user_id, books,num_recommendations=10):
    user_rated_isbns = set(ratings[ratings['User-ID'] == user_id]['ISBN'])
    if(user_rated_isbns == set()):
        return []
    recommendations = {}

    # Iterate through each ISBN and aggregate the similarity scores
    for isbn in isbns:
        if isbn not in book_indices:
            continue
        idx = book_indices[isbn]
        sim_scores = list(enumerate(cosine_sim[idx]))
        # Increase the number of alternatives to ensure there are enough recommendations after filtering
        top_indices = np.argpartition([s[1] for s in sim_scores], -num_recommendations * 3)[-num_recommendations * 3:]
        for i in top_indices:
            recommended_idx = sim_scores[i][0]
            recommendations[recommended_idx] = recommendations.get(recommended_idx, 0) + sim_scores[i][1]

    # Sort and extract recommended ISBNs based on cumulative scores
    sorted_recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
    recommended_isbns = [books['ISBN'].iloc[i[0]] for i in sorted_recommendations]

    # Filter out books that users have rated
    filtered_recommendations = [isbn for isbn in recommended_isbns if isbn not in user_rated_isbns][
                               :num_recommendations]

    # Extract recommended scores and scale by new rules
    scores = [recommendations[book_indices[isbn]] for isbn in filtered_recommendations]
    max_score = max(scores) if scores else 0
    # The minimum score is set to 0, and the scale is scaled according to the maximum score
    scaled_scores = [(score / max_score) * 100 if max_score > 0 else 0 for score in scores]

    return list(zip(filtered_recommendations, scaled_scores))


def calculate_performance_metrics(test_ratings, cosine_sim, book_indices, train_ratings, books, threshold=7, re_threshold=7,
                                  top_n=10):
    TP = 0
    FP = 0
    FN = 0
    TN = 0

    test_ratings = pd.DataFrame(test_ratings)
    train_ratings = pd.DataFrame(train_ratings)

    filtered_test_ratings = test_ratings[test_ratings['Book-Rating'] >= threshold]
    filtered_train_ratings = train_ratings[train_ratings['Book-Rating'] >= re_threshold]

    # Then group by User-ID to aggregate each user's ISBN into a list
    grouped_filtered_test_ratings = filtered_test_ratings.groupby('User-ID')['ISBN'].apply(list)
    grouped_filtered_train_ratings = filtered_train_ratings.groupby('User-ID')['ISBN'].apply(list)
    all_isbns_count = len(books['ISBN'])

    # Iterate over each user and their corresponding ISBN list
    for user_id, isbns in tqdm(list(grouped_filtered_test_ratings.items()), desc='计算性能指标'):
        # Books that the user is actually interested in (rated above the threshold)
        actual_likes = set(isbns)
        actual_likes_old = grouped_filtered_train_ratings.get(user_id, [])

        rec_isbns = set(recommend_multi(actual_likes_old, cosine_sim, book_indices, train_ratings, user_id, books,
                                        num_recommendations=top_n))  # 10 recommendations

        TP += len(rec_isbns & actual_likes)  # Recommend and like
        FP += len(rec_isbns - actual_likes)  # Recommend and dislike
        FN += len(actual_likes - rec_isbns)  # Not recommended but like it
        TN = all_isbns_count - len(rec_isbns | actual_likes)

    precision = TP / (TP + FP) if TP + FP > 0 else 0
    recall = TP / (TP + FN) if TP + FN > 0 else 0
    accuracy = (TP + TN) / (TP + FP + FN + TN) if TP + FP + FN + TN > 0 else 0

    return precision, recall, accuracy, TP, FP, FN, TN


def f_measure(tp, fp, fn, beta=1.0):
    """
    Calculate the F-Measure (F-Score) based on the provided values of true positives (TP),
    false positives (FP), false negatives (FN), and a beta value which represents the
    weight of recall in the harmonic mean.

    Parameters:
    - tp (int): Number of true positives
    - fp (int): Number of false positives
    - fn (int): Number of false negatives
    - beta (float): The beta value, indicating the weight of recall

    Returns:
    - float: The calculated F-Measure
    """
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    if precision == 0 or recall == 0:
        return 0  # Avoid division by zero in F-Score calculation

    beta_squared = beta ** 2
    f_score = (1 + beta_squared) * (precision * recall) / (
            (beta_squared * precision) + recall)
    return f_score


def generate_user_recommendations(user_id, cosine_sim, book_indices, ratings, books,num_recommendations=10):
    # Check if user ID exists in rating data
    if user_id not in ratings['User-ID'].values:
        print("User ID not found in ratings dataset.")
        return []

    # Get the ISBN list of books rated by this user
    user_rated_isbns = ratings[ratings['User-ID'] == user_id]['ISBN'].tolist()
    #print(user_id, user_rated_isbns)

    # Use the recommendation_multi_scaled function to get the recommendation list with recommendation index
    recommendations_with_scores = recommend_multi_scaled2(user_rated_isbns,
                                                          cosine_sim,
                                                          book_indices,
                                                          ratings, user_id, books,num_recommendations)

    # Directly returns the ISBN list with recommended index
    return recommendations_with_scores


def data_preprocessing(books):
    books['combined_features'] = books['Book-Title'] + " " + books[
        'Book-Author'] + books['Year-Of-Publication'].astype(str) + " " + books['Book-Publisher']
    return books


def get_TF_IDF_matrix(books):
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(books['combined_features'])
    return tfidf_matrix


def get_cos_simi_matrix(tfidf_matrix):
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return cosine_sim


def get_book_index_map(books):
    book_indices = pd.Series(books.index, index=books['ISBN']).drop_duplicates()
    return book_indices

def main():
    # Loading data
    books = pd.read_csv('BX-Books.csv', encoding='latin-1')
    ratings = pd.read_csv('BX-Ratings.csv', encoding='latin-1')
    user_id = ratings['User-ID'].iloc[10]
    first_isbn = ratings[ratings['User-ID'] == user_id]['ISBN'].iloc[0]
    # Creates a Boolean Series that represents which of all ISBNs are equal to first_isbn
    isbn_in_list = ratings[ratings['User-ID'] == user_id]['ISBN'].isin([first_isbn])
    # Check if there is at least 1 True
    is_present = isbn_in_list.any()
    print(is_present)

    # Data preprocessing
    books = data_preprocessing(books)

    # Create TF-IDF matrix
    tfidf_matrix = get_TF_IDF_matrix(books)

    # Create a cosine similarity matrix
    cosine_sim = get_cos_simi_matrix(tfidf_matrix)

    # Create book index mapping
    book_indices = get_book_index_map(books)

    # Split the data into training set and test set
    train_ratings, test_ratings = train_test_split(ratings, test_size=0.20, random_state=42)

    test_id = test_ratings['User-ID'].iloc[10]
    print(test_id)
    print('#', generate_user_recommendations(test_id, cosine_sim, book_indices, train_ratings,books,num_recommendations=10))

    print(53520 in test_ratings['User-ID'])
    print(53520 in train_ratings['User-ID'])

    first_isbn = '0446605408'
    # Creates a Boolean Series that represents which of all ISBNs are equal to first_isbn
    isbn_in_list = test_ratings[test_ratings['User-ID'] == test_id]['ISBN'].isin([first_isbn])
    # Check if there is at least 1 True
    is_present = isbn_in_list.any()
    print(is_present)
    # Set a threshold of interest, such as 7
    interest_threshold = 7
    precision, recall, accuracy, TP, FP, FN, TN = calculate_performance_metrics(test_ratings, cosine_sim, book_indices,
                                                                                train_ratings, books,threshold=7,re_threshold=7 ,top_n=10)
    print(f"Precision: {precision}, Recall: {recall}, Accuracy: {accuracy}")
    print(f"TP: {TP}, FP: {FP}, FN: {FN}, TN: {TN}")

    f_score = f_measure(tp=TP, fp=FP, fn=FN, beta=1.0)
    print(f"Calculated F-Score: {f_score}")

#main()