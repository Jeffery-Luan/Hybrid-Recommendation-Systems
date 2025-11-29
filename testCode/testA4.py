import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from tqdm import tqdm
import math
from collections import defaultdict

import workF1
import workF2
import workF3
import testA1


def log_weight(x):
    return math.log(1 + x)


def exp_weight(x, alpha=0.5):  # alpha < 1 can amplify the weight
    return x ** alpha


def weighted_linear_combination(recommended_indices_workF1, recommended_indices_workF2, recommended_indices_workF3, WF1,
                                WF2, WF3, top_n):
    # Create dictionary to summarize ISBN and weighted recommendation index
    isbn_scores = {}

    # Iterate through each list and apply weights
    for isbn, score in recommended_indices_workF1:
        if isbn in isbn_scores:
            isbn_scores[isbn] += score * WF1
        else:
            isbn_scores[isbn] = score * WF1

    for isbn, score in recommended_indices_workF2:
        if isbn in isbn_scores:
            isbn_scores[isbn] += score * WF2
        else:
            isbn_scores[isbn] = score * WF2

    for isbn, score in recommended_indices_workF3:
        if isbn in isbn_scores:
            isbn_scores[isbn] += score * WF3
        else:
            isbn_scores[isbn] = score * WF3

    # Convert dictionary to list and sort by recommendation index descending order
    sorted_books = sorted(isbn_scores.items(), key=lambda x: x[1], reverse=True)

    # Select the top_n ISBNs
    top_isbns = [isbn for isbn, _ in sorted_books[:top_n]]

    return top_isbns


def weighted_log_combination(recommended_indices_workF1, recommended_indices_workF2, recommended_indices_workF3, WF1,
                             WF2, WF3, top_n):
    # Logarithmic transformation of weights
    log_weights = [log_weight(WF1), log_weight(WF2), log_weight(WF3)]
    total_weight = sum(log_weights)
    normalized_weights = [w / total_weight for w in log_weights]

    # Create dictionary to summarize ISBN and weighted recommendation index
    isbn_scores = {}

    # Iterate over each list and apply logarithmic weighting
    for isbn, score in recommended_indices_workF1:
        if isbn in isbn_scores:
            isbn_scores[isbn] += score * normalized_weights[0]
        else:
            isbn_scores[isbn] = score * normalized_weights[0]

    for isbn, score in recommended_indices_workF2:
        if isbn in isbn_scores:
            isbn_scores[isbn] += score * normalized_weights[1]
        else:
            isbn_scores[isbn] = score * normalized_weights[1]

    for isbn, score in recommended_indices_workF3:
        if isbn in isbn_scores:
            isbn_scores[isbn] += score * normalized_weights[2]
        else:
            isbn_scores[isbn] = score * normalized_weights[2]

    # Convert dictionary to list and sort by recommendation index descending order
    sorted_books = sorted(isbn_scores.items(), key=lambda x: x[1], reverse=True)

    # Select top_n ISBNs
    top_isbns = [isbn for isbn, _ in sorted_books[:top_n]]

    return top_isbns


def weighted_log_voting(recommended_indices_workF1, recommended_indices_workF2, recommended_indices_workF3, WF1, WF2,
                        WF3, top_n):
    # Logarithmic transformation of weights
    log_weights = [log_weight(WF1), log_weight(WF2), log_weight(WF3)]
    total_weight = sum(log_weights)
    normalized_weights = [w / total_weight for w in log_weights]

    # Calculate score using Borda counting method
    isbn_scores = defaultdict(float)
    for weight, recommendations in zip(normalized_weights, [recommended_indices_workF1, recommended_indices_workF2,
                                                            recommended_indices_workF3]):
        n = len(recommendations)
        for rank, (isbn, _) in enumerate(recommendations):
            isbn_scores[isbn] += weight * (n - rank)

    # Convert dictionary to list and sort by recommendation index descending order
    sorted_books = sorted(isbn_scores.items(), key=lambda x: x[1], reverse=True)

    # Select top_n ISBNs
    top_isbns = [isbn for isbn, _ in sorted_books[:top_n]]

    return top_isbns


def weighted_combination_log_exp(recommended_indices_workF1, recommended_indices_workF2, recommended_indices_workF3,
                                 WF1, WF2, WF3, top_n):
    # Logarithmic or exponential transformation of weights
    log_weight_WF1 = log_weight(WF1)
    exp_weight_WF2 = exp_weight(WF2, alpha=0.5)
    log_weight_WF3 = log_weight(WF3)

    weights = [log_weight_WF1, exp_weight_WF2, log_weight_WF3]
    total_weight = sum(weights)
    normalized_weights = [w / total_weight for w in weights]

    # Create dictionary to summarize ISBN and weighted recommendation index
    isbn_scores = defaultdict(float)

    # Iterate over each list and apply weighting
    for isbn, score in recommended_indices_workF1:
        isbn_scores[isbn] += score * normalized_weights[0]

    for isbn, score in recommended_indices_workF2:
        isbn_scores[isbn] += score * normalized_weights[1]

    for isbn, score in recommended_indices_workF3:
        isbn_scores[isbn] += score * normalized_weights[2]

    # Convert dictionary to list and sort by recommendation index descending order
    sorted_books = sorted(isbn_scores.items(), key=lambda x: x[1], reverse=True)

    # Select top_n ISBNs
    top_isbns = [isbn for isbn, _ in sorted_books[:top_n]]

    return top_isbns


def weighted_log_exp_voting(recommended_indices_workF1, recommended_indices_workF2, recommended_indices_workF3, WF1,
                            WF2, WF3, top_n):
    # Logarithmic or exponential transformation of weights
    log_weight_WF1 = log_weight(WF1)
    exp_weight_WF2 = exp_weight(WF2, alpha=0.5)
    log_weight_WF3 = log_weight(WF3)

    weights = [log_weight_WF1, exp_weight_WF2, log_weight_WF3]
    total_weight = sum(weights)
    normalized_weights = [w / total_weight for w in weights]

    # Calculate score using Borda counting method
    isbn_scores = defaultdict(float)
    for weight, recommendations in zip(normalized_weights, [recommended_indices_workF1, recommended_indices_workF2,
                                                            recommended_indices_workF3]):
        n = len(recommendations)
        for rank, (isbn, _) in enumerate(recommendations):
            isbn_scores[isbn] += weight * (n - rank)

    # Convert dictionary to list and sort by recommendation index descending order
    sorted_books = sorted(isbn_scores.items(), key=lambda x: x[1], reverse=True)

    # Select top_n ISBNs
    top_isbns = [isbn for isbn, _ in sorted_books[:top_n]]

    return top_isbns


def weighted_log_exp_voting(recommended_indices_workF1, recommended_indices_workF2, recommended_indices_workF3, WF1,
                            WF2, WF3, top_n):
    # Logarithmic or exponential transformation of weights
    log_weight_WF1 = log_weight(WF1)
    exp_weight_WF2 = exp_weight(WF2, alpha=1.5)
    log_weight_WF3 = log_weight(WF3)

    weights = [log_weight_WF1, exp_weight_WF2, log_weight_WF3]
    total_weight = sum(weights)
    normalized_weights = [w / total_weight for w in weights]

    # Calculate score using Borda counting method
    isbn_scores = defaultdict(float)
    for weight, recommendations in zip(normalized_weights, [recommended_indices_workF1, recommended_indices_workF2,
                                                            recommended_indices_workF3]):
        n = len(recommendations)
        for rank, (isbn, _) in enumerate(recommendations):
            isbn_scores[isbn] += weight * (n - rank)

    # Convert dictionary to list and sort by recommendation index descending order
    sorted_books = sorted(isbn_scores.items(), key=lambda x: x[1], reverse=True)

    # Select top_n ISBNs
    top_isbns = [isbn for isbn, _ in sorted_books[:top_n]]

    return top_isbns

def filter_users_by_max_ratings(dataframe, n):
    # Count the number of reviews for each user
    user_rating_counts = dataframe['User-ID'].value_counts()
    # Filter out user IDs whose number of reviews does not exceed n
    users_to_keep = user_rating_counts[user_rating_counts <= n].index
    # Return the filtered DataFrame
    return dataframe[dataframe['User-ID'].isin(users_to_keep)]

def filter_books_by_max_ratings(dataframe, n):
    # Calculate the number of reviews for each book
    book_rating_counts = dataframe['ISBN'].value_counts()
    # Filter out ISBNs of books that have been reviewed no more than n times
    books_to_keep = book_rating_counts[book_rating_counts <= n].index
    # Return the filtered DataFrame
    return dataframe[dataframe['ISBN'].isin(books_to_keep)]



def main():

    print("\nStarting...\n")
    books_path = 'BX-Books.csv'
    ratings_path = 'BX-Ratings.csv'
    users_path = '8p.csv'

    new_books_path = 'BX-NewBooks.csv'
    new_ratings_path = 'BX-NewBooksRatings.csv'
    new_users_path = "8n.csv"
    test_size = 0.2
    random_state = 42

    train_data, test_data, books, full_data = workF3.load_and_split_data2(books_path, ratings_path,
                                                                          users_path, test_size=test_size,
                                                                          random_state=random_state)

    train_data, test_data, new_books, new_full_data = workF3.load_and_split_data2(new_books_path, new_ratings_path,
                                                                          new_users_path, test_size=test_size,
                                                                          random_state=random_state)

    books = pd.concat([books, new_books], ignore_index=True)

    full_data = pd.concat([full_data, new_full_data], ignore_index=True)

    full_data.to_csv("n1.csv")
    books.to_csv("n2.csv")




    for train_index, test_index in kf.split(X):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]

    for max_rating_user in tqdm([1,2,4,6,100]+list(range(3,100,5)) , desc='生成不同用户评分数量的加权组合'):
        filter_full_data = filter_users_by_max_ratings(full_data,max_rating_user)

        kf = KFold(n_splits=5, random_state=42, shuffle=True)

        for train_index, test_index in kf.split(filter_full_data):
            
            train_data = filter_full_data.iloc[train_index]
            test_data = filter_full_data.iloc[test_index]

            film_name = f"user_max_rating_n{max_rating_user}.csv"
            mainp1(train_data, test_data,books,random_state,test_size,film_name)


    for max_rating_book in tqdm([3,4,6,100]+list(range(3,100,5)) , desc='生成不同书籍评分数量的加权组合'):

        filter_full_data = filter_books_by_max_ratings(full_data, max_rating_book)

        train_data, test_data = train_test_split(filter_full_data, test_size=test_size,
                                                 random_state=random_state)

        film_name = f"book_max_rating_n{max_rating_book}.csv"

        mainp1(train_data, test_data, books,random_state, test_size, film_name)

    train_data, test_data = train_test_split(full_data, test_size=test_size,
                                             random_state=random_state)
    mainp1(train_data, test_data, books, random_state, test_size, "normal_rating")

def mainp1(train_data, test_data,books,random_state,test_size,film_name):

    user_item_matrix, user_indices, item_indices = workF1.create_user_item_matrix(train_data)
    similarity_matrix = workF1.calculate_similarity(user_item_matrix)
 
    # Data preprocessing
    books = workF2.data_preprocessing(books)
    # Create TF-IDF matrix
    tfidf_matrix = workF2.get_TF_IDF_matrix(books)
    # Create a cosine similarity matrix
    cosine_sim = workF2.get_cos_simi_matrix(tfidf_matrix)
    # Create book index mapping
    book_indices = workF2.get_book_index_map(books)
    # Split the data into training set and test set
    train_ratings = train_data
    test_ratings = test_data

    data = []

    threshold = 9
    re_threshold = 9
    top_n = 10
    WF1 = 0.7
    WF2 = 0.2

    WF3 = 0.1
    WR = 0.5
    WC = 0.5
    WL = 1

    steps = 10

    # *************************************
    all_books = pd.Series(item_indices).unique()
    test_data = pd.DataFrame(test_data)
    user_index_map = {user_id: index for index, user_id in enumerate(user_indices)}
    valid_user_indices = test_data[test_data['User-ID'].isin(user_indices)]['User-ID'].unique()
    invalid_user_indices = test_data[~test_data['User-ID'].isin(user_indices)]['User-ID'].unique()
    # *************************************
    test_ratings = pd.DataFrame(test_ratings)
    train_ratings = pd.DataFrame(train_ratings)
    filtered_test_ratings = test_ratings[test_ratings['Book-Rating'] >= threshold]
    filtered_train_ratings = train_ratings[train_ratings['Book-Rating'] >= re_threshold]
    grouped_filtered_test_ratings = filtered_test_ratings.groupby('User-ID')['ISBN'].apply(list)
    grouped_filtered_train_ratings = filtered_train_ratings.groupby('User-ID')['ISBN'].apply(list)
    all_isbns_count = len(books['ISBN'])
    # *************************************
    filtered_test_ratings = test_data[test_data['Book-Rating'] >= threshold]
    grouped_filtered_test_ratings = filtered_test_ratings.groupby('User-ID')['ISBN'].apply(list)
    all_isbns_count = len(pd.unique(test_data['ISBN']))
    # *************************************

    # Precompute aggregated data
    aggregates = workF3.precompute_aggregates(train_data)

    precomputed_recommendations = {}
    precomputed_actual_likes = {}
    # Handle valid users
    for user_id in tqdm(valid_user_indices, desc='Calculate performance metrics (effective user ratings)'):
        user_index = user_index_map[user_id]

        actual_likes_old = grouped_filtered_train_ratings.get(user_id, [])

        user_info = {
            'Closest Country': test_data.loc[test_data['User-ID'] == user_id, 'Closest Country'].iloc[0],
            'Closest Common State':
                test_data.loc[test_data['User-ID'] == user_id, 'Closest Common State'].iloc[0],
            'Closest Common City':
                test_data.loc[test_data['User-ID'] == user_id, 'Closest Common City'].iloc[0],
            'Age Group': test_data.loc[test_data['User-ID'] == user_id, 'Age Group'].iloc[0]
        }
        # --------------------------------------------------------------
        recommended_indices_workF1 = workF1.recommend_books4(user_index, user_item_matrix,
                                                             similarity_matrix, item_indices, top_n)
        recommended_indices_workF2 = workF2.recommend_multi2(actual_likes_old, cosine_sim, book_indices,
                                                             train_ratings, user_id,
                                                             num_recommendations=top_n)
        recommended_indices_workF3 = workF3.generate_recommendations_for_user8(train_data, user_info,
                                                                               n_recommendations=top_n,
                                                                               rating_weight=WR,
                                                                               count_weight=WC,
                                                                               layer_weight=WL)
        precomputed_recommendations[user_id] = (
        recommended_indices_workF1, recommended_indices_workF2, recommended_indices_workF3)

    # Handle invalid users
    for user_id in tqdm(invalid_user_indices, desc='Compute performance index (invalid user rating)'):

        user_info = {
            'Closest Country': test_data.loc[test_data['User-ID'] == user_id, 'Closest Country'].iloc[0],
            'Closest Common State':
                test_data.loc[test_data['User-ID'] == user_id, 'Closest Common State'].iloc[0],
            'Closest Common City':
                test_data.loc[test_data['User-ID'] == user_id, 'Closest Common City'].iloc[0],
            'Age Group': test_data.loc[test_data['User-ID'] == user_id, 'Age Group'].iloc[0]
        }

        recommended_indices_workF1 = []
        recommended_indices_workF2 = []
        recommended_indices_workF3 = workF3.generate_recommendations_for_user9(train_data, user_info,
                                                                               n_recommendations=top_n,
                                                                               rating_weight=WR,
                                                                               count_weight=WC,
                                                                               layer_weight=WL)
        precomputed_recommendations[user_id] = (
        recommended_indices_workF1, recommended_indices_workF2, recommended_indices_workF3)

    # Assume valid_user_indices and invalid_user_indices are already defined
    all_user_ids = list(valid_user_indices) + list(invalid_user_indices)
    all_user_ids = list(set(all_user_ids))

    for WF1 in tqdm(np.linspace(0, 1, steps), desc='Find the best combination of weights'):
        for WF2 in np.linspace(0, 1 - WF1, steps):
            WF3 = 1 - WF1 - WF2
            # Perform evaluation logic here
            TP, FP, FN, TN = 0, 0, 0, 0

            for user_id in all_user_ids:
                rec_f1, rec_f2, rec_f3 = precomputed_recommendations[user_id]
                recommended_indices = weighted_log_voting(rec_f1, rec_f2, rec_f3, WF1, WF2, WF3, top_n)

                actual_data = test_data[test_data['User-ID'] == user_id]
                actual_likes = (actual_data['Book-Rating'].values >= threshold)

                recommended_likes = np.isin(actual_data['ISBN'].values, recommended_indices)

                TP += np.sum(actual_likes & recommended_likes)
                FP += np.sum(~actual_likes & recommended_likes)
                FN += np.sum(actual_likes & ~recommended_likes)
                TN += np.sum(~actual_likes & ~recommended_likes)

                # -################################

            precision = TP / (TP + FP) if TP + FP > 0 else 0
            recall = TP / (TP + FN) if TP + FN > 0 else 0
            accuracy = (TP + TN) / (TP + FP + FN + TN) if TP + FP + FN + TN > 0 else 0
            f_score = workF1.f_measure(tp=TP, fp=FP, fn=FN, beta=1.0)
            # ---------------------------------------------------------

            data.append({
                'Random State': random_state,
                'Test Size': test_size,
                'Threshold': threshold,
                'Re-threshold': re_threshold,
                'Top N': top_n,
                'WF1': WF1,
                'WF2': WF2,
                'WF3': WF3,
                'WF3(WR)': WR,
                'WF3(WC)': WC,
                'WF3(WL)': WL,
                'Precision': precision,
                'Recall': recall,
                'Accuracy': accuracy,
                'TP': TP,
                'FP': FP,
                'FN': FN,
                'TN': TN,
                'F-Score': f_score
            })

    results_df = pd.DataFrame(data)

    results_df.to_csv(film_name, index=False)

main()