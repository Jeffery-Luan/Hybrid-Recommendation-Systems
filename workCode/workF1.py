import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from joblib import Parallel, delayed


def load_data(file_path):
    try:
        return pd.read_csv(file_path)
    except Exception as e:
        print(f"Error loading data: {e}")
        return pd.DataFrame()

def create_user_item_matrix(data):
    try:
        pivot_data = data.pivot(index='User-ID', columns='ISBN', values='Book-Rating').fillna(0)
   
        return csr_matrix(pivot_data), pivot_data.index, pivot_data.columns
    except Exception as e:
        print(f"Error creating user-item matrix: {e}")
        return csr_matrix([]), [], []

def calculate_similarity(user_item_matrix):
    # Use dense output only when necessary
    return cosine_similarity(user_item_matrix, dense_output=False)


def recommend_books(user_index, user_item_matrix, similarity_matrix, top_n=10):
    try:
        # Access user ratings and user similarities directly in sparse format
        user_ratings = user_item_matrix.getrow(user_index)
        user_similarities = similarity_matrix.getrow(user_index)

        # Calculate the weighted sum using sparse matrix multiplication
        weighted_sum = user_similarities.dot(user_item_matrix).toarray().flatten()

        # Amplify the effect by a factor of 10 (if needed)
        #weighted_sum *= 1000

        # Filter out items the user has already rated
        user_mask = user_ratings.toarray().flatten() != 0
        weighted_sum[user_mask] = -np.inf
        #print(weighted_sum)
        #input()

        # Identify the indices of the top-n items with the highest scores
        top_indices = np.argpartition(weighted_sum, -top_n)[-top_n:]
        recommended_indices = top_indices[np.argsort(weighted_sum[top_indices])[::-1]]

        return recommended_indices
    except Exception as e:
        print(f"Error in recommendation: {e}")
        return []


def recommend_books2(user_index, user_item_matrix, similarity_matrix, top_n=10):
    try:
        user_ratings = user_item_matrix.getrow(user_index)
        user_similarities = similarity_matrix.getrow(user_index)

        # Calculate the weighted sum using sparse matrix multiplication
        weighted_sum = user_similarities.dot(user_item_matrix).toarray().flatten()

        # Filter out items the user has already rated
        user_mask = user_ratings.toarray().flatten() != 0
        weighted_sum[user_mask] = -np.inf

        # Identify the indices of the top-n items with the highest scores
        top_indices = np.argpartition(weighted_sum, -top_n)[-top_n:]
        sorted_top_indices = top_indices[np.argsort(weighted_sum[top_indices])[::-1]]

        # Combine the indices with their scores into a list of tuples
        recommended_books_and_scores = [(index, weighted_sum[index]) for index in sorted_top_indices]

        return recommended_books_and_scores
    except Exception as e:
        print(f"Error in recommendation: {e}")
        return []

def recommend_books3(user_index, user_item_matrix, similarity_matrix, top_n=10):
    try:
        user_ratings = user_item_matrix.getrow(user_index)
        user_similarities = similarity_matrix.getrow(user_index)

        # Calculate the weighted sum using sparse matrix multiplication
        weighted_sum = user_similarities.dot(user_item_matrix).toarray().flatten()

        # Find original max and min scores for normalization
        original_max = weighted_sum.max()
        original_min = weighted_sum.min()

        # Filter out items the user has already rated
        user_mask = user_ratings.toarray().flatten() != 0
        weighted_sum[user_mask] = -np.inf

        # Normalize the scores
        if original_max > original_min:
            normalized_scores = (weighted_sum - original_min) / (original_max - original_min)
        else:
            normalized_scores = np.full_like(weighted_sum, 0.5)  # Use a default score if all scores are the same

        # Identify the indices of the top-n items with the highest normalized scores
        top_indices = np.argpartition(normalized_scores, -top_n)[-top_n:]
        sorted_top_indices = top_indices[np.argsort(normalized_scores[top_indices])[::-1]]

        # Combine the indices with their normalized scores into a list of tuples
        recommended_books_and_scores = [(index, normalized_scores[index]) for index in sorted_top_indices]

        return recommended_books_and_scores
    except Exception as e:
        print(f"Error in recommendation: {e}")
        return []
def recommend_books4(user_index, user_item_matrix, similarity_matrix, item_indices, top_n=10):
    try:
        user_ratings = user_item_matrix.getrow(user_index)
        user_similarities = similarity_matrix.getrow(user_index)

        # Calculate the weighted sum using sparse matrix multiplication
        weighted_sum = user_similarities.dot(user_item_matrix).toarray().flatten()

        # Find original max and min scores for normalization
        original_max = weighted_sum.max()
        original_min = weighted_sum.min()

        # Filter out items the user has already rated
        user_mask = user_ratings.toarray().flatten() != 0
        weighted_sum[user_mask] = -np.inf

        # Normalize the scores
        if original_max > original_min:
            normalized_scores = (weighted_sum - original_min) / (original_max - original_min)
        else:
            normalized_scores = np.full_like(weighted_sum, 0.5)  # Use a default score if all scores are the same

        # Identify the indices of the top-n items with the highest normalized scores
        top_indices = np.argpartition(normalized_scores, -top_n)[-top_n:]
        sorted_top_indices = top_indices[np.argsort(normalized_scores[top_indices])[::-1]]

        # Combine the ISBNs with their normalized scores into a list of tuples
        recommended_books_and_scores = [(item_indices[index], normalized_scores[index]) for index in sorted_top_indices]

        return recommended_books_and_scores
    except Exception as e:
        print(f"Error in recommendation: {e}")
        return []

import numpy as np

def recommend_books5(user_index, user_item_matrix, similarity_matrix, item_indices, top_n=10):
    try:
        user_ratings = user_item_matrix.getrow(user_index)
        user_similarities = similarity_matrix.getrow(user_index)

        # Calculate the weighted sum using sparse matrix multiplication
        weighted_sum = user_similarities.dot(user_item_matrix).toarray().flatten()

        # Find mean and standard deviation for Z-score normalization
        mean_score = np.mean(weighted_sum[np.isfinite(weighted_sum)])
        std_score = np.std(weighted_sum[np.isfinite(weighted_sum)])

        # Filter out items the user has already rated
        user_mask = user_ratings.toarray().flatten() != 0
        weighted_sum[user_mask] = -np.inf

        # Apply Z-score normalization
        if std_score > 0:
            normalized_scores = (weighted_sum - mean_score) / std_score
        else:
            normalized_scores = np.full_like(weighted_sum, 0)  # Use a default score if all scores have zero variance

        # Identify the indices of the top-n items with the highest normalized scores
        top_indices = np.argpartition(normalized_scores, -top_n)[-top_n:]
        sorted_top_indices = top_indices[np.argsort(normalized_scores[top_indices])[::-1]]

        # Combine the ISBNs with their normalized scores into a list of tuples
        recommended_books_and_scores = [(item_indices[index], normalized_scores[index]) for index in sorted_top_indices]

        return recommended_books_and_scores
    except Exception as e:
        print(f"Error in recommendation: {e}")
        return []


def calculate_metrics(test_data, user_item_matrix, user_indices, item_indices, similarity_matrix, threshold=4):
    TP, FP, FN, TN = 0, 0, 0, 0

    # Make sure to only operate on user indexes that exist in user_item_matrix
    valid_user_indices = [idx for idx in user_indices if idx < user_item_matrix.shape[0]]
    for user_id in tqdm(valid_user_indices, desc='计算性能指标'):

        actual_likes = (user_item_matrix[user_id].toarray().flatten() >= threshold)
        recommended_indices = recommend_books(user_id, user_item_matrix, similarity_matrix, 3)
        recommended_likes = np.zeros_like(actual_likes)
        recommended_likes[recommended_indices] = 1

        TP += np.sum(actual_likes & recommended_likes)
        FP += np.sum(~actual_likes & recommended_likes)
        FN += np.sum(actual_likes & ~recommended_likes)
        TN += np.sum(~actual_likes & ~recommended_likes)


    precision = TP / (TP + FP) if TP + FP > 0 else 0
    recall = TP / (TP + FN) if TP + FN > 0 else 0
    accuracy = (TP + TN) / (TP + FP + FN + TN) if TP + FP + FN + TN > 0 else 0
    return precision, recall, accuracy, TP, FP, FN, TN



def calculate_metrics2(test_data, user_item_matrix, user_indices, item_indices, similarity_matrix, threshold=4,
                       top_n=5):
    TP, FP, FN, TN = 0, 0, 0, 0

    all_books = pd.Series(item_indices).unique()
    test_data = pd.DataFrame(test_data)

    unique_user_ids = test_data['User-ID'].nunique()

    # Mapping user IDs to user indices
    user_index_map = {user_id: index for index, user_id in enumerate(user_indices)}

    valid_user_indices = test_data[test_data['User-ID'].isin(user_indices)]['User-ID'].unique()
    invalid_user_indices = test_data[~test_data['User-ID'].isin(user_indices)]['User-ID'].unique()

    # Handle valid users
    for user_id in tqdm(valid_user_indices, desc='Calculate performance matrix'):
        try:
            # Efficient lookup for user index
            user_index = user_index_map[user_id]
            actual_data = test_data[test_data['User-ID'] == user_id]
            actual_likes = (actual_data['Book-Rating'].values >= threshold)
            recommended_indices = recommend_books(user_index, user_item_matrix, similarity_matrix, top_n)

            recommended_books = item_indices[recommended_indices]
            recommended_likes = np.isin(actual_data['ISBN'].values, recommended_books)


            print(user_index)
            print(recommended_indices[:5])
            print(recommend_books(user_index, user_item_matrix, similarity_matrix, top_n)[:5])
            print(recommended_books[:5])
            print(recommended_likes[:5])
            print(recommend_books4(user_index, user_item_matrix, similarity_matrix, item_indices,top_n)[:5])
            print(actual_data[actual_likes]["ISBN"].tolist())


            TP += np.sum(actual_likes & recommended_likes)
            FP += np.sum(~actual_likes & recommended_likes)
            FN += np.sum(actual_likes & ~recommended_likes)
            TN += np.sum(~actual_likes & ~recommended_likes)

            print(TP,FP,FN,TN)
            
        except IndexError as e:
            print(f"IndexError for user_id {user_id}: {str(e)}")

    # Handle invalid users
    for user_id in tqdm(invalid_user_indices, desc='Random recommendation rating'):
        if len(all_books) > top_n:
            recommended_books = np.random.choice(all_books, top_n, replace=False)
        else:
            recommended_books = all_books

        actual_data = test_data[test_data['User-ID'] == user_id]
        actual_likes = (actual_data['Book-Rating'].values >= threshold)
        recommended_likes = np.isin(actual_data['ISBN'].values, recommended_books)

        TP += np.sum(actual_likes & recommended_likes)
        FP += np.sum(~actual_likes & recommended_likes)
        FN += np.sum(actual_likes & ~recommended_likes)
        TN += np.sum(~actual_likes & ~recommended_likes)

    precision = TP / (TP + FP) if TP + FP > 0 else 0
    recall = TP / (TP + FN) if TP + FN > 0 else 0
    accuracy = (TP + TN) / (TP + FP + FN + TN) if TP + FP + FN + TN > 0 else 0
    return precision, recall, accuracy, TP, FP, FN, TN

def calculate_metrics3(test_data, user_item_matrix, user_indices, item_indices, similarity_matrix, threshold=4,
                       top_n=5):
    TP, FP, FN, TN = 0, 0, 0, 0

    all_books = pd.Series(item_indices).unique()
    test_data = pd.DataFrame(test_data)

    unique_user_ids = test_data['User-ID'].nunique()

    # Mapping user IDs to user indices
    user_index_map = {user_id: index for index, user_id in enumerate(user_indices)}

    valid_user_indices = test_data[test_data['User-ID'].isin(user_indices)]['User-ID'].unique()
    invalid_user_indices = test_data[~test_data['User-ID'].isin(user_indices)]['User-ID'].unique()

    # Handle valid users
    for user_id in tqdm(valid_user_indices, desc='计算性能指标'):
        try:
            # Efficient lookup for user index
            user_index = user_index_map[user_id]
            actual_data = test_data[test_data['User-ID'] == user_id]
            actual_likes = (actual_data['Book-Rating'].values >= threshold)
            recommended_indices = recommend_books(user_index, user_item_matrix, similarity_matrix, top_n)

            recommended_books = item_indices[recommended_indices]
            recommended_likes = np.isin(actual_data['ISBN'].values, recommended_books)
            """
            print(user_index)
            print(recommended_indices[:5])
            print(recommend_books(user_index, user_item_matrix, similarity_matrix, top_n)[:5])
            print(recommended_books[:5])
            print(recommended_likes[:5])
            print(recommend_books4(user_index, user_item_matrix, similarity_matrix, item_indices,top_n)[:5])
            input()
            """

            TP += np.sum(actual_likes & recommended_likes)
            FP += np.sum(~actual_likes & recommended_likes)
            FN += np.sum(actual_likes & ~recommended_likes)
            TN += np.sum(~actual_likes & ~recommended_likes)
        except IndexError as e:
            print(f"IndexError for user_id {user_id}: {str(e)}")

    # Handle invalid users
    for user_id in tqdm(invalid_user_indices, desc='随机推荐评分'):
        if len(all_books) > top_n:
            recommended_books = []
        else:
            recommended_books = []

        actual_data = test_data[test_data['User-ID'] == user_id]
        actual_likes = (actual_data['Book-Rating'].values >= threshold)
        recommended_likes = np.isin(actual_data['ISBN'].values, recommended_books)

        TP += np.sum(actual_likes & recommended_likes)
        FP += np.sum(~actual_likes & recommended_likes)
        FN += np.sum(actual_likes & ~recommended_likes)
        TN += np.sum(~actual_likes & ~recommended_likes)

    precision = TP / (TP + FP) if TP + FP > 0 else 0
    recall = TP / (TP + FN) if TP + FN > 0 else 0
    accuracy = (TP + TN) / (TP + FP + FN + TN) if TP + FP + FN + TN > 0 else 0
    return precision, recall, accuracy, TP, FP, FN, TN


def filter_active_users(data, min_ratings=10):
    """
    Filter out data for users who have rated at least min_ratings times.

     parameter:
     - data: pandas DataFrame, containing rating data including at least 'User-ID' and 'Book-Rating'.
     - min_ratings: int, minimum number of ratings used to determine active users.

     return:
     - filtered_data: pandas DataFrame, only contains rating data of active users.
    """
    # Count the number of ratings for each user
    user_rating_counts = data['User-ID'].value_counts()

    # Filter out users whose ratings are greater than or equal to min_ratings
    active_users = user_rating_counts[user_rating_counts >= min_ratings].index

    # Filter out data for these active users
    filtered_data = data[data['User-ID'].isin(active_users)]

    return filtered_data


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

def main():
    data = load_data('8.csv')
    #data = filter_active_users(data, min_ratings=6)
    np.random.seed(42)
    #data = data.sample(1000)
    if not data.empty:
        train_data, test_data = train_test_split(data, test_size=0.2, random_state=42)
        user_item_matrix, user_indices, item_indices = create_user_item_matrix(train_data)
        #print(user_item_matrix)
        if user_item_matrix.size:
            similarity_matrix = calculate_similarity(user_item_matrix)
            precision, recall, accuracy, TP, FP, FN, TN = calculate_metrics2(test_data, user_item_matrix, user_indices, item_indices, similarity_matrix, 7,10)
            print(f"Precision: {precision}, Recall: {recall}, Accuracy: {accuracy}")
            print(f"TP: {TP}, FP: {FP}, FN: {FN}, TN: {TN}")

            f_score = f_measure(tp=TP, fp=FP, fn=FN, beta=1.0)
            print(f"Calculated F-Score: {f_score}")
        else:
            print("No data available for processing.")
    else:
        print("No data loaded.")

#main()