import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import workF1
import workF2
import workF3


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


def main():
    print("\nStarting...\n")
    books_path = 'BX-NewBooks.csv'
    ratings_path = 'BX-NewBooksRatings.csv'
    users_path = '7p.csv'
    test_size = 0.2
    random_state = 42
    train_data, test_data, books, full_data = workF3.load_and_split_data2(books_path, ratings_path,
                                                                          users_path, test_size=test_size,
                                                                          random_state=random_state)

    # ------------------------------
    user_item_matrix, user_indices, item_indices = workF1.create_user_item_matrix(train_data)
    similarity_matrix = workF1.calculate_similarity(user_item_matrix)
    # ------------------------------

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

    threshold = 7
    re_threshold = 7
    top_n = 10
    WF1 = 0.7
    WF2 = 0.2
    WF3 = 0.1

    steps = 11
    for WF1 in tqdm(np.linspace(0, 1, steps), desc='Find the best combination of weights'):
        for WF2 in np.linspace(0, 1 - WF1, steps):
            WF3 = 1 - WF1 - WF2  # Make sure the sum of the weights is 1

            WF1 = 0
            WF2 = 0
            WF3 = 1

            # Make sure all weights are non-negative
            if WF3 >= 0:
                # Perform evaluation logic
                print(f"WF1: {WF1:.2f}, WF2: {WF2:.2f}, WF3: {WF3:.2f}")

                TP, FP, FN, TN = 0, 0, 0, 0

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

                # Handle valid users
                for user_id in tqdm(valid_user_indices, desc='Calculate performance metrics (effective user ratings)'):
                    user_index = user_index_map[user_id]
                    actual_data = test_data[test_data['User-ID'] == user_id]
                    highly_rated_books = actual_data[actual_data['Book-Rating'] >= threshold]
                    actual_likes = set(highly_rated_books['ISBN'])
                    actual_likes = (actual_data['Book-Rating'].values >= threshold)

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
                                                                                           n_recommendations=top_n)
                    recommended_indices = weighted_linear_combination(recommended_indices_workF1,
                                                                      recommended_indices_workF2,
                                                                      recommended_indices_workF3,
                                                                      WF1, WF2, WF3, top_n)
                    recommended_likes = np.isin(actual_data['ISBN'].values, recommended_indices)

                    TP += np.sum(actual_likes & recommended_likes)
                    FP += np.sum(~actual_likes & recommended_likes)
                    FN += np.sum(actual_likes & ~recommended_likes)
                    TN += np.sum(~actual_likes & ~recommended_likes)

                # Handle invalid users
                for user_id in tqdm(invalid_user_indices, desc='Compute Performance Index (Invalid User Rating)'):
                    # user_index = user_index_map[user_id]
                    actual_data = test_data[test_data['User-ID'] == user_id]
                    highly_rated_books = actual_data[actual_data['Book-Rating'] >= threshold]
                    # actual_likes = set(highly_rated_books['ISBN'])
                    actual_likes = (actual_data['Book-Rating'].values >= threshold)

                    actual_likes_old = grouped_filtered_train_ratings.get(278843, [])

                    user_info = {
                        'Closest Country': test_data.loc[test_data['User-ID'] == user_id, 'Closest Country'].iloc[0],
                        'Closest Common State':
                            test_data.loc[test_data['User-ID'] == user_id, 'Closest Common State'].iloc[0],
                        'Closest Common City':
                            test_data.loc[test_data['User-ID'] == user_id, 'Closest Common City'].iloc[0],
                        'Age Group': test_data.loc[test_data['User-ID'] == user_id, 'Age Group'].iloc[0]
                    }
                    # --------------------------------------------------------------
                    recommended_indices_workF1 = []
                    recommended_indices_workF2 = []
                    recommended_indices_workF3 = workF3.generate_recommendations_for_user8(train_data, user_info,
                                                                                           n_recommendations=top_n)
                    recommended_indices = weighted_linear_combination(recommended_indices_workF1,
                                                                      recommended_indices_workF2,
                                                                      recommended_indices_workF3,
                                                                      WF1, WF2, WF3, top_n)
                    recommended_likes = np.isin(actual_data['ISBN'].values, recommended_indices)
                    TP += np.sum(actual_likes & recommended_likes)
                    FP += np.sum(~actual_likes & recommended_likes)
                    FN += np.sum(actual_likes & ~recommended_likes)
                    TN += np.sum(~actual_likes & ~recommended_likes)

                # -################################

                precision = TP / (TP + FP) if TP + FP > 0 else 0
                recall = TP / (TP + FN) if TP + FN > 0 else 0
                accuracy = (TP + TN) / (TP + FP + FN + TN) if TP + FP + FN + TN > 0 else 0
                # ---------------------------------------------------------

                print(f"weight: WF1: {WF1}, WF2: {WF2}, WF3: {WF3}")
                print(f"Precision: {precision}, Recall: {recall}, Accuracy: {accuracy}")
                print(f"TP: {TP}, FP: {FP}, FN: {FN}, TN: {TN}")
                f_score = workF1.f_measure(tp=TP, fp=FP, fn=FN, beta=1.0)
                print(f"Calculated F-Score: {f_score}")

                data.append({
                    'Random State': random_state,
                    'Test Size': test_size,
                    'Threshold': threshold,
                    'Re-threshold': re_threshold,
                    'Top N': top_n,
                    'WF1': WF1,
                    'WF2': WF2,
                    'WF3': WF3,
                    'Precision': precision,
                    'Recall': recall,
                    'Accuracy': accuracy,
                    'TP': TP,
                    'FP': FP,
                    'FN': FN,
                    'TN': TN,
                    'F-Score': f_score
                })
                input()
    # Create a DataFrame in one go using a list
    results_df = pd.DataFrame(data)

    # Save DataFrame to CSV
    results_df.to_csv('evaluation_results.csv', index=False)


main()

"""

    # 遍历每个用户及其对应的ISBN列表
    for user_id, isbns in tqdm(list(grouped_filtered_test_ratings.items()), desc='计算性能指标'):
        # 用户实际感兴趣的书籍（评分高于阈值）
        actual_likes = set(isbns)
        actual_likes_old = grouped_filtered_train_ratings.get(user_id, [])

        rec_isbns = set(workF2.recommend_multi(actual_likes_old, cosine_sim, book_indices, train_ratings, user_id, books,
                                        num_recommendations=top_n))  # 假设我们要10个推荐

        TP += len(rec_isbns & actual_likes)  # 推荐并且喜欢
        FP += len(rec_isbns - actual_likes)  # 推荐但不喜欢
        FN += len(actual_likes - rec_isbns)  # 未推荐但喜欢
        TN = all_isbns_count - len(rec_isbns | actual_likes)

    # -################################


    # 遍历测试数据集中的每个用户
    for user_id, actual_likes in tqdm(list(grouped_filtered_test_ratings.items()), desc='Calculating metrics'):
        user_info = {
            'Closest Country': test_data.loc[test_data['User-ID'] == user_id, 'Closest Country'].iloc[0],
            'Closest Common State': test_data.loc[test_data['User-ID'] == user_id, 'Closest Common State'].iloc[0],
            'Closest Common City': test_data.loc[test_data['User-ID'] == user_id, 'Closest Common City'].iloc[0],
            'Age Group': test_data.loc[test_data['User-ID'] == user_id, 'Age Group'].iloc[0]
        }
        recommended_isbns = workF3.generate_recommendations_for_user(train_data, user_info, n_recommendations=top_n)
        recommended_isbns_set = set(recommended_isbns)  # 此处已是列表，直接转换为set
        # print(generate_recommendations_for_user8(train_data, user_info, n_recommendations=top_n))

        actual_likes_set = set(actual_likes)
        TP += len(recommended_isbns_set & actual_likes_set)  # 推荐并且喜欢
        FP += len(recommended_isbns_set - actual_likes_set)  # 推荐但不喜欢
        FN += len(actual_likes_set - recommended_isbns_set)  # 未推荐但喜欢
        TN = all_isbns_count - len(recommended_isbns_set | actual_likes_set)  # 既未推荐也不喜欢

"""