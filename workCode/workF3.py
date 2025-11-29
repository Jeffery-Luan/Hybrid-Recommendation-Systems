from sklearn.model_selection import train_test_split
from tqdm import tqdm


def load_and_split_data(books_path, ratings_path, users_path, test_size=0.2, random_state=42):
    """加载数据并拆分为训练集和测试集"""
    books = pd.read_csv(books_path, encoding='latin-1', sep=',',
                        usecols=['ISBN', 'Book-Title', 'Book-Author',
                                 'Year-Of-Publication', 'Book-Publisher'])
    ratings = pd.read_csv(ratings_path, encoding='latin-1', sep=',',
                          usecols=['User-ID', 'ISBN', 'Book-Rating'])
    users = pd.read_csv(users_path, encoding='latin-1',
                        usecols=['User-ID', 'Closest Common City',
                                 'Closest Common State', 'Closest Country',
                                 'User-Age'])

    # Create an age grouping column
    users['Age Group'] = users['User-Age'].apply(age_to_group)

    # Merge data
    books_ratings = pd.merge(ratings, books, on='ISBN')
    full_data = pd.merge(books_ratings, users, on='User-ID')

    # Split the dataset
    train_data, test_data = train_test_split(full_data, test_size=test_size,
                                             random_state=random_state)
    return train_data, test_data, books

def load_and_split_data2(books_path, ratings_path, users_path, test_size=0.2, random_state=42):
    """Load data and split into training and test sets"""
    books = pd.read_csv(books_path)
    ratings = pd.read_csv(ratings_path)
    users = pd.read_csv(users_path)

    # Create an age grouping column
    users['Age Group'] = users['User-Age'].apply(age_to_group2)

    # Merge data
    books_ratings = pd.merge(ratings, books, on='ISBN', how='left')
    books_ratings.to_csv("FV1.csv",index=False)
    full_data = pd.merge(books_ratings, users, on='User-ID', how='left')
    full_data.to_csv("FV2.csv",index=False)

    # Split the dataset
    train_data, test_data = train_test_split(full_data, test_size=test_size,
                                             random_state=random_state)
    return train_data, test_data, books, full_data

def age_to_group(age):
    """Convert age to age group"""
    if pd.isna(age):
        return "Privacy"
    elif 13 <= age <= 19:
        return "Adolescents"
    elif 20 <= age <= 35:
        return "Young adults"
    elif 36 <= age <= 55:
        return "Middle-aged"
    elif 56 <= age <= 75:
        return "Elderly"
    else:
        return "Other Age"


def age_to_group2(age):
    """Convert age to age group"""
    if pd.isna(age):
        return "Privacy"
    elif 7 <= age <= 18:
        return "Gen Z teenager"
    elif 19 <= age <= 27:
        return "Gen Z adult"
    elif 28 <= age <= 43:
        return "Millennials"
    elif 44 <= age <= 59:
        return "Gen X"
    elif 60 <= age <= 69:
        return "Boomers II"
    elif 70 <= age <= 79:
        return "Boomers I*"
    elif 79 <= age <= 97:
        return "Post War"
    else:
        return "Other Age"


def generate_layered_recommendations(train_data, test_data, user_id, min_rating_threshold, n_recommendations=10):
    """
    Generate a hierarchical list of recommended books for a specified user.

     parameter:
     - train_data (DataFrame): used to generate recommended training sets.
     - test_data (DataFrame): Test set used to provide user information.
     - user_id (int): User ID to be recommended.
     - min_rating_threshold (float): Exclude books with a rating below this.
     - n_recommendations (int): The total length of the recommendation list.

     return:
     - DataFrame: DataFrame containing recommended book ISBNs and their ratings.
    """
    # Extract the information of the specified user from the test set
    user_info = test_data[test_data['User-ID'] == user_id].iloc[0]
    layers = [
        ['Closest Country', 'Closest Common State', 'Closest Common City', 'Age Group'],
        ['Closest Country', 'Closest Common State', 'Age Group'],
        ['Closest Country', 'Age Group'],
        ['Age Group']
    ]

    recommendations = pd.DataFrame()
    used_isbns = set()

    for layer in layers:
        if len(recommendations) >= n_recommendations:
            break

        layer_data = train_data.copy()
        for key in layer:
            if key in user_info and pd.notna(user_info[key]):
                layer_data = layer_data[layer_data[key] == user_info[key]]

        # Only include books rated above the minimum rating threshold
        layer_data = layer_data[layer_data['Book-Rating'] >= min_rating_threshold]

        layer_recommendations = layer_data.groupby('ISBN')['Book-Rating'].mean().reset_index()
        layer_recommendations = layer_recommendations[~layer_recommendations['ISBN'].isin(used_isbns)]
        layer_recommendations = layer_recommendations.sort_values('Book-Rating', ascending=False)

        # Add books to recommended list
        recommendations = pd.concat([recommendations, layer_recommendations.head(n_recommendations - len(recommendations))])
        used_isbns.update(layer_recommendations['ISBN'].tolist())

        if len(recommendations) >= n_recommendations:
            break

    return recommendations


import pandas as pd


def generate_recommendations_for_user4(train_data, user_info,
                                      n_recommendations=10, rating_weight=0.5,
                                      count_weight=0.5, layer_weight=1.0):
    """
    Efficiently generate a list of book recommendations for a given user, 
    based on a weighted score of average rating, number of ratings, and tier differences.

     parameter:
     - train_data (DataFrame): training set containing book, rating and user data.
     - user_info (dict): Dictionary containing user information such as country, state, city, age group.
     - n_recommendations (int): The total length of the recommendation list.
     - rating_weight (float): The weight of the average rating.
     - count_weight (float): The weight of the number of ratings.
     - layer_weight (float): The weight of the layer difference.

     return:
     - list: A list containing (recommended books ISBN, recommendation index), 
     sorted by recommendation index in descending order.
    """
    recommendations = []

    # Define filtering conditions for different layers. Here we take the specific definition of layers as an example.
    layers = [
        {'Closest Country': user_info.get('Closest Country'),
         'Closest Common State': user_info.get('Closest Common State'),
         'Closest Common City': user_info.get('Closest Common City')},
        {'Closest Country': user_info.get('Closest Country'),
         'Closest Common State': user_info.get('Closest Common State')},
        {'Closest Country': user_info.get('Closest Country')}
    ]

    # Processing layer by layer
    for index, layer_conditions in enumerate(layers):
        query_parts = [f"`{key}` == '{value}'" for key, value in
                       layer_conditions.items() if pd.notna(value)]
        query_string = " & ".join(query_parts)
        if query_string:
            filtered_data = train_data.query(query_string)
        else:
            continue

        if not filtered_data.empty:
            # Group by ISBN and calculate the average rating and number of ratings for each book
            grouped = filtered_data.groupby('ISBN')['Book-Rating'].agg(
                ['mean', 'count'])
            # Calculate weighted score
            grouped['weighted_score'] = grouped['mean'] * rating_weight + \
                                        grouped['count'] * count_weight
            # Calculate the recommendation index, taking into account the weight adjustment of the layer
            grouped['recommendation_index'] = grouped['weighted_score'] * (
                        layer_weight ** index)

            # Add results to recommendation list
            recommendations.extend(grouped.reset_index()[['ISBN',
                                                          'recommendation_index']].values.tolist())

    # Sort by recommendation index in descending order and return the top n_recommendations results
    recommendations = sorted(recommendations, key=lambda x: x[1],
                             reverse=True)[:n_recommendations]
    return recommendations


import pandas as pd
import numpy as np


def generate_recommendations_for_user5(train_data, user_info,
                                      n_recommendations=10, rating_weight=0.5,
                                      count_weight=0.5, layer_weight=1.0):
    # Define hierarchy and weights
    layer_definitions = [
        {'keys': ['Closest Country', 'Closest Common State',
                  'Closest Common City'], 'weight': layer_weight ** 0},
        {'keys': ['Closest Country', 'Closest Common State'],
         'weight': layer_weight ** 1},
        {'keys': ['Closest Country'], 'weight': layer_weight ** 2}
    ]

    recommendations = []

    # Pre-screen data to reduce repeated filtering
    prefiltered_data = train_data.copy()
    for key in ['Closest Country', 'Closest Common State',
                'Closest Common City']:
        if key in user_info and pd.notna(user_info[key]):
            prefiltered_data = prefiltered_data[
                prefiltered_data[key] == user_info[key]]

    for layer in layer_definitions:
        # Use pre-filtered data to further filter
        layer_data = prefiltered_data.copy()
        for key in layer['keys']:
            if key not in user_info or pd.isna(user_info[key]):
                layer_data = pd.DataFrame()  # If critical information is missing, skip the layer
                break

        if not layer_data.empty:
            # Calculate weighted score
            grouped = layer_data.groupby('ISBN')['Book-Rating'].agg(
                ['mean', 'count'])
            grouped['weighted_score'] = grouped['mean'] * rating_weight + \
                                        grouped['count'] * count_weight
            grouped['recommendation_index'] = grouped['weighted_score'] * \
                                              layer['weight']

            # Collect recommendations for this layer
            recommendations.extend(grouped.reset_index()[['ISBN',
                                                          'recommendation_index']].values.tolist())

    # Global sorting and interception of final recommendation results
    recommendations = sorted(recommendations, key=lambda x: x[1],
                             reverse=True)[:n_recommendations]
    return recommendations


import pandas as pd
import numpy as np


def generate_recommendations_for_user6(train_data, user_info,
                                      n_recommendations=10, rating_weight=0.5,
                                      count_weight=0.5, layer_weight=1.0):
    # Initialize recommendation list
    recommendations = []

    # Dynamically build query strings and apply all layers of filtering at once
    query_parts = []
    for key in ['Closest Country', 'Closest Common State',
                'Closest Common City']:
        if key in user_info and pd.notna(user_info[key]):
            query_parts.append(f"`{key}` == '{user_info[key]}'")
        else:
            break  # If high-priority information is missing, subsequent layers no longer need to process it

    if query_parts:
        query_string = " & ".join(query_parts)
        filtered_data = train_data.query(query_string)

        # Group by ISBN, calculate average rating and number of ratings
        grouped = filtered_data.groupby('ISBN')['Book-Rating'].agg(
            ['mean', 'count'])
        grouped['weighted_score'] = grouped['mean'] * rating_weight + grouped[
            'count'] * count_weight

        # Apply weighting factors for different layers
        for index, key in enumerate(query_parts):
            layer_factor = layer_weight ** index
            grouped[f'recommendation_index_{index}'] = grouped[
                                                           'weighted_score'] * layer_factor
            recommendations.extend(grouped.reset_index()[['ISBN',
                                                          f'recommendation_index_{index}']].values.tolist())

        # Reorganize the recommendation list and sort by recommendation index in descending order
        recommendations = sorted(recommendations, key=lambda x: x[1],
                                 reverse=True)[:n_recommendations]

    return recommendations


import pandas as pd


def generate_recommendations_for_user7(train_data, user_info,
                                      n_recommendations=10, rating_weight=0.5,
                                      count_weight=0.5, layer_weight=1.0):
    # Initialize recommendation list
    recommendations = []

    # Dynamically build query strings and apply all layers of filtering at once
    query_parts = []
    for key in ['Closest Country', 'Closest Common State',
                'Closest Common City']:
        if key in user_info and pd.notna(user_info[key]):
            query_parts.append(f"`{key}` == '{user_info[key]}'")
        else:
            break  # If high-priority information is missing, subsequent layers no longer need to process it

    if query_parts:
        query_string = " & ".join(query_parts)
        filtered_data = train_data.query(query_string)

        # Group by ISBN, calculate average rating and number of ratings
        grouped = filtered_data.groupby('ISBN')['Book-Rating'].agg(
            ['mean', 'count'])
        grouped['weighted_score'] = grouped['mean'] * rating_weight + grouped[
            'count'] * count_weight

        # Apply weighting factors for different layers and calculate recommendation index
        max_index = min(len(query_parts) - 1, 2)  # Make sure to only process a maximum of three layers
        for index in range(max_index + 1):
            layer_factor = layer_weight ** index
            grouped[f'recommendation_index_{index}'] = grouped[
                                                           'weighted_score'] * layer_factor
            recommendations.extend(grouped.reset_index()[['ISBN',
                                                          f'recommendation_index_{index}']].values.tolist())

        # Min-Max standardization
        if recommendations:
            df = pd.DataFrame(recommendations,
                              columns=['ISBN', 'recommendation_index'])
            min_score = df['recommendation_index'].min()
            max_score = df['recommendation_index'].max()
            df['recommendation_index'] = (df[
                                              'recommendation_index'] - min_score) / (
                                                     max_score - min_score)
            # Sort by standardized recommendation index in descending order
            recommendations = df.sort_values(by='recommendation_index',
                                             ascending=False).head(
                n_recommendations)
            recommendations = list(zip(recommendations['ISBN'],
                                       recommendations[
                                           'recommendation_index']))

    return recommendations


def generate_recommendations_for_user8(train_data, user_info,
                                      n_recommendations=10, rating_weight=0.5,
                                      count_weight=0.5, layer_weight=1.0):
    # Initialize recommendation list
    recommendations = []

    # Dynamically build query strings and apply all layers of filtering at once
    query_parts = []
    for key in ['Closest Country', 'Closest Common State',
                'Closest Common City']:
        if key in user_info and pd.notna(user_info[key]):
            query_parts.append(
                f"`{key}` == '{user_info[key]}'")  # Use backticks to surround column names with spaces

    if query_parts:
        query_string = " & ".join(query_parts)
        filtered_data = train_data.query(query_string)

        # If there is no data, an empty list is returned directly.
        if filtered_data.empty:
            return []

        # Group by ISBN, calculate average rating and number of ratings
        grouped = filtered_data.groupby('ISBN')['Book-Rating'].agg(
            ['mean', 'count'])
        grouped['weighted_score'] = grouped['mean'] * rating_weight + grouped[
            'count'] * count_weight
        max_layer_index = len(query_parts) - 1
        grouped['recommendation_index'] = grouped['weighted_score'] * (
                    layer_weight ** max_layer_index)

        # Standardization
        min_score = grouped['recommendation_index'].min()
        max_score = grouped['recommendation_index'].max()
        grouped['normalized_index'] = (grouped[
                                           'recommendation_index'] - min_score) / (
                                                  max_score - min_score) if max_score > min_score else 1

        # Get the highest rated recommendations
        top_recommendations = grouped.nlargest(n_recommendations,
                                               'normalized_index')
        result = list(zip(top_recommendations.index,
                          top_recommendations['normalized_index']))

        return result

    return []  # If there are no valid query conditions, an empty list is returned.


import pandas as pd
import numpy as np

def generate_recommendations_for_user9(train_data, user_info,
                                      n_recommendations=10, rating_weight=0.5,
                                      count_weight=0.5, layer_weight=1.0):
    # Initialize recommendation list
    recommendations = []

    # Dynamically build query strings and apply all layers of filtering at once
    query_parts = []
    for key in ['Closest Country', 'Closest Common State',
                'Closest Common City']:
        if key in user_info and pd.notna(user_info[key]):
            # Use backticks to surround column names with spaces
            query_parts.append(f"`{key}` == '{user_info[key]}'")

    if query_parts:
        query_string = " & ".join(query_parts)
        filtered_data = train_data.query(query_string)

        # If there is no data, an empty list is returned directly.
        if filtered_data.empty:
            return []

        # Group by ISBN, calculate average rating and number of ratings
        grouped = filtered_data.groupby('ISBN')['Book-Rating'].agg(['mean', 'count'])
        grouped['weighted_score'] = grouped['mean'] * rating_weight + grouped['count'] * count_weight
        max_layer_index = len(query_parts) - 1
        grouped['recommendation_index'] = grouped['weighted_score'] * (layer_weight ** max_layer_index)

        # Apply Z-score normalization
        mean_score = grouped['recommendation_index'].mean()
        std_score = grouped['recommendation_index'].std()
        if std_score > 0:
            grouped['normalized_index'] = (grouped['recommendation_index'] - mean_score) / std_score
        else:
            grouped['normalized_index'] = 0  # If all scores are the same, the standardized score is set to 0

        # Get the highest rated recommendations
        top_recommendations = grouped.nlargest(n_recommendations, 'normalized_index')
        result = list(zip(top_recommendations.index, top_recommendations['normalized_index']))

        return result

    return []  # If there are no valid query conditions, an empty list is returned.



def precompute_aggregates(train_data):
    return train_data.groupby('ISBN')['Book-Rating'].agg(['mean', 'count'])

def generate_recommendations_for_user8_2(train_data, user_info, aggregates,
                                       n_recommendations=10, rating_weight=0.5,
                                       count_weight=0.5, layer_weight=1.0):
    recommendations = []

    query_parts = []
    for key in ['Closest Country', 'Closest Common State', 'Closest Common City']:
        if key in user_info and pd.notna(user_info[key]):
            query_parts.append(f"`{key}` == '{user_info[key]}'")

    if query_parts:
        query_string = " & ".join(query_parts)
        filtered_data = train_data.query(query_string)

        if filtered_data.empty:
            return []

        filtered_isbns = filtered_data['ISBN'].unique()
        grouped = aggregates.loc[filtered_isbns].copy()  # Add copy to prevent warnings
        grouped['weighted_score'] = grouped['mean'] * rating_weight + grouped['count'] * count_weight
        max_layer_index = len(query_parts) - 1
        grouped['recommendation_index'] = grouped['weighted_score'] * (layer_weight ** max_layer_index)

        min_score = grouped['recommendation_index'].min()
        max_score = grouped['recommendation_index'].max()
        grouped['normalized_index'] = (grouped['recommendation_index'] - min_score) / (max_score - min_score) if max_score > min_score else 1

        # Make sure the DataFrame is not empty
        if grouped.empty:
            return []

        top_recommendations = grouped.nlargest(n_recommendations, 'normalized_index')
        result = list(zip(top_recommendations.index, top_recommendations['normalized_index']))

        return result

    return []


def generate_recommendations_for_user(train_data, user_info,
                                      n_recommendations=10, rating_weight=0.5,
                                      count_weight=0.5, layer_weight=1.0):
    """
    Efficiently generate a list of book recommendations for a given user, based on a weighted score of average rating, 
    number of ratings, and tier differences.

     parameter:
     - train_data (DataFrame): training set containing book, rating and user data.
     - user_info (dict): Dictionary containing user information such as country, state, city, age group.
     - n_recommendations (int): The total length of the recommendation list.
     - rating_weight (float): The weight of the average rating.
     - count_weight (float): The weight of the number of ratings.
     - layer_weight (float): The weight of the layer difference.

     return:
     - list: A list containing (recommended books ISBN, recommendation index), sorted by recommendation index in descending order.
    """
    recommendations = []

    # Define filtering conditions for different layers. Here we take the specific definition of layers as an example.
    layers = [
        {'Closest Country': user_info.get('Closest Country'),
         'Closest Common State': user_info.get('Closest Common State'),
         'Closest Common City': user_info.get('Closest Common City')},
        {'Closest Country': user_info.get('Closest Country'),
         'Closest Common State': user_info.get('Closest Common State')},
        {'Closest Country': user_info.get('Closest Country')}
    ]

    # Processing layer by layer
    for index, layer_conditions in enumerate(layers):
        query_parts = [f"`{key}` == '{value}'" for key, value in
                       layer_conditions.items() if pd.notna(value)]
        query_string = " & ".join(query_parts)
        if query_string:
            filtered_data = train_data.query(query_string)
        else:
            continue

        if not filtered_data.empty:
            # Group by ISBN and calculate the average rating and number of ratings for each book
            grouped = filtered_data.groupby('ISBN')['Book-Rating'].agg(
                ['mean', 'count'])
            # Calculate weighted score
            grouped['weighted_score'] = grouped['mean'] * rating_weight + \
                                        grouped['count'] * count_weight
            # Calculate the recommendation index, taking into account the weight adjustment of the layer
            grouped['recommendation_index'] = grouped['weighted_score'] * (
                        layer_weight ** index)

            # Add results to recommendation list
            recommendations.extend(grouped.reset_index()[['ISBN',
                                                          'recommendation_index']].values.tolist())

    # Sort by recommendation index in descending order and return the top n_recommendations results
    recommendations = sorted(recommendations, key=lambda x: x[1],
                             reverse=True)[:n_recommendations]
    return recommendations


def generate_recommendations_for_user(train_data, user_info, n_recommendations=10, rating_weight=0.5, count_weight=0.5):
    """
    Efficiently generate a list of book recommendations for a given user, 
    based on a weighted score of average rating and number of ratings.

     parameter:
     - train_data (DataFrame): training set containing book, rating and user data.
     - user_info (dict): Dictionary containing user information such as country, state, city, age group.
     - n_recommendations (int): The total length of the recommendation list.
     - rating_weight (float): The weight of the average rating.
     - count_weight (float): The weight of the number of ratings.

     return:
     - list: ISBN list of recommended books.
    """
    # Filter data matching user information
    query_parts = []
    for key, value in user_info.items():
        if pd.notna(value):
            query_parts.append(f"`{key}` == '{value}'")  # Use backticks to handle column names that may contain spaces

    query_string = " & ".join(query_parts)
    if query_string:
        filtered_data = train_data.query(query_string)
    else:
        filtered_data = pd.DataFrame()

    if not filtered_data.empty:
        # Group by ISBN and calculate the average rating and number of ratings for each book
        grouped = filtered_data.groupby('ISBN')['Book-Rating'].agg(['mean', 'count'])
        # Calculate weighted score
        grouped['weighted_score'] = grouped['mean'] * rating_weight + grouped['count'] * count_weight
        # Sort by weighted score in descending order
        top_books = (grouped.sort_values(by='weighted_score', ascending=False)
                     .head(n_recommendations)
                     .index.tolist())
    else:
        top_books = []

    return top_books


def generate_recommendations_for_user2(train_data, user_info, n_recommendations=10):
    """
    Efficiently generate book recommendation lists for specified users.

     parameter:
     - train_data (DataFrame): training set containing book, rating and user data.
     - user_info (dict): Dictionary containing user information such as country, state, city, age group.
     - n_recommendations (int): The total length of the recommendation list.

     return:
     - list: ISBN list of recommended books.
    """
    # Filter data matching user information
    query_parts = []
    for key, value in user_info.items():
        if pd.notna(value):
            # Use backticks to handle column names that may contain spaces
            query_parts.append(f"`{key}` == '{value}'")

    query_string = " & ".join(query_parts)
    if query_string:
        filtered_data = train_data.query(query_string)
    else:
        filtered_data = pd.DataFrame()

    if not filtered_data.empty:
        # Group by ISBN and calculate the average rating and number of ratings for each book
        grouped = filtered_data.groupby('ISBN')['Book-Rating'].agg(['mean', 'count'])
        # First sort by the number of ratings in descending order, 
        # and then sort by the average rating in descending order if the numbers are the same.
        top_books = (grouped.sort_values(by=['count', 'mean'], ascending=[False, False])
                     .head(n_recommendations)
                     .index.tolist())
    else:
        top_books = []

    return top_books

import pandas as pd

def generate_recommendations_for_user(train_data, user_info, n_recommendations=10, rating_weight=0.5, count_weight=0.5):
    """
    Efficiently generate a list of book recommendations for a given user, based on a weighted score of average rating and number of ratings.

     parameter:
     - train_data (DataFrame): training set containing book, rating and user data.
     - user_info (dict): Dictionary containing user information such as country, state, city, age group.
     - n_recommendations (int): The total length of the recommendation list.
     - rating_weight (float): The weight of the average rating.
     - count_weight (float): The weight of the number of ratings.

     return:
     - list: ISBN list of recommended books.
    """
    # Filter data matching user information
    query_parts = []
    for key, value in user_info.items():
        if pd.notna(value):
            # Use backticks to handle column names that may contain spaces
            query_parts.append(f"`{key}` == '{value}'")

    query_string = " & ".join(query_parts)
    if query_string:
        filtered_data = train_data.query(query_string)
    else:
        filtered_data = pd.DataFrame()

    if not filtered_data.empty:
        # Group by ISBN and calculate the average rating and number of ratings for each book
        grouped = filtered_data.groupby('ISBN')['Book-Rating'].agg(['mean', 'count'])
        # Calculate weighted score
        grouped['weighted_score'] = grouped['mean'] * rating_weight + grouped['count'] * count_weight
        # Sort by weighted score in descending order
        top_books = (grouped.sort_values(by='weighted_score', ascending=False)
                     .head(n_recommendations)
                     .index.tolist())
    else:
        top_books = []

    return top_books


def calculate_recommendation_performance(test_data, train_data, threshold=7, top_n=10):
    """
    Calculate the performance metrics of a recommendation system to generate recommendations for each user using a specified training data set.

     parameter:
     - test_data (DataFrame): Test data set used to provide user information and ID.
     - train_data (DataFrame): Training data set used to calculate recommendations.
     - threshold (int): The rating threshold that is considered to be liked by the user.
     - top_n (int): The maximum number of recommendations per user.

     return:
     - dict: Dictionary containing precision, recall and accuracy.
    """
    TP = 0
    FP = 0
    FN = 0
    TN = 0

    filtered_test_ratings = test_data[test_data['Book-Rating'] >= threshold]
    grouped_filtered_test_ratings = filtered_test_ratings.groupby('User-ID')['ISBN'].apply(list)
    all_isbns_count = len(pd.unique(test_data['ISBN']))

    # Iterate over each user in the test data set
    for user_id, actual_likes in tqdm(list(grouped_filtered_test_ratings.items()), desc='Calculating metrics'):
        user_info = {
            'Closest Country': test_data.loc[test_data['User-ID'] == user_id, 'Closest Country'].iloc[0],
            'Closest Common State': test_data.loc[test_data['User-ID'] == user_id, 'Closest Common State'].iloc[0],
            'Closest Common City': test_data.loc[test_data['User-ID'] == user_id, 'Closest Common City'].iloc[0],
            'Age Group': test_data.loc[test_data['User-ID'] == user_id, 'Age Group'].iloc[0]
        }
        recommended_isbns = generate_recommendations_for_user(train_data, user_info, n_recommendations=top_n)
        recommended_isbns_set = set(recommended_isbns)  # convert list to set

        actual_likes_set = set(actual_likes)
        TP += len(recommended_isbns_set & actual_likes_set)  # Recommend and like
        FP += len(recommended_isbns_set - actual_likes_set)  # Recommend and dislike
        FN += len(actual_likes_set - recommended_isbns_set)  # Not recommended but like
        TN = all_isbns_count - len(recommended_isbns_set | actual_likes_set)  # Not recommended and dislike

    precision = TP / (TP + FP) if TP + FP > 0 else 0
    recall = TP / (TP + FN) if TP + FN > 0 else 0
    accuracy = (TP + TN) / (TP + FP + FN + TN) if TP + FP + FN + TN > 0 else 0

    return precision, recall, accuracy, TP, FP, FN, TN

#--------------
import pandas as pd

def precompute_recommendations(train_data, test_data, n_recommendations=10):
    all_user_recommendations = {}
    unique_users = test_data['User-ID'].unique()
    for user_id in unique_users:
        user_info = test_data[test_data['User-ID'] == user_id].iloc[0].to_dict()
        recommendations = generate_recommendations_for_user(train_data, user_info, n_recommendations)
        all_user_recommendations[user_id] = recommendations
    return all_user_recommendations

def calculate_recommendation_performance2(test_data, all_user_recommendations):
    TP = 0
    FP = 0
    FN = 0
    TN = 0
    all_isbns_count = len(pd.unique(test_data['ISBN']))

    for user_id, actual_likes in test_data.groupby('User-ID')['ISBN'].apply(set).items():
        recommended_isbns = set(zip(*all_user_recommendations.get(user_id, []))[0])
        actual_likes_set = actual_likes

        TP += len(recommended_isbns & actual_likes_set)
        FP += len(recommended_isbns - actual_likes_set)
        FN += len(actual_likes_set - recommended_isbns)
        TN = all_isbns_count - len(recommended_isbns | actual_likes_set)

    precision = TP / (TP + FP) if TP + FP > 0 else 0
    recall = TP / (TP + FN) if TP + FN > 0 else 0
    accuracy = (TP + TN) / (TP + FP + FN + TN) if TP + FP + FN + TN > 0 else 0

    return {'precision': precision, 'recall': recall, 'accuracy': accuracy}
#-------------------------------------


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
    books_path = 'BX-Books.csv'
    ratings_path = 'BX-Ratings.csv'
    users_path = '7p.csv'

    train_data, test_data, books = load_and_split_data(books_path, ratings_path,
                                                users_path)

    precision, recall, accuracy, TP, FP, FN, TN  = calculate_recommendation_performance(test_data, train_data,
                                                   threshold=7, top_n=10)

    print(f"Precision: {precision}, Recall: {recall}, Accuracy: {accuracy}")
    print(f"TP: {TP}, FP: {FP}, FN: {FN}, TN: {TN}")

    f_score = f_measure(tp=TP, fp=FP, fn=FN, beta=1.0)
    print(f"Calculated F-Score: {f_score}")

#main()