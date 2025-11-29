from nltk import ngrams, edit_distance
import pandas as pd
import json
import re
from tqdm import tqdm
from functools import lru_cache

data = pd.read_csv('2.csv')


def replace(data, column):
    '''
    Before applying the operation, make sure the data is of string type, 
    otherwise the original value will be returned directly.
    '''
    data[column] = data[column].apply(
        lambda x: 'NONE' if isinstance(x, str) and re.match(
            r'(?i)[^\w\d]*[nN][^\w\d]+[aA][^\w\d]*'
            , x) else x)


def clean1(data, column):
    data[column] = data[column].apply(
        lambda x: x if not isinstance(x, str) else re.sub(r'[^a-zA-Z\s]', '',
                                                          x).strip())


def clean2(data, column):
    data[column] = data[column].apply(
        lambda x: x.upper() if isinstance(x, str) and len(
            x) <= 3 else x.lower() if isinstance(x, str) else x)


replace(data, 'User-State')
clean1(data, 'User-State')
clean2(data, 'User-State')

#data2 = data[data['Min Distance'] == 0]
data2 = data
#data2.to_csv('8.csv', index=False)


def generate_states_json_with_fixed_threshold(data, threshold=3):
    """Generate JSON data of state names above a certain threshold"""
    state_counts_by_country = data.groupby('Closest Country')[
        'User-State'].value_counts().unstack(fill_value=0)
    common_states = {}
    for country in state_counts_by_country.index:
        common_states[country] = state_counts_by_country.loc[country][
            state_counts_by_country.loc[country] > threshold].index.tolist()
    return common_states


def save_pretty_json(data, file_path):
    """Save JSON data in a nice format"""
    with open(file_path, 'w') as json_file:
        json.dump(data, json_file, indent=4, sort_keys=True)


# JSON file saving path
json_file_path = 'common_states_pretty.json'

# Generate and save JSON data
common_states = generate_states_json_with_fixed_threshold(data, threshold=3)

save_pretty_json(common_states, json_file_path)


def load_json(filename):
    with open(filename, 'r', encoding='utf-8') as file:
        return json.load(file)


# Load a JSON file of common state names
states_json = load_json('common_states_pretty.json')


def find_closest_common_state(country, target_state):
    target_state = target_state.lower()
    min_distance = float('inf')
    closest_state = None
    normalized_min_distance = 1  # Default is maximum dissimilarity
    normalized_similarity = 0    # The default is minimum similarity, indicating no similarity

    # Check if country specific information is available
    if country in states_json:
        states_to_check = states_json[country]
    else:
        # If there is no country information or the country information is invalid, check all country states
        states_to_check = [state for states_list in states_json.values() for state in states_list]

    for state in states_to_check:
        state_lower = state.lower()
        distance = edit_distance(target_state, state_lower)
        if distance < min_distance:
            min_distance = distance
            closest_state = state
            max_len = max(len(target_state), len(state_lower))
            normalized_min_distance = distance / max_len if max_len > 0 else 0
            normalized_similarity = 1 - normalized_min_distance  # 计算标准化相似度

    return closest_state, min_distance, normalized_similarity



@lru_cache(maxsize=1024)
def process_state(country, state):
    if pd.isna(state):
        return None, None, None  # Return 3 None
    return find_closest_common_state(country, state)

def clean_state_names(data):
    tqdm.pandas(desc="Processing State Names")
    result_df = data.progress_apply(
        lambda row: process_state(row['Closest Country'], row['User-State']),
        axis=1).apply(pd.Series)
    data['Closest Common State'] = result_df[0]
    data['State Similarity'] = result_df[1]
    data['Standardized State Similarity'] = result_df[2]  # Newly added normalized similarity

# Assume 'Closest Country' and 'User-State' columns already exist
data3 = data2[data2['User-State'].notnull()]
clean_state_names(data3)

data2 = pd.merge(data2, data3[
    ['User-ID', 'Closest Common State', 'State Similarity', 'Standardized State Similarity']], on='User-ID',
                 how='left')
data = pd.merge(data,
                data2[['User-ID', 'Closest Common State', 'State Similarity', 'Standardized State Similarity']],
                on='User-ID', how='left')

data.to_csv('3.csv', index=False)
print("Finished processing state names.")
