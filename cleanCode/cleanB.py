from nltk import ngrams, edit_distance
import pandas as pd
import json
import re
from tqdm import tqdm
from functools import lru_cache

data = pd.read_csv('1.csv')

def load_json(filename):
    with open(filename, 'r', encoding='utf-8') as file:
        data = json.load(file)
    return data

country_json = load_json('Transformed_Countries_Abbreviations2.json')

def compare_country_names(name1, name2):
    name1, name2 = name1.lower(), name2.lower()
    return edit_distance(name1, name2)


def replace(data, column):
    '''
    Before applying the operation, make sure the data is of string type, 
    otherwise the original value will be returned directly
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


replace(data, 'User-Country')
clean1(data, 'User-Country')
clean2(data, 'User-Country')

data2 = data[data['User-Country'].notnull()]
#data2 = data2.sample(10000)

@lru_cache(maxsize=1024)
def find_closest_country(target_country):
    target_country = target_country.lower()
    min_distance = float('inf')
    closest_country = None
    normalized_min_distance = 1  # Default is maximum dissimilarity
    normalized_similarity = 0

    for country, aliases in country_json.items():
        aliases.append(country)  # Include the full name of the country
        for alias in aliases:
            alias = alias.lower()
            distance = edit_distance(target_country, alias)
            if distance < min_distance:
                min_distance = distance
                closest_country = country
                max_len = max(len(target_country), len(alias))
                normalized_min_distance = distance / max_len if max_len > 0 else 0  # Calculate normalized edit distance
                normalized_similarity = 1 - normalized_min_distance

    return closest_country, min_distance, normalized_similarity


closest_country, min_distance, normalized_min_distance = find_closest_country("Chiaa")
print(closest_country, min_distance ,normalized_min_distance)

# Use tqdm to wrap the apply function to show progress
tqdm.pandas(desc="Finding Closest Country")
# Convert the result to a DataFrame with 2 columns
result_df = data2['User-Country'].progress_apply(
    lambda x: find_closest_country(x)).apply(pd.Series)

# Assign these columns into data DataFrame
data2['Closest Country'] = result_df[0]
data2['Min Distance'] = result_df[1]
data2['Standardized Country similarity'] = result_df[2]

data = pd.merge(data, data2[['User-ID', 'Closest Country', 'Min Distance', 'Standardized Country similarity']], on='User-ID', how='left')

data.to_csv('2.csv', index=False)


