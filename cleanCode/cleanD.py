from nltk import ngrams, edit_distance
import pandas as pd
import json
import re
from tqdm import tqdm
from functools import lru_cache

data = pd.read_csv('3.csv')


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


replace(data, 'User-City')
clean1(data, 'User-City')
clean2(data, 'User-City')

data2 = data

def append_city_json_with_state_json(data, apjson, threshold=3):
    """Append city information to existing state name JSON"""
    # Count the number of occurrences of states and cities in each country by group
    city_counts_by_country_state = \
    data.groupby(['Closest Country', 'Closest Common State'])[
        'User-City'].value_counts().unstack(fill_value=0)

    # Loop through each country and state, find common cities and add to JSON
    for (country, state), cities in city_counts_by_country_state.iterrows():
        country = country.lower()
        state = state.lower()
        if country in apjson:
            # Ensure that the data corresponding to the country is a dictionary type
            if not isinstance(apjson[country], dict):
                apjson[country] = {st.lower(): {} for st in apjson[country]}
            # Check if the state name exists and update the city information
            if state in apjson[country]:
                # Get the list of cities in the state, the number of occurrences exceeds the threshold
                common_cities = cities[cities > threshold].index.tolist()
                # Update JSON data
                if common_cities:
                    apjson[country][state] = {"cities": common_cities}

    return apjson
def load_json(filename):
    with open(filename, 'r', encoding='utf-8') as file:
        data = json.load(file)
    return data

apjson = load_json('common_states_pretty.json')

updated_json = append_city_json_with_state_json(data2, apjson)

# Save updated JSON data
with open('common_cities_pretty.json', 'w') as file:
    json.dump(updated_json, file, indent=4)


cities_json = load_json('common_cities_pretty.json')

def find_closest_common_city(country, state, target_city):
    target_city = target_city.lower()
    min_distance = float('inf')
    closest_city = None
    normalized_min_distance = 1  # Default maximum dissimilarity
    normalized_similarity = 0

    city_list = []

    # Check if there is specific country and state information and there is a list of cities under the state
    if country in cities_json and state in cities_json[country] and 'cities' in cities_json[country][state]:
        city_list = cities_json[country][state]['cities']
    else:
        # If no specific country or state information is available, combine all cities for the search
        for country_states in cities_json.values():  # Iterate through the state dictionary for each country
            if isinstance(country_states, dict):  # Make sure country_states is a dictionary
                for state_info in country_states:  # Traverse status information
                    if 'cities' in country_states[state_info]:
                        city_list.extend(country_states[state_info]['cities'])

    # Search a filtered or merged city list
    for city in city_list:
        city_lower = city.lower()
        distance = edit_distance(target_city, city_lower)
        if distance < min_distance:
            min_distance = distance
            closest_city = city
            max_len = max(len(target_city), len(city_lower))
            normalized_min_distance = distance / max_len if max_len > 0 else 0
            normalized_similarity = 1 - normalized_min_distance

    return closest_city, min_distance, normalized_similarity



@lru_cache(maxsize=1024)
def process_city(country, state, city):
    if pd.isna(city):
        return None, None, None  # Adapt to three return values
    return find_closest_common_city(country, state, city)

def clean_city_names(data):
    tqdm.pandas(desc="Processing City Names")
    result_df = data.progress_apply(
        lambda row: process_city(row['Closest Country'], row['Closest Common State'], row['User-City']),
        axis=1).apply(pd.Series)
    data['Closest Common City'] = result_df[0]
    data['City Similarity'] = result_df[1]
    data['Standardized City Similarity'] = result_df[2]  # Newly added normalized similarity

# Load data and process it
data3 = data2[data2['User-City'].notnull()]
clean_city_names(data3)

data2 = pd.merge(data2, data3[['User-ID', 'Closest Common City', 'City Similarity', 'Standardized City Similarity']], on='User-ID', how='left')
data = pd.merge(data, data2[['User-ID', 'Closest Common City', 'City Similarity', 'Standardized City Similarity']], on='User-ID', how='left')

data.to_csv('4.csv', index=False)
print("Finished processing city names.")
