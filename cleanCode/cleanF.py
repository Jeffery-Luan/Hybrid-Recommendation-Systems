import pandas as pd
from nltk import edit_distance
from tqdm import tqdm
from collections import defaultdict

def preprocess_name(name, directional_words=None):
    if pd.isna(name):
        return name  # Return the NaN value directly
    name = str(name).lower()
    if directional_words:
        words = name.split()
        name = ' '.join(word for word in words if word not in directional_words)
    return name

def apply_preprocessing(data, column_name, directional_words=None):
    data_copy = data.copy()
    data_copy[f'Preprocessed {column_name}'] = data_copy[column_name].apply(lambda x: preprocess_name(x, directional_words) if pd.notna(x) else x)
    return data_copy

def calculate_frequencies(data, column_name):
    return data[column_name].value_counts().to_dict()

def find_similar_items(data, item_frequencies, column_name, scope_column=None, target_similarity=0.8):
    edit_distance_pairs_with_scope = []
    item_dict = defaultdict(list)
    for index, row in data.iterrows():
        preprocessed = row[f'Preprocessed {column_name}']
        original = row[column_name]
        scope = row[scope_column] if scope_column and scope_column in data.columns else 'global'
        item_dict[(preprocessed, scope)].append((original, scope))

    processed_keys = list(item_dict.keys())
    for i in tqdm(range(len(processed_keys)), desc='Processing Items'):
        key_i = processed_keys[i]
        for j in range(i + 1, len(processed_keys)):
            key_j = processed_keys[j]
            if key_i[1] == key_j[1]:  # Compare only within the same scope
                if pd.isna(key_i[0]) or pd.isna(key_j[0]):
                    continue  # Skip comparison if either key is NaN
                distance = edit_distance(key_i[0], key_j[0])
                max_len = max(len(key_i[0]), len(key_j[0]))
                normalized_similarity = 1 - (distance / max_len)
                if normalized_similarity > target_similarity:
                    for item_i, scope_i in item_dict[key_i]:
                        for item_j, scope_j in item_dict[key_j]:
                            if item_i != item_j:
                                freq_i = item_frequencies.get(item_i, 0)
                                freq_j = item_frequencies.get(item_j, 0)
                                edit_distance_pairs_with_scope.append((item_i, freq_i, scope_i, item_j, freq_j, scope_j, normalized_similarity))
    return edit_distance_pairs_with_scope

def replace_items(data, edit_distance_pairs_with_scope, column_name, scope_column=None):
    replacements = {}
    data_copy = data.copy()
    for s1, freq1, scope1, s2, freq2, scope2, sim in edit_distance_pairs_with_scope:
        if pd.isna(s1) or pd.isna(s2):
            continue
        key_to_replace = (s2, scope2) if freq1 >= freq2 else (s1, scope1)
        replacement_value = s1 if freq1 >= freq2 else s2
        replacements[key_to_replace] = replacement_value

    for index, row in data_copy.iterrows():
        current_item = row[column_name]
        current_scope = row[scope_column] if scope_column in data.columns and pd.notna(row[scope_column]) else 'global'
        item_scope_tuple = (current_item, current_scope)
        if item_scope_tuple in replacements:
            data_copy.loc[index, column_name] = replacements[item_scope_tuple]

    return data_copy, replacements

def multy_process_data(data, column_name, scope_column=None, target_similarity = 0.8, directional_words=None):
    data = apply_preprocessing(data, column_name, directional_words)
    item_frequencies = calculate_frequencies(data, column_name)
    similar_items = find_similar_items(data, item_frequencies, column_name, scope_column, target_similarity)
    data, replacements = replace_items(data, similar_items, column_name, scope_column)
    if replacements:
        print("Unique Replacements:")
        for (original, original_scope), replaced in replacements.items():
            print(f"'{original}' in scope '{original_scope}' --> '{replaced}'")
        data = multy_process_data(data, column_name, scope_column, target_similarity, directional_words)

    # Delete preprocessed attribute columns
    if f'Preprocessed {column_name}' in data.columns:
        data.drop(columns=[f'Preprocessed {column_name}'], inplace=True)

    return data

# Loading Data
data = pd.read_csv('5.csv')
directional_words={"north", "south", "east", "west", "northern", "southern", "eastern", "western", "upper", "lower"}

# Processing status
print("Processing states...")
data = multy_process_data(data, 'Closest Common State', 'Closest Country', target_similarity=0.8, directional_words=directional_words)

# Processing cities
print("Processing cities...")
data = multy_process_data(data, 'Closest Common City', 'Closest Country', target_similarity=0.8, directional_words=directional_words)

# Save modified data
data.to_csv('6.csv', index=False)
