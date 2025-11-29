import pandas as pd


def fill_country_based_on_state(data, state_similarity_threshold=0.90, country_similarity_threshold=0.5):
    # Mark the countries that need to be populated
    needs_filling = data['Closest Country'].isna() | (data['Standardized Country similarity'] < country_similarity_threshold)

    # Process each row
    for index, row in data[needs_filling].iterrows():
        if pd.notna(row['Closest Common State']) and row['Standardized State Similarity'] > state_similarity_threshold:
            # Find all records with the same status and high similarity
            similar_rows = data[(data['Closest Common State'] == row['Closest Common State']) &
                                (data['Standardized State Similarity'] > state_similarity_threshold)]

            # Create a dictionary to count the number of matches for each country
            country_counts = {}
            for _, sim_row in similar_rows.iterrows():
                country = sim_row['Closest Country']
                if country in country_counts:
                    country_counts[country] += 1
                else:
                    country_counts[country] = 1

            # Select the country with the highest count (if there are valid candidate countries)
            if country_counts:
                best_country = max(country_counts, key=country_counts.get)
                # Only update when there is a clear best candidate
                if country_counts[best_country] > 1:
                    data.at[index, 'Closest Country'] = best_country
                    # Since it is based on state matching, we set a special value to represent this matching
                    data.at[index, 'Min Distance'] = -1
                    data.at[index, 'Standardized Country similarity'] = -1

    return data


def fill_country_based_on_city(data, city_similarity_threshold=0.90, country_similarity_threshold=0.5):
    # Mark the countries that need to be populated
    needs_filling = data['Closest Country'].isna() | (data['Standardized Country similarity'] < country_similarity_threshold)

    # Process each row
    for index, row in data[needs_filling].iterrows():
        if pd.notna(row['Closest Common City']) and row['Standardized City Similarity'] > city_similarity_threshold:
            # Find all records with the same city and high similarity
            similar_rows = data[(data['Closest Common City'] == row['Closest Common City']) &
                                (data['Standardized City Similarity'] > city_similarity_threshold)]

            # Create a dictionary to count the number of matches for each country
            country_counts = {}
            for _, sim_row in similar_rows.iterrows():
                country = sim_row['Closest Country']
                if country in country_counts:
                    country_counts[country] += 1
                else:
                    country_counts[country] = 1

            # Select the country with the highest count (if there are valid candidate countries)
            if country_counts:
                best_country = max(country_counts, key=country_counts.get)
                # Only update when there is a clear best candidate
                if country_counts[best_country] > 1:
                    data.at[index, 'Closest Country'] = best_country
                    # Since it is based on city matching, we set a special value to represent this matching
                    data.at[index, 'Min Distance'] = -1
                    data.at[index, 'Standardized Country similarity'] = -1

    return data

def fill_state_based_on_city(data, city_similarity_threshold=0.70, state_similarity_threshold=0.5):
    # Mark the states that need to be populated
    needs_filling = data['Closest Common State'].isna() | (data['Standardized State Similarity'] < state_similarity_threshold)

    # Process each row
    for index, row in data[needs_filling].iterrows():
        if pd.notna(row['Closest Common City']) and row['Standardized City Similarity'] > city_similarity_threshold:
            # If there is country information, search for the same city within the same country.
            if pd.notna(row['Closest Country']):
                similar_rows = data[(data['Closest Common City'] == row['Closest Common City']) &
                                    (data['Closest Country'] == row['Closest Country']) &
                                    (data['Standardized City Similarity'] > city_similarity_threshold)]
            else:
                # If there is no country information, search for the same city globally
                similar_rows = data[(data['Closest Common City'] == row['Closest Common City']) &
                                    (data['Standardized City Similarity'] > city_similarity_threshold)]

            # Create a dictionary to count the number of matches for each state
            state_counts = {}
            for _, sim_row in similar_rows.iterrows():
                state = sim_row['Closest Common State']
                if state in state_counts:
                    state_counts[state] += 1
                else:
                    state_counts[state] = 1

            # Select the state with the highest count (if there are valid candidate states)
            if state_counts:
                best_state = max(state_counts, key=state_counts.get)
                # Only update when there is a clear best candidate
                if state_counts[best_state] > 1:
                    data.at[index, 'Closest Common State'] = best_state
                    # Since it is based on city matching, we set a special value to represent this matching
                    data.at[index, 'State Similarity'] = -1
                    data.at[index, 'Standardized State Similarity'] = -1

    return data

# Assume data is a loaded DataFrame
data = pd.read_csv('4.csv')
data2 = fill_country_based_on_state(data)
#data2.to_csv('13.csv', index=False)

data3 = fill_country_based_on_city(data2)
#data3.to_csv('14.csv', index=False)

data4 = fill_state_based_on_city(data3)
data4.to_csv('5.csv', index=False)