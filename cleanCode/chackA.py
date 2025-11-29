import pandas as pd

# Loading data
data = pd.read_csv('7p.csv')  # Change it to file path
df_ratings = pd.read_csv('BX-NewBooksRatings.csv')  # Change it to file path

# Combine data using left join
merged_df = pd.merge(df_ratings, data, on='User-ID', how='left')

# Add age grouping column
def classify_age(age):
    if pd.isnull(age):
        return 'Privacy'  # Handling null values
    elif age < 13:
        return 'Other Age'  # Those under 13 years old are classified as other ages
    elif 13 <= age <= 19:
        return 'Adolescents' 
    elif 20 <= age <= 35:
        return 'Young adults'  
    elif 36 <= age <= 55:
        return 'Middle-aged'  
    elif 56 <= age <= 65:
        return 'Elderly'  
    elif 65 <= age <= 80:
        return 'Very Elderly'  # Those over 70 years old are also classified as elderly
    else:
        return 'Other Age'  # Other ineligible ages

# Apply classification function
merged_df['Age Group'] = merged_df['User-Age'].apply(classify_age)

# Display the first few rows of data after merging to confirm successful merging and age grouping
print(merged_df.head())

# Save merged data to new CSV file
merged_df.to_csv('8_test2.csv', index=False)
