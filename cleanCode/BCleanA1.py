import pandas as pd
import re

# Function that replaces punctuation marks with spaces and removes spaces at both ends
# Function to replace punctuation marks with spaces and other unusual symbols
def replace_punctuation_and_trim(text):
    if isinstance(text, (int, float)):
        text = str(text)
    if isinstance(text, str):
        # Replace punctuation with spaces
        text = re.sub(r'[^\w\s]', ' ', text)
        # Remove unusual symbols (outside Unicode range)
        text = re.sub(r'[^\x00-\x7F]', '', text)
        # Merge extra spaces
        text = re.sub(r'\s+', ' ', text).strip()
    return text

# Load input CSV file into DataFrame
data = pd.read_csv('BX-Books.csv')  # Assume the file encoding may not be the default UTF-8

# List of column names that need to be cleaned (adjusted based on actual data)
columns_to_clean = ['Book-Title', 'Book-Author', 'Book-Publisher']

# Apply cleaning function to each column
for column in columns_to_clean:
    if column in data.columns:
        data[column] = data[column].apply(replace_punctuation_and_trim)

# Save the cleaned DataFrame as a new CSV file
output_file = 'CB1.csv'
data.to_csv(output_file, index=False)

print(f'Cleaned data has been saved to {output_file}')
