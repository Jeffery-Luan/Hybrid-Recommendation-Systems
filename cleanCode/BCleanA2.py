import pandas as pd
import re

# Verify ISBN-10
def is_valid_isbn10(isbn):
    if len(isbn) != 10 or not isbn[:-1].isdigit():
        return False
    sum = 0
    for i in range(9):
        sum += int(isbn[i]) * (10 - i)
    check_digit = isbn[-1].upper()
    sum += 10 if check_digit == 'X' else int(check_digit)
    return sum % 11 == 0

# Verify ISBN-13
def is_valid_isbn13(isbn):
    if len(isbn) != 13 or not isbn.isdigit():
        return False
    sum = 0
    for i, digit in enumerate(isbn):
        sum += int(digit) * (1 if i % 2 == 0 else 3)
    return sum % 10 == 0

# Standardized ISBN format
def normalize_isbn(isbn):
    isbn = re.sub(r'[^0-9Xx]', '', str(isbn))
    if len(isbn) == 10 and is_valid_isbn10(isbn):
        return '978' + isbn[:-1] + calculate_isbn13_check_digit('978' + isbn[:-1])
    elif len(isbn) == 13 and is_valid_isbn13(isbn):
        return isbn
    return None

# Calculate ISBN-13 check digit
def calculate_isbn13_check_digit(isbn):
    sum = 0
    for i, digit in enumerate(isbn):
        sum += int(digit) * (1 if i % 2 == 0 else 3)
    check_digit = (10 - sum % 10) % 10
    return str(check_digit)

'''
Functions that replace punctuation marks with spaces, 
delete Chinese characters, and merge excess spaces
'''
def replace_punctuation_and_trim(text):
    if isinstance(text, (int, float)):
        text = str(text)
    if isinstance(text, str):
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'[^\x00-\x7F]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
    return text

# Load input CSV file into DataFrame
data = pd.read_csv('BX-Books.csv')
data2 = pd.read_csv('BX-Ratings.csv')

# List of column names that need to be cleaned
columns_to_clean = ['Book-Title', 'Book-Author', 'Book-Publisher']

# clean columns
for column in columns_to_clean:
    if column in data.columns:
        data[column] = data[column].apply(replace_punctuation_and_trim)

# Handle ISBN columns
if 'ISBN' in data.columns:
    data['ISBN'] = data['ISBN'].apply(normalize_isbn)

if 'ISBN' in data.columns:
    data2['ISBN'] = data2['ISBN'].apply(normalize_isbn)

# Remove invalid ISBNs
#data = data[data['ISBN'].notna()]

# Remove duplicates
#data = data.drop_duplicates(subset='ISBN')

# Save the cleaned DataFrame as a new CSV file
output_file = 'CB2.csv'
data.to_csv(output_file, index=False)

output_file2 = 'CR2.csv'
data2.to_csv(output_file2, index=False)

print(f'Cleaned data has been saved to {output_file}')


#--------------------