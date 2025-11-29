import pandas as pd

data = pd.read_csv('BX-Users.csv')

# Find all rows with non-integer and floating point numbers using regular expressions
invalid_ages = data['User-Age'].astype(str).str.match(r'^\d+(\.\d+)?$') == False
valid_ages = data['User-Age'].astype(str).str.match(r'^\d+(\.\d+)?$') == True

# Filter out data that does not meet conditions
invalid_data = data[invalid_ages]
valid_data = data[valid_ages]

# Print out the total number of data that does not meet the conditions
print(f"Total invalid entries: {invalid_data.shape[0]}")

# Print out the total number of blank values in the User-Age column
total_null = data['User-Age'].isnull().sum()
print(f"Total null values in User-Age: {total_null}")

# Print out the total number of non-blank values in invalid_data
total_non_null_invalid = invalid_data['User-Age'].notnull().sum()
print(f"Non-null invalid entries: {total_non_null_invalid}")

# Print out the proportion of invalid_data of data
invalid_ratio = invalid_data.shape[0] / data.shape[0]
print(f"Ratio of invalid entries: {invalid_ratio:.2%}")

# Print out the ratio of invalid_data non-blank to data non-blank
non_null_ratio = total_non_null_invalid / data['User-Age'].notnull().sum()
print(f"Ratio of non-null invalid entries: {non_null_ratio:.2%}")

# View defect data in EXCEL
# invalid_data.to_csv('de1.csv', index=False)

# Copy data to data2
data2 = data.copy(deep=True)

data2['User-Age'] = data2['User-Age'].str.replace('\D', '', regex=True)

data2.to_csv('1.csv', index=False)