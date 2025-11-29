import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

# Load the data
file_path = '7p.csv'  # Replace 'your_file_path.csv' with the actual path to your CSV file
data = pd.read_csv(file_path)

# Identify records with age extremes and missing ages
extreme_ages_mask = (data['User-Age'] < 7) | (data['User-Age'] > 96)
missing_ages_mask = data['User-Age'].isna()

# Handle extreme values by assigning NaN to be imputed later
data.loc[extreme_ages_mask, 'User-Age'] = np.nan

# Apply imputation to fill all missing and extreme age values
imputer = IterativeImputer(max_iter=10, random_state=0)
ages = data['User-Age'].values.reshape(-1, 1)
imputed_ages = imputer.fit_transform(ages)
data['User-Age'] = imputed_ages.ravel()

# Optional: After imputation, ensure no age is beyond the plausible range (post-processing step)
data['User-Age'] = np.clip(data['User-Age'], 7, 96)

# Save the processed data back to a CSV file (optional)
data.to_csv('8p.csv', index=False)

# Print the head of the modified dataframe and describe to see new statistics
print(data.head())
print(data.describe())
