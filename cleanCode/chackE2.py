from matplotlib import pyplot as plt
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import numpy as np
import pandas as pd

# Load the CSV file to check its structure and missing data status
data_path = '7p.csv'
data = pd.read_csv(data_path)

# Display basic information and the first few rows of the dataset
data.info(), data.head()



# Function to adjust ages outside the [7, 96] range based on the distribution within the range
def adjust_age_out_of_bounds(age):
    if pd.isna(age) or age < 7 or age > 96:
        return np.random.choice(data.loc[(data['User-Age'] >= 7) & (data['User-Age'] <= 96), 'User-Age'].dropna())
    return age

# Apply constraints to the age data
data['User-Age'] = data['User-Age'].clip(lower=0, upper=102)  # Restrict ages to the 0-102 range first
data['User-Age'] = data['User-Age'].apply(adjust_age_out_of_bounds)  # Adjust out-of-bounds ages

# Check the modification results
data.describe()


# Label encoding for categorical data (country)
le = LabelEncoder()
data['Closest Country Encoded'] = le.fit_transform(data['Closest Country'].astype(str))

# Setup the imputer
imputer = IterativeImputer(estimator=RandomForestRegressor(n_estimators=10),
                           max_iter=10, random_state=0)

# Select columns for imputation
columns_for_imputation = ['User-Age', 'Closest Country Encoded']

# Perform multiple imputation
data_imputed = imputer.fit_transform(data[columns_for_imputation])

# Assign the imputed ages back to the dataframe
data['User-Age'] = data_imputed[:, 0]

# Check the results after imputation
data['User-Age'].describe(), data.head()


plt.figure(figsize=(10, 6))
plt.hist(data['User-Age'], bins=30, color='skyblue', edgecolor='black')
plt.title('Distribution of User Ages')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.grid(True)
plt.show()

data.to_csv('8p.csv',index=False)