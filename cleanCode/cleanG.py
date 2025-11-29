import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from scipy.stats import chi2_contingency
from tqdm import tqdm
import logging
from sklearn.linear_model import LogisticRegression

# Load data
data = pd.read_csv('7p.csv')

# Optimize data types
data['User-ID'] = data['User-ID'].astype('int32')
for col in ['Closest Common City', 'Closest Common State', 'Closest Country']:
    data[col] = data[col].astype('category')

# Count the number of samples in each country
country_counts = data['Closest Country'].value_counts()

# Filter out countries with more than 50 samples
countries_over_50 = country_counts[country_counts > 50].index

# Take 50 samples from each eligible country
sampled_data = pd.DataFrame()
for country in countries_over_50:
    country_data = data[data['Closest Country'] == country].sample(n=50, random_state=1)
    sampled_data = pd.concat([sampled_data, country_data], ignore_index=True)

data = sampled_data

# Assuming 'User-Age' is the variable you care about
# Create a binary variable indicating which records are missing in 'User-Age'
data['Age_missing'] = data['User-Age'].isnull().astype(int)

# For every other attribute, check its association with 'Age_missing'
for column in tqdm(data.columns):
    if column != 'User-Age':
        contingency_table = pd.crosstab(data['Age_missing'], data[column].isnull().astype(int))
        chi2, p, _, _ = chi2_contingency(contingency_table)
        print(f'{column}: chi2 statistic={chi2}, p-value={p}')

# Coding categorical variables
data_encoded = pd.get_dummies(data, drop_first=True)

# Fill in missing values for numeric variables
imputer = SimpleImputer(strategy='mean')
data_encoded_filled = imputer.fit_transform(data_encoded)

# Configuration log
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger()

# Use logistic regression and turn on verbose logging
lr = LogisticRegression(max_iter=1000, solver='saga', verbose=1)
X = data_encoded_filled[:, 1:]  # all other variables
y = data_encoded_filled[:, 0]   # 'Age_missing' variable
lr.fit(X, y)

# Output the model coefficients to see which variables are significantly related to the missing age
print("Intercept:", lr.intercept_)
print("Coefficients:", lr.coef_)



