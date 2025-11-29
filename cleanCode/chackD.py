import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Load and view user data
users_path = '7p.csv'
users_df = pd.read_csv(users_path)

# Analyze data patterns for missing ages
missing_age_df = users_df[users_df['User-Age'].isna()]
non_missing_age_df = users_df[~users_df['User-Age'].isna()]

# Visualizing missing data
sns.histplot(non_missing_age_df['User-Age'], kde=True)
plt.title("Age Distribution (Non-Missing Values)")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()

# View other variables related to age (cities & countries)
sns.boxplot(x='User-Country', y='User-Age', data=non_missing_age_df)
plt.xticks(rotation=90)
plt.show()

# Determine filling strategies based on relevance
# 1. Make predictions using a logistic regression model
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

# Select age-related features
features = ['User-City', 'User-State', 'User-Country']

# Fill other missing values, coding and normalization
preprocessor = ColumnTransformer(
    transformers=[
        ('num', SimpleImputer(strategy='most_frequent'), ['User-City', 'User-State']),
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['User-Country'])
    ]
)

# Create popeline
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression())
])

# Splitting data
X_train, X_test, y_train, y_test = train_test_split(non_missing_age_df[features], non_missing_age_df['User-Age'], test_size=0.2, random_state=42)

# Training data
pipeline.fit(X_train, y_train)

# Prediction of ages
predicted_ages = pipeline.predict(missing_age_df[features])

# Fill missing values with predicted age
users_df.loc[users_df['User-Age'].isna(), 'User-Age'] = predicted_ages
