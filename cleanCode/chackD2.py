import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

# Load and clean user data
users_path = '7p.csv'
users_df = pd.read_csv(users_path)

# Make sure the column names are correct
users_df.columns = ['User-ID', 'Closest Common City', 'Closest Common State', 'Closest Country', 'User-Age']
users_df['User-Age'] = pd.to_numeric(users_df['User-Age'], errors='coerce')

# Create a marker column for missing age
users_df['Missing-Age'] = users_df['User-Age'].isna()

# Check relationships with other variables
missing_age_corr = users_df[['Closest Common City', 'Closest Common State', 'Closest Country', 'Missing-Age']]\
    .groupby(['Closest Country', 'Closest Common State'])['Missing-Age'].mean()

# Visualizing the distribution of missing ages
sns.heatmap(missing_age_corr.unstack(level=0), annot=True, fmt=".2f")
plt.title('Age Missing Distribution by Country and State')
plt.show()

# Examine country and state relationships with missing age
missing_age_country = users_df.groupby('Closest Country')['Missing-Age'].mean().sort_values(ascending=False)
missing_age_state = users_df.groupby('Closest Common State')['Missing-Age'].mean().sort_values(ascending=False)

# Visualizing the missing relationship between country and age
missing_age_country.head(15).plot(kind='bar', figsize=(7,7), title='Missing Age Percentage by Country (top 15)')
plt.ylabel('Percentage')
plt.xticks(rotation=35)
plt.show()

# Visualize missing relationship between state and age
missing_age_state.plot(kind='bar', figsize=(6, 6), title='Missing Age Percentage by State')
plt.ylabel('Percentage')
plt.show()
