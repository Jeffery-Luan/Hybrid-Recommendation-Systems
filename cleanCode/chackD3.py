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

# Segmented age data
bins = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 150, 250]
users_df['Age-Group'] = pd.cut(users_df['User-Age'], bins=bins, include_lowest=True)

# Check mark column
missing_by_age_group = users_df.groupby('Age-Group')['Missing-Age'].mean()

# Make sure the missing proportion is calculated correctly
print(missing_by_age_group)

# Plot age range versus missing age
plt.figure(figsize=(10, 6))
missing_by_age_group.plot(kind='bar', color='blue', alpha=0.7)
plt.title('Missing Age Percentage by Age Group')
plt.xlabel('Age Group')
plt.ylabel('Missing Age Percentage')
plt.xticks(rotation=45)
plt.show()
