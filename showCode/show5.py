import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Loading data
data = pd.read_csv('n1.csv')

# Number of user reviews and number of books rated by users
user_review_counts = data['User-ID'].value_counts()
book_review_counts = data['ISBN'].value_counts()

# Remove extreme values: remove the highest 5% of values in each distribution
def remove_high_extremes(series):
    high = series.quantile(0.975)
    return series[series <= high]

filtered_user_reviews = remove_high_extremes(user_review_counts)
filtered_book_reviews = remove_high_extremes(book_review_counts)

'''
Convert the result to a DataFrame, 
using reset_index() to handle possible index mismatch issues
'''
review_data = pd.DataFrame({
    'Filtered User Reviews': filtered_user_reviews.reset_index(drop=True),
    'Filtered Book Reviews': filtered_book_reviews.reset_index(drop=True)
})

# The lengths may be different, we need to fill in NaN values

# Change data to long format
long_format_data = review_data.melt(var_name='Type', value_name='Count')

# Create a violin plot
plt.figure(figsize=(8, 8))
sns.violinplot(x='Type', y='Count', data=long_format_data)
plt.title('Review Counts Distribution Excluding Top 5% Extremes')
plt.legend(title="Legend")
plt.savefig('Review_Counts_Distribution_Violin.png')
plt.show()
