import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Function to load data and calculate correlation for WF1, WF2, and WF3 with F-Score
def load_and_correlate_all(file_path):
    data = pd.read_csv(file_path)
    return data['WF1'].corr(data['F-Score']), data['WF2'].corr(data['F-Score']), data['WF3'].corr(data['F-Score'])

# List of all file paths and indices
file_paths = [
    "book_max_rating_n3.csv",
    'book_max_rating_n4.csv',
    "book_max_rating_n5.csv",
    'book_max_rating_n6.csv',
    "book_max_rating_n10.csv",
    'book_max_rating_n11.csv',
    "book_max_rating_n13.csv",
    'book_max_rating_n15.csv',
    "book_max_rating_n17.csv",
    'book_max_rating_n19.csv',
    "book_max_rating_n21.csv",
    'book_max_rating_n23.csv',
    "book_max_rating_n25.csv",
    'book_max_rating_n27.csv',
    "book_max_rating_n29.csv",
    'book_max_rating_n31.csv',
    "book_max_rating_n33.csv",
]


file_paths2 = [
    'user2_max_rating_n1.csv',
    'user2_max_rating_n2.csv',
    'user2_max_rating_n3.csv',
    'user2_max_rating_n4.csv',
    'user2_max_rating_n5.csv',
    'user2_max_rating_n6.csv',
    'user2_max_rating_n7.csv',
    'user2_max_rating_n8.csv',
    'user2_max_rating_n9.csv',
    'user2_max_rating_n10.csv',
    'user2_max_rating_n11.csv',
    'user2_max_rating_n12.csv',
    'user2_max_rating_n13.csv',
    'user2_max_rating_n14.csv',
    'user2_max_rating_n15.csv',
    'user2_max_rating_n16.csv',
    'user2_max_rating_n17.csv',
    'user2_max_rating_n18.csv',
    'user2_max_rating_n19.csv',
    'user2_max_rating_n20.csv',
]
file_indices2 = list(range(1,21,1))
file_indices = [3,4,5,6,10,11,13,15,17,19,21,23,25,27,29,31,33]
# Calculate correlations for each file
correlations_wf1, correlations_wf2, correlations_wf3 = zip(*[load_and_correlate_all(path) for path in file_paths])

# Create a DataFrame to hold all correlations
correlation_matrix = pd.DataFrame({
    'WF1': correlations_wf1,
    'WF2': correlations_wf2,
    'WF3': correlations_wf3
}, index=file_indices)

# Sort the DataFrame by index for better visualization
sorted_correlation_matrix = correlation_matrix.sort_index()

# Create a heatmap of all correlation values
plt.figure(figsize=(18, 4))
sns.heatmap(sorted_correlation_matrix.T, annot=True, fmt=".2f", cmap="coolwarm", cbar="Correlation with F1-score",
             xticklabels=sorted_correlation_matrix.index)
plt.title('Heatmap of Correlations Between WF1, WF2, WF3 and F-Score Across Maximum number of book rating')
plt.xlabel('Maximum number of book rating')
plt.ylabel('Weight Factors')
plt.show()
