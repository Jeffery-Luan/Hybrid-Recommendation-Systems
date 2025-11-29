import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

# Assuming the data has been loaded as DataFrame
data = pd.read_csv('n1.csv')

# Distribution of number of user reviews
user_review_counts = data['User-ID'].value_counts()
# Distribution of the number of user reviews of books
book_review_counts = data['ISBN'].value_counts()

plt.figure(figsize=(12, 6))
sns.violinplot(data=[user_review_counts, book_review_counts], inner="quartile")
plt.xticks([0, 1], ['User Review Counts', 'Book Review Counts'])
plt.title('Review Counts Distribution')
plt.legend(['Users', 'Books'], title="Legend")
plt.savefig('Review_Counts_Distribution_Violin.png')
plt.show()


plt.figure(figsize=(6, 8))
sns.violinplot(data=data['Book-Rating'], inner="quartile", orient='v')
plt.title('Rating Distribution with Violin Plot')
plt.xlabel('Ratings')
plt.savefig('Rating_Distribution_Violin.png')
plt.show()


# histogram
plt.figure(figsize=(8, 6))
plt.hist(data['Book-Rating'], bins=10, edgecolor='black')
plt.title('Rating Distribution Histogram')
plt.xlabel('Rating')
plt.ylabel('Frequency')
plt.savefig('Rating_Distribution_Histogram.png')
plt.show()

# boxplot
plt.figure(figsize=(6, 8))
sns.boxplot(y=data['Book-Rating'])
plt.title('Rating Distribution Box Plot')
plt.xlabel('Ratings')
plt.savefig('Rating_Distribution_Boxplot.png')
plt.show()

plt.figure(figsize=(8, 8))
sns.kdeplot(data['Book-Rating'], shade=True)
plt.title('Rating Distribution KDE')
plt.xlabel('Ratings')
plt.show()

plt.figure(figsize=(8, 8))
rating_counts = data['Book-Rating'].value_counts().sort_index()
plt.bar(rating_counts.index, rating_counts.values)
plt.title('Rating Distribution Bar Chart')
plt.xlabel('Ratings')
plt.ylabel('Count')
plt.show()


book_ratings_data = data['Book-Rating']

# Create a horizontal boxplot for book ratings distribution
plt.figure(figsize=(8, 8))
plt.boxplot(book_ratings_data, vert=False, patch_artist=True, boxprops=dict(facecolor='lightcoral'))
plt.title('Distribution of Book Ratings')
plt.xlabel('Book Ratings')
plt.grid(axis='x', linestyle='--', alpha=0.7)

plt.show()