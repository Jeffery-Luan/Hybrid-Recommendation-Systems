import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# Define a function for reading and visualizing the data
def visualize_recommendation_weights(file_path):
    # Load the dataset
    data = pd.read_csv(file_path)

    # Extract the weight columns and performance metrics
    weights = data[['WF1', 'WF2', 'WF3']]
    metrics = data[['Precision', 'Recall', 'Accuracy', 'F-Score']]

    # Combine weights and metrics
    combined_data = pd.concat([weights, metrics], axis=1)

    # Compute correlations
    correlation = combined_data.corr()

    # Pair plot visualization
    sns.pairplot(combined_data)
    plt.show()

    # Correlation heatmap visualization
    plt.figure(figsize=(12, 8))
    sns.heatmap(correlation, annot=True, cmap='coolwarm', fmt='.2f')
    plt.show()


# Example usage:
file_path = 'testA2.csv'  # Change this path to your file path
visualize_recommendation_weights(file_path)
