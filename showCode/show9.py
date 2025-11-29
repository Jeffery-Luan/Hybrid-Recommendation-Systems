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

    # Customize plot styles
    sns.set_context("notebook", font_scale=1.5)
    plt.rc('font', weight='bold')  # Make all text bold by default

    # Pair plot visualization
    pairplot = sns.pairplot(combined_data)
    #pairplot.fig.suptitle('Pair Plot of Recommendation Weights and Performance Metrics', fontsize=20, fontweight='bold')
    for ax in pairplot.axes.flatten():
        ax.set_xlabel(ax.get_xlabel(), fontsize=24)
        ax.set_ylabel(ax.get_ylabel(), fontsize=24)
    plt.show()

    # Correlation heatmap visualization
    plt.figure(figsize=(12, 8))
    sns.set(font_scale=1.2)
    heatmap = sns.heatmap(correlation, annot=True, cmap='coolwarm', fmt='.2f', annot_kws={"size": 12, "weight": "bold"})
    plt.title('Correlation Heatmap of Recommendation Weights and Performance Metrics', fontsize=20, fontweight='bold')
    plt.xticks(fontsize=14, fontweight='bold')
    plt.yticks(fontsize=14, fontweight='bold')
    plt.show()


# Example usage:
file_path = 'normal_rating2.csv'  # Change this path to your file path
visualize_recommendation_weights(file_path)
