# Import necessary libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Define the path to the extracted folder and CSV files
extract_folder_path = './'
csv_files = [
    'user_max_rating_n1.csv',
    'user_max_rating_n2.csv',
    'user_max_rating_n3.csv',
    'user_max_rating_n4.csv',
    'user_max_rating_n5.csv',
    'user_max_rating_n6.csv',
    'user_max_rating_n7.csv',
    'user_max_rating_n9.csv',
    'user_max_rating_n11.csv',
    'user_max_rating_n13.csv',
    'user_max_rating_n15.csv',
    'user_max_rating_n17.csv',
    'user_max_rating_n19.csv'
]


# Read all CSV files into a dictionary of DataFrames
dataframes = {file: pd.read_csv(f"{extract_folder_path}/{file}") for file in csv_files}

# Combine all DataFrames into one for seaborn plotting
combined_df = pd.concat([df.assign(Density=name) for name, df in dataframes.items()])
combined_df['Density'] = combined_df['Density'].str.extract(r'n(\d+)').astype(int)

# Function to create a refined heatmap between WF1/WF2 and F-Score across densities
def plot_refined_wf_fscore_heatmap(df, wf_column, fscore_column='F-Score', density_column='Density'):
    unique_values = sorted(df[wf_column].unique())  # Extract unique WF values
    pivot_table = df.pivot_table(index=density_column, columns=wf_column, values=fscore_column, aggfunc='mean')
    pivot_table = pivot_table.loc[:, unique_values]  # Retain only unique columns
    pivot_table.columns = [round(col, 1) for col in pivot_table.columns]  # Round WF values to one decimal place

    # Define a custom color palette
    cmap = sns.diverging_palette(240, 10, s=90, l=50, as_cmap=True, sep=20, center="dark")

    # Plot the heatmap
    plt.figure(figsize=(12, 4))
    sns.heatmap(pivot_table, annot=True, fmt=".3f", cmap=cmap, cbar_kws={'label': f'{fscore_column} Average'})
    plt.title(f'Heatmap of {wf_column} vs {fscore_column} Across Densities')
    plt.xlabel(wf_column)
    plt.ylabel(density_column)
    plt.show()

# Plot refined heatmaps for WF1 and WF2 against F-Score
plot_refined_wf_fscore_heatmap(combined_df, 'WF1')
#plot_refined_wf_fscore_heatmap(combined_df, 'WF2')
