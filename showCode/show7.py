import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Function to calculate 95% confidence interval
def confidence_interval_95(mean, std, count):
    z = 1.96  # For 95% confidence
    se = std / np.sqrt(count)
    margin = z * se
    return (mean - margin, mean + margin)

# Function to filter and select unique values for WF1=1, WF2=0, WF3=0 in each fold
def filter_unique_wf1_1_wf2_0_wf3_0(df, n=10):
    condition = (df['WF1'] == 1) & (df['WF2'] == 0) & (df['WF3'] == 0)
    filtered = df[condition]
    return filtered.drop_duplicates().head(n)

# Load CSV files into dataframes
file_paths = [
    'R-K1-0.csv', 'R-K1-1.csv', 'R-K1-2.csv',
    'R-K1-3.csv', 'R-K1-4.csv', 'R-K1-5.csv',
    'R-K1-6.csv', 'R-K1-7.csv', 'R-K1-8.csv',
    'R-K1-9.csv'
]

# Read all CSV files into a dictionary of DataFrames
dfs = {f'Fold_{i}': pd.read_csv(file_path) for i, file_path in enumerate(file_paths)}

# Apply the function to each fold
filtered_dfs = {fold: filter_unique_wf1_1_wf2_0_wf3_0(df) for fold, df in dfs.items()}

# Concatenate the filtered DataFrames and calculate F-Score mean and std
filtered_combined_df = pd.concat(filtered_dfs.values(), keys=filtered_dfs.keys()).reset_index(level=0).rename(columns={'level_0': 'Fold'})

# Calculate the mean and std of F-Score
mean_fscore_wf1_1 = filtered_combined_df['F-Score'].mean()
std_fscore_wf1_1 = filtered_combined_df['F-Score'].std()
count_wf1_1 = len(filtered_combined_df)

# Create a DataFrame for the special cases
special_cases = [
    {"Condition": "Collaborative Filter(user)", "Mean F-Score": mean_fscore_wf1_1, "Std F-Score": std_fscore_wf1_1, "Count": count_wf1_1},
    {"Condition": "Base on Content", "Mean F-Score": 0.077694, "Std F-Score": 0.004089, "Count": 10},
    {"Condition": "Base on Demographic", "Mean F-Score": 0.020607, "Std F-Score": 0.001906, "Count": 10}
]

confidence_intervals = pd.DataFrame(special_cases)

# Recalculate the confidence interval for 95%
for index, row in confidence_intervals.iterrows():
    ci_lower, ci_upper = confidence_interval_95(row['Mean F-Score'], row['Std F-Score'], row['Count'])
    confidence_intervals.at[index, 'CI Lower'] = ci_lower
    confidence_intervals.at[index, 'CI Upper'] = ci_upper

# Plot the updated confidence intervals with 95% intervals
plt.figure(figsize=(17, 6))  # Width to height ratio 2:1
sns.set_theme(style="whitegrid")

# Draw the horizontal barplot
sns.barplot(x='Mean F-Score', y='Condition', data=confidence_intervals, capsize=0.1, palette='Set2', orient='h')

# Add thicker error bars for confidence intervals
plt.errorbar(
    x=confidence_intervals['Mean F-Score'],
    y=confidence_intervals['Condition'],
    xerr=[
        confidence_intervals['Mean F-Score'] - confidence_intervals['CI Lower'],
        confidence_intervals['CI Upper'] - confidence_intervals['Mean F-Score']
    ],
    fmt='o',
    capsize=8,
    capthick=3,
    elinewidth=3,
    ecolor='black',
    color='blue',
    linestyle='None'
)

# Add annotations for standard deviation
for index, row in confidence_intervals.iterrows():
    plt.text(row['Mean F-Score'] + 0.005, index, f"Std: {row['Std F-Score']:.4f}",
             verticalalignment='center', size=12, color='black', weight='semibold')

plt.title('F-Score Mean, 95% Confidence Intervals, and Standard Deviation for  3 RC System', weight='bold', size=14)
plt.xlabel('Mean F-Score', weight='bold', size=12)
plt.ylabel('Condition', weight='bold', size=12)
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.show()