import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
import pandas as pd
import numpy as np

# Assuming the data is loaded in all_data
file_paths = [
    r'R-K1-0.csv',
    r'R-K1-1.csv',
    r'R-K1-2.csv',
    r'R-K1-3.csv',
    r'R-K1-4.csv',
    r'R-K1-5.csv',
    r'R-K1-6.csv',
    r'R-K1-7.csv',
    r'R-K1-8.csv',
    r'R-K1-9.csv'
]

# Read data from files and merge
all_data = pd.concat([pd.read_csv(file) for file in file_paths], ignore_index=True)

# Create a weight combination column and round the weights to one decimal place
all_data['Weights'] = all_data[['WF1', 'WF2', 'WF3']].apply(lambda x: f'({x.iloc[0]:.1f}, {x.iloc[1]:.1f}, {x.iloc[2]:.1f})', axis=1)

# Calculate average F-Score and confidence interval by combination
def mean_confidence_interval(data, confidence=0.95):
    a = 1.0 * np.array(data)
    n = len(a)
    m, se = np.mean(a), stats.sem(a)
    h = se * stats.t.ppf((1 + confidence) / 2., n-1)
    return m, m-h, m+h

grouped_data = all_data.groupby('Weights')['F-Score'].apply(lambda x: pd.Series(mean_confidence_interval(x))).unstack()
grouped_data.columns = ['Mean', 'Lower CI', 'Upper CI']
grouped_data.reset_index(inplace=True)

# Sort by Mean F-Score
grouped_data = grouped_data.sort_values(by='Mean', ascending=False)

# Calculate error range
error_bars = np.vstack([grouped_data['Mean'] - grouped_data['Lower CI'], grouped_data['Upper CI'] - grouped_data['Mean']])

# Set rainbow gradient color
cmap = plt.get_cmap('rainbow')
colors = cmap(np.linspace(1, 0, len(grouped_data)))

# Set image size to 1:2 (height:width), vertical bar chart
plt.figure(figsize=(20, 10))
x_positions = range(len(grouped_data))

bars = plt.bar(x_positions, grouped_data['Mean'], yerr=error_bars, capsize=5, color=colors, edgecolor='black')
plt.xticks(x_positions, grouped_data['Weights'], fontsize=12, rotation=45) # 轴标签旋转以适应显示
plt.ylabel('F-Score', fontsize=12)
plt.title('Sorted Performance and Confidence Intervals of Different Weight Combinations with Gradient Colors', fontsize=14)

plt.savefig("example_bar_chart_high_res2.png", dpi=1000, bbox_inches='tight')

plt.tight_layout()
plt.show()
