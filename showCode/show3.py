import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Assuming the data has been loaded as DataFrame
data = pd.read_csv('n1.csv')  # Please replace with your dataset file path

# Age distribution density map
plt.figure(figsize=(8, 6))
data['User-Age'].plot(kind='density', color='purple')
plt.title('Age Distribution Density')
plt.xlabel('Age')
plt.ylabel('Density')
plt.savefig('Age_Distribution_Density_Plot.png')
plt.show()

# Age group distribution pie chart
age_group_distribution = data['Age Group'].value_counts()

plt.figure(figsize=(10, 8))
wedges, texts = plt.pie(age_group_distribution, startangle=90, colors=plt.cm.Paired(np.arange(len(age_group_distribution))))
plt.title('Age Group Distribution with Enhanced Legend')

# Add labels
labels = [f'{label} - {pct:.1f}%' for label, pct in zip(age_group_distribution.index, age_group_distribution / age_group_distribution.sum() * 100)]
plt.legend(wedges, labels, title="Age Groups", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
plt.savefig('Age_Group_Distribution_Pie_Chart.png')
plt.show()


# Country distribution pie chart
country_distribution = data['Closest Country'].value_counts().head(10)  # Select top 10 countries

plt.figure(figsize=(8, 4))
wedges, texts = plt.pie(country_distribution, startangle=90, colors=plt.cm.tab20c(np.arange(len(country_distribution))))
plt.title('        Top 10 Countries Distribution with Enhanced Legend')

# Add labels
labels = [f'{label} - {pct:.1f}%' for label, pct in zip(country_distribution.index, country_distribution / country_distribution.sum() * 100)]
plt.legend(wedges, labels, title="Countries", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
plt.savefig('Top_10_Countries_Distribution_Pie_Chart.png') 
plt.show()