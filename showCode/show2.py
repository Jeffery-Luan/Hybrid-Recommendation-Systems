import matplotlib.pyplot as plt
import pandas as pd

# Load your data
data = pd.read_csv('7p.csv')
ages = data['User-Age'].dropna()

# Calculate quartiles and interquartile range
Q1 = ages.quantile(0.25)
Q3 = ages.quantile(0.75)
IQR = Q3 - Q1

# Determine the whiskers and outlier thresholds
lower_whisker = Q1 - 1.5 * IQR
upper_whisker = Q3 + 1.5 * IQR
lower_outlier = Q1 - 3 * IQR
upper_outlier = Q3 + 3 * IQR

# Plotting the boxplot
plt.figure(figsize=(6, 6))
plt.boxplot(ages, vert=False, patch_artist=True, notch=True)


plt.annotate(f'Outliers: {Q3 + 3*IQR}', xy=(Q3 + 3*IQR, 1.05), xytext=(Q3 + 3*IQR, 1.3), ha='center',
             arrowprops=dict(facecolor='green', shrink=0.05))

plt.annotate(f'Suspected outliers: {Q1 - 1.5*IQR}', xy=(Q1 - 1.5*IQR, 1.1), xytext=(Q1 - 1.5*IQR, 1.4), ha='center',
             arrowprops=dict(facecolor='green', shrink=0.05))


# Annotations for quartiles and whiskers
plt.annotate(f'Q3: {Q3}', xy=(Q3, 1.05), xytext=(Q3, 1.15), ha='center',
             arrowprops=dict(facecolor='black', shrink=0.05))
plt.annotate(f'    Upper Whisker:   {min(ages.max(), upper_whisker)}', xy=(upper_whisker, 1.05), xytext=(upper_whisker, 1.2), ha='center',
             arrowprops=dict(facecolor='green', shrink=0.05))



plt.title('Boxplot of User Ages with Outliers Marked')
plt.xlabel('Age')
plt.grid(True)
plt.legend()
plt.show()
