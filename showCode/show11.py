import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd

# Loading data
file_path = 'user2_max_rating_n12.csv'
data = pd.read_csv(file_path)

# Filter data with WF3 equal to 0
filtered_data = data[data['WF3'] == 0]

# If there is no data with WF3 equal to 0, select the smallest value of WF3
if filtered_data.empty:
    min_wf3 = data['WF3'].min()
    filtered_data = data[data['WF3'] == min_wf3]
    print(f"No records with WF3 exactly zero. Using minimum WF3 = {min_wf3} instead.")
else:
    print("Displaying data for WF3 = 0.")

# Create a 3D scatter plot
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# Draw scatter
scatter = ax.scatter(filtered_data['WF1'], filtered_data['WF2'], filtered_data['F-Score'], c=filtered_data['F-Score'], cmap='viridis')

# Label the x,y,z
ax.set_xlabel('WF1')
ax.set_ylabel('WF2')
ax.set_zlabel('F-Score')
plt.title('3D Scatter Plot of WF1, WF2 vs F-Score')

# Colour the bar 
cbar = plt.colorbar(scatter)
cbar.set_label('F-Score')

# Mark the coordinates of all points
for i, row in filtered_data.iterrows():
    coord_text = f'({row["WF1"]:.1f}, {row["WF2"]:.1f}, {row["F-Score"]:.5f})'
    ax.text(row['WF1'], row['WF2'], row['F-Score'], coord_text, fontsize=7, color='black')

# Adjust viewing
ax.view_init(elev=18, azim=105)
'''
`elev` controls the up and down rotation angle, 
`azim` controls the left and right rotation angle
'''

plt.show()
