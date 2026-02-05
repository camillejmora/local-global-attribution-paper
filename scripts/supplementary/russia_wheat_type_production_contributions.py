"""Create stacked bar chart of wheat production contributions by oblast."""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from folder_settings import (LEGEND_AXES_STYLE, TITLE_STYLE, COMPHREHENSIVE_PROD_CONTRIBUTION_PATH, 
PLOTS_OUTPUT_DIR)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

# Load data and calculate total contributions
contributions = pd.read_csv(COMPHREHENSIVE_PROD_CONTRIBUTION_PATH)
contributions['Total_Contribution'] = (contributions['Spring_Pct_of_Total_Production_Avg'] + 
                                       contributions['Winter_Pct_of_Total_Production_Avg'])

# Separate major oblasts (>=0.5% contribution) and group minor ones
threshold = 0.5
major_oblasts = contributions[contributions['Total_Contribution'] >= threshold].sort_values('Total_Contribution', ascending=False)
minor_oblasts = contributions[contributions['Total_Contribution'] < threshold]

# Prepare plot data
oblast_names = list(major_oblasts['Oblast']) + ['Other (<0.5%)']
spring_values = list(major_oblasts['Spring_Pct_of_Total_Production_Avg']) + [minor_oblasts['Spring_Pct_of_Total_Production_Avg'].sum()]
winter_values = list(major_oblasts['Winter_Pct_of_Total_Production_Avg']) + [minor_oblasts['Winter_Pct_of_Total_Production_Avg'].sum()]

# Calculate percentages for pie charts
# Average (1996-2018)
total_spring_avg = contributions['Spring_Pct_of_Total_Production_Avg'].sum()
total_winter_avg = contributions['Winter_Pct_of_Total_Production_Avg'].sum()
pct_spring_avg = (total_spring_avg / (total_spring_avg + total_winter_avg)) * 100
pct_winter_avg = (total_winter_avg / (total_spring_avg + total_winter_avg)) * 100

# 2010
total_spring_2010 = contributions['Spring_Pct_of_Total_Production_2010'].sum()
total_winter_2010 = contributions['Winter_Pct_of_Total_Production_2010'].sum()
pct_spring_2010 = (total_spring_2010 / (total_spring_2010 + total_winter_2010)) * 100
pct_winter_2010 = (total_winter_2010 / (total_spring_2010 + total_winter_2010)) * 100

# Create figure
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(oblast_names))

# Create stacked bars
ax.bar(x, winter_values, 0.8, label='Winter Wheat', color='blue')
ax.bar(x, spring_values, 0.8, bottom=winter_values, label='Spring Wheat', color='orange')

# Configure axes
ax.set_xlabel('Oblast', fontsize=TITLE_STYLE['font.size'])
ax.set_ylabel('Contribution (%)', fontsize=LEGEND_AXES_STYLE['font.size'])
ax.set_title('Average production contributions by oblast (1996-2018)', fontsize=TITLE_STYLE['font.size'], fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(oblast_names, rotation=45, ha='right', fontsize=LEGEND_AXES_STYLE['font.size'])
ax.set_ylim(0, max([w + s for w, s in zip(winter_values, spring_values)]) * 1.05)
ax.grid(axis='y', alpha=0.3)

# Add legend at bottom
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.35), ncol=2, 
          fontsize=LEGEND_AXES_STYLE['font.size'], frameon=False)

# Add two smaller inset pie charts in top right corner
pie_size = 0.15
pie_x_start = 0.70
pie_y_top = 0.68
pie_y_bottom = 0.51

# Pie 1: Average 1996-2018 (top)
ax_pie1 = fig.add_axes([pie_x_start, pie_y_top, pie_size, pie_size])
ax_pie1.pie([pct_winter_avg, pct_spring_avg], 
            labels=[f'{pct_winter_avg:.1f}%', f'{pct_spring_avg:.1f}%'], 
            colors=['blue', 'orange'], startangle=90, textprops={'fontsize': 7})
ax_pie1.set_title('Average\n1996-2018', fontsize=8, fontweight='bold', pad=3)

# Pie 2: 2010 (bottom)
ax_pie2 = fig.add_axes([pie_x_start, pie_y_bottom, pie_size, pie_size])
ax_pie2.pie([pct_winter_2010, pct_spring_2010], 
            labels=[f'{pct_winter_2010:.1f}%', f'{pct_spring_2010:.1f}%'], 
            colors=['blue', 'orange'], startangle=90, textprops={'fontsize': 7})
ax_pie2.set_title('2010', fontsize=8, fontweight='bold', pad=3)

# Adjust layout
plt.subplots_adjust(bottom=0.28, right=0.85)
plt.savefig(os.path.join(PLOTS_OUTPUT_DIR, 'supplementary/russia_wheat_type_production_contributions.png'), 
            dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved plot to: {os.path.join(PLOTS_OUTPUT_DIR, 'supplementary/russia_wheat_type_production_contributions.png')}")