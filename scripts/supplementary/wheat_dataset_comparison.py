import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from folder_settings import (PLOTS_OUTPUT_DIR, EVENT_YEARS, DATA_COMPARISON_PATH, TITLE_STYLE, 
LEGEND_AXES_STYLE)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

def load_cleaned_data(): # This data is not publicly available
    """Load the cleaned dataset with all sources in one file"""
    df = pd.read_excel(DATA_COMPARISON_PATH)
    return df

def plot_comparison(ax, df, suffix, title, ylabel, colors=None):
    """Create time series plot comparing all data sources for a given metric"""
    
    # Default colors for different sources
    if colors is None:
        colors = ['red', 'blue', 'purple', 'orange']
    
    # Find columns with the suffix
    metric_cols = [col for col in df.columns if col.endswith(f'_{suffix}')]
    
    # Different line widths for each dataset
    linewidths = [3, 2, 2, 2]

    # Plot each data source
    for i, col in enumerate(metric_cols):

        source_name = col.replace(f'_{suffix}', '').upper()
        
        # Plot the data
        ax.plot(df['Year'], df[col], color=colors[i % len(colors)], 
                linewidth=linewidths[i % len(linewidths)], label=f'{source_name} data')
    
    # Add event markers
    for year in EVENT_YEARS:
        ax.axvline(x=year, color='red', linestyle='--', alpha=0.5)
    
    ax.set_title(title, fontsize=TITLE_STYLE['font.size'], fontweight=TITLE_STYLE['font.weight'], pad=10)
    ax.set_ylabel(ylabel, fontsize=LEGEND_AXES_STYLE['font.size'])
    ax.grid(True, alpha=0.3)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

def main():
    """Create function to plot the comparison of the wheat dataset"""
    df = load_cleaned_data()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    # Plot configurations
    plot_configs = [
        ('prod', 'a) Wheat Production', 'Production (Million tons)'),
        ('area', 'b) Area Harvested/Sown', 'Harvest Area (Million hectares)'),
        ('yield', 'c) Wheat Yield', 'Yield (tons/hectare)')
    ]
    
    # Create comparison plots
    for i, (suffix, title, ylabel) in enumerate(plot_configs):
        plot_comparison(axes[i], df, suffix, title, ylabel)
    
    # Get handles and labels from the first axis (all axes have the same legend)
    handles, labels = axes[0].get_legend_handles_labels()
    
    # Adjust layout to make room for legend
    plt.subplots_adjust(bottom=0.2)
    
    # Add shared legend at the bottom
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.08), 
               ncol=4, fontsize=LEGEND_AXES_STYLE['font.size'], frameon=False)
    
    plt.savefig(os.path.join(PLOTS_OUTPUT_DIR, 'supplementary/wheat_dataset_comparison.png'), dpi=300, bbox_inches='tight')
    plt.show()

main()