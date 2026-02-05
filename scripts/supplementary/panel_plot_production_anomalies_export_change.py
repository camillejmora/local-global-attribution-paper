import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats
import os
import sys

# Import from folder_settings
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from folder_settings import (WINWHT_PROD_DATA_PATH, SPRWHT_PROD_DATA_PATH, REGION_MAPPING_PATH, 
USDA_PSD_PATH, FAOSTAT_PATH, PLOTS_OUTPUT_DIR, LEGEND_AXES_STYLE, TITLE_STYLE, 
CUSTOM_REGION_COLORS, EVENT_YEARS, EVENT_COLORS, EVENT_LINESTYLE)

# Matplotlib styling
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"] # this font matches what is available on NCI

COUNTRY_REPLACEMENTS = {
    'United Kingdom of Great Britain and Northern Ireland': 'United Kingdom',
    'United States of America': 'United States',
    'Russian Federation': 'Russia',
}

START_YEAR = 2000
END_YEAR = 2018

def add_event_lines(ax):
    for year, color in zip(EVENT_YEARS, EVENT_COLORS):
        ax.axvline(x=year, color=color, linestyle=EVENT_LINESTYLE, label='_nolegend_')

def calculate_anomalies(data, years):
    slope, intercept = np.polyfit(years, data, 1)
    trend_line = slope * years + intercept
    anomalies = ((data - trend_line) / trend_line) * 100
    return anomalies

def load_oblast_region_mapping():
    """Load the mapping from oblast to federal region."""
    mapping_df = pd.read_csv(REGION_MAPPING_PATH)
    # Create dictionary: {oblast_name: region_name}
    oblast_to_region = dict(zip(mapping_df['cartopy_name'], mapping_df['region']))
    return oblast_to_region

def load_production_data(start_year=None, end_year=None):
    # Load winter and spring wheat CSV files
    winter_df = pd.read_csv(WINWHT_PROD_DATA_PATH)
    spring_df = pd.read_csv(SPRWHT_PROD_DATA_PATH)
    
    # Drop the Wheat_type column if it exists
    winter_df = winter_df.drop(columns=['Wheat_type'], errors='ignore')
    spring_df = spring_df.drop(columns=['Wheat_type'], errors='ignore')
    
    # Set Oblast as index
    winter_df = winter_df.set_index('Oblast')
    spring_df = spring_df.set_index('Oblast')
    
    # Transpose so years are rows and oblasts are columns
    winter_df = winter_df.T
    spring_df = spring_df.T
    
    # Fill NaN with 0 (where oblasts exist for one wheat type but not the other)
    winter_df = winter_df.fillna(0)
    spring_df = spring_df.fillna(0)
    
    # Calculate total production (winter + spring) for each oblast
    total_df = winter_df.add(spring_df, fill_value=0)
    
    # Load oblast-region mapping
    oblast_to_region = load_oblast_region_mapping()
    
    # Calculate regional totals
    region_totals = {}
    oblasts_mapped = 0
    oblasts_not_mapped = []
    
    for oblast in total_df.columns:
        if oblast in oblast_to_region:
            region = oblast_to_region[oblast]
            if region not in region_totals:
                region_totals[region] = total_df[oblast].copy()
            else:
                region_totals[region] += total_df[oblast]
            oblasts_mapped += 1
        else:
            oblasts_not_mapped.append(oblast)
    
    # Debug output
    print(f"\n--- Regional Mapping Debug ---")
    print(f"Oblasts mapped: {oblasts_mapped}")
    print(f"Oblasts not mapped: {oblasts_not_mapped}")
    print(f"Regions created: {list(region_totals.keys())}")
    
    # Create dataframe for regional totals
    region_df = pd.DataFrame(region_totals)
    
    # Add prefix to all column names
    winter_df.columns = ['WinWht - ' + col for col in winter_df.columns]
    spring_df.columns = ['SprWht - ' + col for col in spring_df.columns]
    total_df.columns = ['Total - ' + col for col in total_df.columns]
    region_df.columns = ['Region - ' + col for col in region_df.columns]
    
    # Combine all dataframes
    df = pd.concat([winter_df, spring_df, total_df, region_df], axis=1)
    
    # Convert index (years) to integer column
    df.index = df.index.astype(int)
    df = df.reset_index().rename(columns={'index': 'Year'})
    
    # Filter by year range
    if start_year is not None:
        df = df[df['Year'] >= start_year]
    if end_year is not None:
        df = df[df['Year'] <= end_year]
    
    return df.reset_index(drop=True)

def get_unique_regions(df):
    regions = []
    for col in df.columns:
        if ' - ' in col:
            region = col.split(' - ')[1]
            if region not in regions:
                regions.append(region)
    return sorted(regions)

def load_export_data(source='usda'):
    if source == 'usda':
        df = pd.read_excel(USDA_PSD_PATH, sheet_name='wheat')
        exports = df[df['Attribute_Description'] == 'Exports'].copy()
        exports_filtered = exports[exports['Market_Year'].isin([2009, 2010])]
        
        exports_pivot = exports_filtered.pivot_table(
            index='Country_Name', columns='Market_Year', values='Value', aggfunc='sum'
        ).reset_index()
        exports_pivot.columns = ['Country', '2009', '2010']
        
        # USDA values are in 1000 MT
        exports_pivot['2009'] = exports_pivot['2009'] * 1000
        exports_pivot['2010'] = exports_pivot['2010'] * 1000
        year_labels = ('2009/10', '2010/11')
        
    elif source == 'faostat':
        df = pd.read_csv(FAOSTAT_PATH)
        exports = df[df['Element'] == 'Export quantity'].copy()
        exports_filtered = exports[exports['Year'].isin([2009, 2010])]
        
        exports_pivot = exports_filtered.pivot_table(
            index='Area', columns='Year', values='Value', aggfunc='sum'
        ).reset_index()
        exports_pivot.columns = ['Country', '2009', '2010']
        year_labels = ('2009', '2010')
    
    else:
        raise ValueError(f"Unknown source: {source}. Use 'usda' or 'faostat'.")
    
    exports_pivot = exports_pivot.fillna(0)
    
    # Calculate totals and percentages
    total_2009 = exports_pivot['2009'].sum()
    total_2010 = exports_pivot['2010'].sum()
    
    # Get top 10 by 2009 exports
    top_10 = exports_pivot.nlargest(10, '2009').copy()
    top_10['Country'] = top_10['Country'].replace(COUNTRY_REPLACEMENTS)
    top_10['2009_pct'] = (top_10['2009'] / total_2009) * 100
    top_10['2010_pct'] = (top_10['2010'] / total_2010) * 100
    
    totals = {'2009': total_2009, '2010': total_2010}
    
    return top_10, totals, year_labels

def plot_production_anomalies(ax, df):
    years = df['Year'].values
    
    # Calculate All Russia total (sum of all regions)
    all_russia_production = pd.Series(0, index=df.index)
    for region in CUSTOM_REGION_COLORS.keys():
        region_col = f'Region - {region}'
        if region_col in df.columns:
            all_russia_production += df[region_col].fillna(0)
    
    # Plot federal regions first
    for region in CUSTOM_REGION_COLORS.keys():
        region_col = f'Region - {region}'
        
        if region_col in df.columns:
            region_production = df[region_col].fillna(0)
            anomalies = calculate_anomalies(region_production.values, years)
            anomaly_2010 = anomalies[years == 2010][0]
            ax.plot(years, anomalies, 
                   label=f'{region} ({anomaly_2010:+.1f}%)', 
                   color=CUSTOM_REGION_COLORS[region], linewidth=2, zorder=1)
    
    # Plot All Russia on top
    all_russia_anomalies = calculate_anomalies(all_russia_production.values, years)
    anomaly_2010_russia = all_russia_anomalies[years == 2010][0]
    ax.plot(years, all_russia_anomalies, 
           label=f'All Russia ({anomaly_2010_russia:+.1f}%)', 
           color='black', linewidth=2.5, alpha=0.9, zorder=3)
    
    # Check diagnostics
    print(f"\n--- Production Anomaly Diagnostics ---")
    print(f"All Russia production range: {all_russia_production.min():.1f} - {all_russia_production.max():.1f}")
    print(f"All Russia anomaly range: {all_russia_anomalies.min():.1f}% - {all_russia_anomalies.max():.1f}%")
    print(f"2010 All Russia anomaly: {all_russia_anomalies[years == 2010][0]:.1f}%")
    
    # Styling
    ax.set_title('Russian regional wheat production anomalies', fontsize=TITLE_STYLE['font.size'], fontweight=TITLE_STYLE['font.weight'])
    ax.set_xlabel('Year', fontsize=LEGEND_AXES_STYLE['font.size'])
    ax.set_ylabel('Anomaly (%)', fontsize=LEGEND_AXES_STYLE['font.size'])
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    add_event_lines(ax)
    
    # Add legend with 2010 anomaly values
    ax.legend(loc='upper center', 
              bbox_to_anchor=(0.5, -0.25),  # Position below the plot
              ncol=3,
              fontsize=8, 
              title='2010 Anomaly',
              title_fontsize=8,
              frameon=True)

    
    # Set x-axis to even years
    min_year, max_year = int(years.min()), int(years.max())
    first_even = min_year if min_year % 2 == 0 else min_year + 1
    ax.set_xticks(np.arange(first_even, max_year + 1, 2))
    
    # Rotate x-axis labels and ensure consistent size
    ax.tick_params(axis='both', labelsize=LEGEND_AXES_STYLE['font.size'])
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

def plot_export_comparison(ax, top_10, year_labels, title_suffix=''):
    x = np.arange(len(top_10))
    bar_width = 0.35
    
    ax.bar(x - bar_width/2, top_10['2009_pct'], bar_width, 
           label=year_labels[0], color='grey')
    ax.bar(x + bar_width/2, top_10['2010_pct'], bar_width, 
           label=year_labels[1], color='black')
    
    # Styling
    title = f'Top 10 wheat exporting regions'
    ax.set_title(title, fontsize=TITLE_STYLE['font.size'], fontweight=TITLE_STYLE['font.weight'])
    ax.set_xlabel('Region', fontsize=LEGEND_AXES_STYLE['font.size'])
    ax.set_ylabel('Export Share (%)', fontsize=LEGEND_AXES_STYLE['font.size'])
    ax.set_xticks(x)
    ax.set_xticklabels(top_10['Country'], rotation=45, ha='right', 
                       fontsize=LEGEND_AXES_STYLE['font.size'])
    
    # Ensure tick labels match axis label size
    ax.tick_params(axis='both', labelsize=LEGEND_AXES_STYLE['font.size'])
    
    ax.legend(title='Marketing Year', fontsize=LEGEND_AXES_STYLE['font.size'], 
              title_fontsize=LEGEND_AXES_STYLE['font.size'])
    ax.yaxis.grid(True, linestyle='--', alpha=0.7)
    ax.set_axisbelow(True)

# --- Load Data: USDA export data marketing year ---
production_df = load_production_data(start_year=START_YEAR, end_year=END_YEAR)
top_10, totals, year_labels = load_export_data(source='usda')

# --- Print Summary ---
print(f"Production data: {production_df['Year'].min()} - {production_df['Year'].max()}")
print(f"Federal regions included: {list(CUSTOM_REGION_COLORS.keys())}")
print(f"\nTotal global wheat exports:")
print(f"  {year_labels[0]}: {totals['2009'] / 1e6:.1f} Mt")
print(f"  {year_labels[1]}: {totals['2010'] / 1e6:.1f} Mt")
print(f"\nTop 10 Exporters:")
print(top_10[['Country', '2009_pct', '2010_pct']].to_string(index=False))

# --- Create Figure ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

# Left panel: Production anomalies
plot_production_anomalies(ax1, production_df)

# Right panel: Export comparison
plot_export_comparison(ax2, top_10, year_labels, title_suffix='Marketing Year')

# --- Save and Show ---
plt.tight_layout()
output_path = os.path.join(PLOTS_OUTPUT_DIR, 'supplementary/panel_plot_production_anomalies_exports_2010.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"\nSaved: {output_path}")
plt.show()