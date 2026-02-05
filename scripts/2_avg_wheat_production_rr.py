import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.colors as mcolors
from matplotlib.ticker import FormatStrFormatter
from matplotlib.lines import Line2D
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
import os
from functools import lru_cache

from folder_settings import (PLOTS_OUTPUT_DIR, DATA_OUTPUT_DIR, WINWHT_PROD_DATA_PATH, SPRWHT_PROD_DATA_PATH, 
RR_DATA_PATH, REGION_MAPPING_PATH, LEGEND_AXES_STYLE, TITLE_STYLE, YELLOW_CMAP, MAP_EXTENT)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

# Constants
RR_THRESHOLDS = [(1, 50), (2, 100), (3, 200)]

def load_data():
    """Load all required data."""
    win_df = pd.read_csv(WINWHT_PROD_DATA_PATH)
    spr_df = pd.read_csv(SPRWHT_PROD_DATA_PATH)
    df_regions = pd.read_csv(REGION_MAPPING_PATH)
    
    # Transform RR data: extract oblast name and pivot to wide format
    rr_raw = pd.read_csv(RR_DATA_PATH)
    rr_raw['Oblast'] = rr_raw['region'].str.split('_').str[0]
    
    # Create separate dataframes for best estimate and 5th percentile
    rr_best = (rr_raw[rr_raw['crop'].isin(['winterwheat', 'springwheat'])]
               .pivot_table(index='Oblast', columns='crop', values='RR_best_estimate', aggfunc='first')
               .rename(columns={'winterwheat': 'WinWht_RR', 'springwheat': 'SprWht_RR'})
               .reset_index())
    
    rr_5th = (rr_raw[rr_raw['crop'].isin(['winterwheat', 'springwheat'])]
              .pivot_table(index='Oblast', columns='crop', values='RR_5th_percentile', aggfunc='first')
              .rename(columns={'winterwheat': 'WinWht_RR_5th', 'springwheat': 'SprWht_RR_5th'})
              .reset_index())
    
    # Merge both dataframes
    rr_df = pd.merge(rr_best, rr_5th, on='Oblast', how='outer')
    
    return win_df, spr_df, rr_df, df_regions


def calculate_2010_production(df):
    """Calculate 2010 production and percentage contributions."""
    prod_2010 = df['2010']
    pct_contrib = (prod_2010 / prod_2010.sum()) * 100
    
    return df[['Oblast']].assign(
        Production_2010=prod_2010,
        Percent_Contribution=pct_contrib
    )


def merge_results(win_df, spr_df, df_regions):
    """Merge winter and spring 2010 results with total production contributions and region info.
    
    Args:
        win_df: Winter wheat dataframe with 2010 production data
        spr_df: Spring wheat dataframe with 2010 production data
        df_regions: Region information dataframe
    """
    merged = pd.merge(win_df, spr_df, on='Oblast', how='outer', 
                      suffixes=('_Winter', '_Spring'))
    
    # Calculate contributions to total production
    win_prod = merged['Production_2010_Winter'].fillna(0)
    spr_prod = merged['Production_2010_Spring'].fillna(0)
    total_prod = win_prod.sum() + spr_prod.sum()
    
    region_lookup = df_regions.set_index('cartopy_name')['region'].to_dict()
    
    return merged.assign(
        Region=merged['Oblast'].map(region_lookup),
        Winter_Production_2010=merged['Production_2010_Winter'],
        Winter_Pct_of_Winter_Total_2010=merged['Percent_Contribution_Winter'],
        Winter_Pct_of_Total_Production_2010=(win_prod / total_prod * 100),
        Spring_Production_2010=merged['Production_2010_Spring'],
        Spring_Pct_of_Spring_Total_2010=merged['Percent_Contribution_Spring'],
        Spring_Pct_of_Total_Production_2010=(spr_prod / total_prod * 100)
    )[[
        'Oblast', 'Region',
        'Winter_Production_2010', 'Winter_Pct_of_Winter_Total_2010', 'Winter_Pct_of_Total_Production_2010',
        'Spring_Production_2010', 'Spring_Pct_of_Spring_Total_2010', 'Spring_Pct_of_Total_Production_2010'
    ]]


@lru_cache(maxsize=1)
def get_russia_shapefile_records():
    """Get Russia's shapefile records."""
    shpfilename = shpreader.natural_earth(resolution='10m', category='cultural', 
                                          name='admin_1_states_provinces')
    reader = shpreader.Reader(shpfilename)
    return [rec for rec in reader.records() if rec.attributes.get('admin') == 'Russia']


def build_oblast_geometry_lookup():
    """Build lookup dict: cartopy_name -> (lon, lat) representative point."""
    return {
        rec.attributes.get('name'): (rec.geometry.representative_point().x, 
                                     rec.geometry.representative_point().y)
        for rec in get_russia_shapefile_records()
    }


def get_cartopy_name(oblast_name, df_regions):
    """Get cartopy name for an oblast."""
    match = df_regions[df_regions['cartopy_name'] == oblast_name]
    return match['cartopy_name'].iloc[0] if len(match) > 0 else None


def create_mappings(df_contrib, df_regions, rr_df):
    """Create mappings from oblast names to 2010 production contributions only including oblasts with RR values"""
    winter_rr = set(rr_df.loc[rr_df['WinWht_RR'].notna(), 'Oblast'])
    spring_rr = set(rr_df.loc[rr_df['SprWht_RR'].notna(), 'Oblast'])
    
    # Create mappings using dictionary comprehension
    winter_mapping = {
        get_cartopy_name(row['Oblast'], df_regions): row['Winter_Pct_of_Total_Production_2010']
        for _, row in df_contrib.iterrows()
        if row['Oblast'] in winter_rr and get_cartopy_name(row['Oblast'], df_regions)
    }
    spring_mapping = {
        get_cartopy_name(row['Oblast'], df_regions): row['Spring_Pct_of_Total_Production_2010']
        for _, row in df_contrib.iterrows()
        if row['Oblast'] in spring_rr and get_cartopy_name(row['Oblast'], df_regions)
    }
    
    return winter_mapping, spring_mapping


def rr_to_size(rr_value):
    """Map RR values to marker sizes based on thresholds."""
    if pd.isna(rr_value):
        return None
    for i, (threshold, size) in enumerate(RR_THRESHOLDS):
        if rr_value < threshold:
            return None if i == 0 else RR_THRESHOLDS[i-1][1]
    return RR_THRESHOLDS[-1][1]  # Return largest size for values above highest threshold


def add_rr_dots(ax, rr_column, rr_df, df_regions, name_to_xy):
    """Add RR indicator dots to a map axis.
    Magenta dots: RR_best_estimate > 1 AND RR_5th_percentile > 1
    Cyan dots: Values that fail the above requirements
    """
    # Determine the 5th percentile column name
    rr_5th_column = rr_column.replace('_RR', '_RR_5th')
    
    # Smallest marker size for cyan dots
    smallest_size = RR_THRESHOLDS[0][1]  # 50
    
    magenta_coords = []
    cyan_coords = []
    
    for _, row in rr_df.iterrows():
        cartopy_name = get_cartopy_name(row['Oblast'], df_regions)
        if cartopy_name and cartopy_name in name_to_xy:
            rr_best = row[rr_column]
            rr_5th = row[rr_5th_column] if rr_5th_column in row else None
            
            x, y = name_to_xy[cartopy_name]
            
            # Check if both conditions are met
            if (pd.notna(rr_best) and pd.notna(rr_5th) and 
                rr_best > 1 and rr_5th > 1):
                # Both conditions met - add magenta dot
                size = rr_to_size(rr_best)
                if size:
                    magenta_coords.append((x, y, size))
    
    # Plot magenta dots (meeting both requirements)
    if magenta_coords:
        xs, ys, sizes = zip(*magenta_coords)
        ax.scatter(xs, ys, s=sizes, facecolors='magenta', alpha=0.5,
                  edgecolors='black', linewidths=1.2, 
                  transform=ccrs.PlateCarree(), zorder=10)

def plot_map_panel(ax, mapping, df_regions, cmap, norm, title, show_left_labels=True):
    """Plot a single map panel with choropleth and borders."""
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
    
    # Add ocean/sea background in light blue
    ax.add_feature(cfeature.OCEAN, facecolor='lightblue', alpha=0.5, zorder=0)
    
    # Add all land areas in light grey (for non-Russia countries)
    ax.add_feature(cfeature.LAND, facecolor='lightgrey', alpha=0.3, zorder=1)
    
    # Add borders and coastlines
    ax.add_feature(cfeature.BORDERS, linewidth=1.5, edgecolor='black', zorder=4)
    ax.add_feature(cfeature.COASTLINE, linewidth=1, edgecolor='black', zorder=4)
    
    # Add gridlines with specific locations
    lat_locs = np.arange(25, 65, 10) 
    lon_locs = np.arange(30, 90, 10) 
    
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', 
                      alpha=0.5, linestyle='--', zorder=5,
                      xlocs=lon_locs, ylocs=lat_locs)
    gl.top_labels = False
    gl.right_labels = False
    gl.left_labels = show_left_labels  # Only show left labels on leftmost column
    
    # Use cached shapefile records
    for record in get_russia_shapefile_records():
        name = record.attributes.get('name')
        
        # Skip Crimea
        if name and ('Crimea' in name or name == 'Respublika Krym'):
            continue
        
        # Determine color: grey by default, or data color if available
        facecolor = 'lightgrey'
        if name in mapping and pd.notna(mapping[name]):
            facecolor = cmap(norm(mapping[name]))
        
        ax.add_geometries([record.geometry], ccrs.PlateCarree(),
                         facecolor=facecolor, edgecolor='black', linewidth=0.5, zorder=2)
    
    ax.set_title(title, fontsize=TITLE_STYLE['font.size'], weight=TITLE_STYLE['font.weight'])


def create_rr_legend():
    return [
        Line2D([0], [0], marker='o', color='none', label=f'≥{t1}',
               markerfacecolor='magenta', alpha=0.5, 
               markersize=np.sqrt(size))  # Convert scatter area to markersize
        for i, ((t1, size), (t2, _)) in enumerate(zip(RR_THRESHOLDS, RR_THRESHOLDS[1:] + [(None, None)]))
    ]


def create_plot(df_contrib, df_regions, rr_df, output_path):
    """Create the complete figure with both map panels for 2010 data."""
    winter_mapping, spring_mapping = create_mappings(df_contrib, df_regions, rr_df)
    name_to_xy = build_oblast_geometry_lookup()
    
    # Get combined min/max
    all_values = [v for v in (*winter_mapping.values(), *spring_mapping.values()) if pd.notna(v)]
    vmin, vmax = min(all_values), max(all_values)
    
    # Define discrete bins
    bins = np.array([0, 0.5, 1, 5, 10, 15])
    # Only add vmin if it's less than the smallest bin (values above max bin will extend)
    if vmin < bins[0]:
        bins = np.concatenate([[vmin], bins])
    
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), 
                             subplot_kw={'projection': ccrs.PlateCarree()})
    
    cmap = YELLOW_CMAP
    norm = mcolors.BoundaryNorm(bins, cmap.N, extend='max')

    # Plot both panels
    titles = ['a) Winter wheat risk ratios (RR)', 
              'b) Spring wheat risk ratios (RR)']
    mappings = [winter_mapping, spring_mapping]
    rr_cols = ['WinWht_RR', 'SprWht_RR']
    show_left = [True, True]  # Show left labels on both panels
    
    for ax, mapping, title, rr_col, left_labels in zip(axes, mappings, titles, rr_cols, show_left):
        plot_map_panel(ax, mapping, df_regions, cmap, norm, title, left_labels)
        add_rr_dots(ax, rr_col, rr_df, df_regions, name_to_xy)
        ax.legend(handles=create_rr_legend(), title='RR', 
                 loc='lower right', frameon=True, facecolor='white', 
                 framealpha=1.0,
                 fontsize=LEGEND_AXES_STYLE['font.size'],
                 title_fontsize=LEGEND_AXES_STYLE['font.size'])
    
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    fig.subplots_adjust(hspace=0.2, left=0.05, right=0.95, top=0.96, bottom=0.12)
    cbar = fig.colorbar(sm, ax=axes, orientation='horizontal', shrink=0.6, aspect=40, pad=0.05, 
                        boundaries=bins, ticks=bins, extend='max', extendfrac=0.05)
    
    cbar.set_label('2010 Production Contribution (%)', rotation=0, labelpad=10, fontsize=LEGEND_AXES_STYLE['font.size'])
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Figure saved to: {output_path}")


def verify_percentages(df):
    """Verify that 2010 percentages sum to 100%."""
    total_sum = (df['Winter_Pct_of_Total_Production_2010'].fillna(0).sum() + 
                 df['Spring_Pct_of_Total_Production_2010'].fillna(0).sum())
    status = "Is 100pc" if abs(100 - total_sum) < 0.01 else "Needs checking - not 100pc"
    print(f"Percentage verification (2010): {status} (sum = {total_sum:.2f}%)")

def main():
    """Main execution function."""
    # Load data
    win_df, spr_df, rr_df, df_regions = load_data()
    
    # Calculate 2010 results
    print("Calculating 2010 production contributions...")
    win_result_2010 = calculate_2010_production(win_df)
    spr_result_2010 = calculate_2010_production(spr_df)
    results_2010 = merge_results(win_result_2010, spr_result_2010, df_regions)
    
    # Create plot
    print("\nCreating 2010 plot...")
    output_path = os.path.join(PLOTS_OUTPUT_DIR, '2_2010_wheat_production_rr.png')
    create_plot(results_2010, df_regions, rr_df, output_path)

if __name__ == "__main__":
    main()