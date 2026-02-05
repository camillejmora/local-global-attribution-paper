import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
import os
import sys
from functools import lru_cache

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from folder_settings import (PLOTS_OUTPUT_DIR, COMPHREHENSIVE_PROD_CONTRIBUTION_PATH, 
LEGEND_AXES_STYLE, TITLE_STYLE, YIELD_MODEL_PATH, REGION_MAPPING_PATH)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

# Constants
MAP_EXTENT = [30, 90, 40, 63]
TOP_N_PRODUCERS = 5

@lru_cache(maxsize=1)
def get_russia_shapefile_records():
    """Cache Russia shapefile records to avoid repeated reads."""
    shpfilename = shpreader.natural_earth(resolution='10m', category='cultural', 
                                          name='admin_1_states_provinces')
    reader = shpreader.Reader(shpfilename)
    return [rec for rec in reader.records() if rec.attributes.get('admin') == 'Russia']


def load_data():
    """Load yield model performance data and regions."""
    spring_data = pd.read_excel(YIELD_MODEL_PATH, sheet_name='spring_wheat')
    winter_data = pd.read_excel(YIELD_MODEL_PATH, sheet_name='winter_wheat')
    prod_contrib = pd.read_csv(COMPHREHENSIVE_PROD_CONTRIBUTION_PATH)
    df_regions = pd.read_csv(REGION_MAPPING_PATH)
    
    return spring_data, winter_data, prod_contrib, df_regions

def get_cartopy_name(oblast_name, df_regions):
    """Get cartopy name for an oblast."""
    match = df_regions[df_regions['cartopy_name'] == oblast_name]
    return match.iloc[0]['cartopy_name'] if len(match) > 0 else None


def get_top_producers(prod_data, df_regions, n=TOP_N_PRODUCERS):
    """Get top N producing oblasts for winter and spring wheat as cartopy names."""
    winter = set(prod_data.dropna(subset=['Winter_Pct_of_Total_Production_Avg'])
                 .nlargest(n, 'Winter_Pct_of_Total_Production_Avg')['Oblast'])
    spring = set(prod_data.dropna(subset=['Spring_Pct_of_Total_Production_Avg'])
                 .nlargest(n, 'Spring_Pct_of_Total_Production_Avg')['Oblast'])
    
    # Convert to cartopy names
    winter_cartopy = {get_cartopy_name(ob, df_regions) for ob in winter if get_cartopy_name(ob, df_regions)}
    spring_cartopy = {get_cartopy_name(ob, df_regions) for ob in spring if get_cartopy_name(ob, df_regions)}
    
    return winter_cartopy, spring_cartopy

def create_r2_map(ax, model_data, df_regions, season_name, value_column='R2', 
                  norm=None, cmap=None, high_prod_oblasts=None, show_left_labels=True):
    """Create a single R² map panel."""
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
    
    # Add ocean/sea background in light blue
    ax.add_feature(cfeature.OCEAN, facecolor='lightblue', alpha=0.5, zorder=0)
    
    # Add all land areas in light grey (for non-Russia countries)
    ax.add_feature(cfeature.LAND, facecolor='lightgrey', alpha=0.3, zorder=1)
    
    # Add borders and coastlines
    ax.add_feature(cfeature.BORDERS, linewidth=1.5, edgecolor='black', zorder=4)
    ax.add_feature(cfeature.COASTLINE, linewidth=1, edgecolor='black', zorder=4)
    
    # Add gridlines with specific locations for consistency
    lat_locs = np.arange(25, 65, 10)  # Latitude lines every 5 degrees
    lon_locs = np.arange(30, 90, 10)  # Longitude lines every 10 degrees
    
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', 
                      alpha=0.5, linestyle='--', zorder=5,
                      xlocs=lon_locs, ylocs=lat_locs)
    gl.top_labels = False
    gl.right_labels = False
    gl.left_labels = show_left_labels  # Only show left labels on leftmost column
    
    # Create mappings from model data to cartopy names
    value_map, code_map = {}, {}
    unmapped_oblasts = []
    for _, row in model_data.iterrows():
        cartopy_name = get_cartopy_name(row['Oblast'], df_regions)
        if cartopy_name:
            value_map[cartopy_name] = row[value_column]
            code_map[cartopy_name] = row['Plot_label'] # Shows the the region and which oblast matches to it
        else:
            unmapped_oblasts.append(row['Oblast'])
    
    # Debug: print unmapped oblasts
    if unmapped_oblasts:
        print(f"\n{season_name} - Oblasts not mapped to cartopy names:")
        for oblast in unmapped_oblasts:
            print(f"  - {oblast}")
    
    # Set colormap defaults
    if cmap is None:
        cmap = plt.cm.Blues
    if norm is None:
        values = [v for v in value_map.values() if pd.notna(v)]
        if values:
            norm = plt.cm.colors.Normalize(vmin=min(values), vmax=max(values))
    
    # Draw map with cached shapefile records
    centroid_map = {}
    for record in get_russia_shapefile_records():
        name = record.attributes.get('name')
        
        # Skip Crimea
        if name and ('Crimea' in name or name == 'Respublika Krym'):
            continue
        
        facecolor = 'lightgrey'
        edgecolor, linewidth = 'black', 0.5
        zorder = 2
        hatch = None
        
        if name in value_map:
            if pd.notna(value_map[name]):
                # Has valid R2 value - color it
                facecolor = cmap(norm(value_map[name]))
                if high_prod_oblasts and name in high_prod_oblasts:
                    edgecolor, linewidth = '#f5c71a', 1.5
                    zorder = 6  # Draw yellow outlines on top of borders/coastlines
                
                # Store centroid for label
                centroid = record.geometry.representative_point()
                centroid_map[name] = (centroid.x, centroid.y)
            else:
                # Has entry but no R2 value (NaN) - add hatching to show no model
                facecolor = 'white'
                hatch = '////////'
        
        ax.add_geometries([record.geometry], ccrs.PlateCarree(),
                         facecolor=facecolor, edgecolor=edgecolor, linewidth=linewidth, 
                         hatch=hatch, zorder=zorder)
    
    # Add oblast code labels
    for name, code in code_map.items():
        if high_prod_oblasts and name in centroid_map:
            x, y = centroid_map[name]
            ax.text(x, y, code, fontsize=6, ha='center', va='center', weight='bold',
                   transform=ccrs.PlateCarree(), zorder=7,
                   bbox=dict(boxstyle='round,pad=0.1', facecolor='white', 
                            alpha=0.7, edgecolor='none'))

def get_combined_values(winter_data, spring_data, column):
    values = pd.concat([winter_data[column], spring_data[column]])
    return values.dropna().tolist()


def create_yield_model_maps():
    """Create the yield model performance maps"""
    spring_data, winter_data, prod_data, df_regions = load_data()
    winter_top, spring_top = get_top_producers(prod_data, df_regions)
    
    print(f"Top {TOP_N_PRODUCERS} winter producers: {winter_top}")
    print(f"Top {TOP_N_PRODUCERS} spring producers: {spring_top}")
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(16, 6),
                             subplot_kw={'projection': ccrs.PlateCarree()})
    
    # Calculate shared normalization
    calib_values = get_combined_values(winter_data, spring_data, 'R2')
    valid_values = get_combined_values(winter_data, spring_data, 'R2_vali')
    
    # Create discrete bins for calibration
    calib_bins = [0, 0.2, 0.4, 0.6, 0.8]
    calib_norm = plt.cm.colors.BoundaryNorm(calib_bins, plt.cm.Purples.N, extend='max') if calib_values else None

    # Create discrete bins for validation
    valid_bins = [0, 0.2, 0.4, 0.6, 0.8]
    valid_norm = plt.cm.colors.BoundaryNorm(valid_bins, plt.cm.Purples.N, extend='both') if valid_values else None
    
    # Color maps
    calib_cmap = plt.cm.Purples
    valid_cmap = plt.cm.Purples
    
    # Create all four maps
    map_params = [
        (axes[0, 0], winter_data, 'Winter', 'R2', calib_norm, calib_cmap, winter_top, True),   # Left column
        (axes[0, 1], spring_data, 'Spring', 'R2', calib_norm, calib_cmap, spring_top, False),  # Right column
        (axes[1, 0], winter_data, 'Winter', 'R2_vali', valid_norm, valid_cmap, winter_top, True),   # Left column
        (axes[1, 1], spring_data, 'Spring', 'R2_vali', valid_norm, valid_cmap, spring_top, False),  # Right column
    ]
    
    for ax, data, season, col, norm, cmap, top_prod, show_left in map_params:
        create_r2_map(ax, data, df_regions, season, col, norm, cmap, top_prod, show_left)
    
    # Add titles to top row
    axes[0, 0].set_title('Winter Wheat Model Performance', fontsize=TITLE_STYLE['font.size'], fontweight='bold')
    axes[0, 1].set_title('Spring Wheat Model Performance', fontsize=TITLE_STYLE['font.size'], fontweight='bold')
    
    # Add colorbars
    fig.subplots_adjust(wspace=0.05, hspace=0.12)
    
    if calib_norm:
        sm = plt.cm.ScalarMappable(cmap=calib_cmap, norm=calib_norm)
        cbar = fig.colorbar(sm, ax=axes[0, :], shrink=0.8, aspect=20, pad=0.02, 
                           extend='max', extendfrac=0.1)
        cbar.set_label('R² (complete model)', rotation=90, labelpad=10, fontsize=LEGEND_AXES_STYLE['font.size'])
        cbar.set_ticks([0, 0.2, 0.4, 0.6, 0.8])
    
    if valid_norm:
        sm = plt.cm.ScalarMappable(cmap=valid_cmap, norm=valid_norm)
        cbar = fig.colorbar(sm, ax=axes[1, :], shrink=0.8, aspect=20, pad=0.02,
                           extend='both', extendfrac=0.1)
        cbar.set_label('OOS R² (out-of-sample)', rotation=90, labelpad=10, fontsize=LEGEND_AXES_STYLE['font.size'])
        cbar.set_ticks([0, 0.2, 0.4, 0.6, 0.8])
    
    output_path = os.path.join(PLOTS_OUTPUT_DIR, 'supplementary/yield_model_r2_maps_purples.png')
    fig.savefig(output_path, dpi=600, bbox_inches='tight')
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    create_yield_model_maps()