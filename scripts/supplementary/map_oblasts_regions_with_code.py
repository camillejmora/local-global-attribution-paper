import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
import sys
import os
from functools import lru_cache

# Import from folder_settings
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from folder_settings import REGION_MAPPING_PATH
from folder_settings import CUSTOM_REGION_COLORS, PLOTS_OUTPUT_DIR, LEGEND_AXES_STYLE, TITLE_STYLE, MAP_EXTENT

# Set fonts locally to avoid conflicts
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

@lru_cache(maxsize=1)
def get_russia_shapefile_records():
    """Load Russian oblast records from Natural Earth shapefile, excluding Crimea."""
    shpfilename = shpreader.natural_earth(resolution='10m', category='cultural', 
                                          name='admin_1_states_provinces')
    reader = shpreader.Reader(shpfilename)
    
    # Get Russian records, excluding Crimea
    records = []
    for rec in reader.records():
        if rec.attributes.get('admin') == 'Russia':
            name = rec.attributes.get('name')
            # Skip Crimea
            if name and ('Crimea' in name or name == 'Respublika Krym'):
                continue
            records.append(rec)
    
    return records

def load_region_data():
    """Load region mapping data."""
    df_regions = pd.read_csv(REGION_MAPPING_PATH)
    return df_regions

def normalize_oblast_name(name):
    if pd.isna(name):
        return None
    name = str(name).strip()
    # Remove trailing apostrophes
    if name.endswith("'"):
        name = name[:-1]
    return name

def get_cartopy_name_for_oblast(oblast_name, df_regions):
    """Get the cartopy name for an oblast"""
    normalized_input = normalize_oblast_name(oblast_name)
    
    # Try exact match first
    match = df_regions[df_regions['cartopy_name'] == oblast_name]
    if len(match) > 0:
        return match.iloc[0]['cartopy_name']
    
    # Try matching with normalized names (handling apostrophes)
    for _, row in df_regions.iterrows():
        cartopy_name = row['cartopy_name']
        normalized_cartopy = normalize_oblast_name(cartopy_name)
        if normalized_input == normalized_cartopy:
            return cartopy_name
    
    # Special cases: Ulyanovsk vs Ul'yanovsk
    if oblast_name == 'Ulyanovsk':
        match = df_regions[df_regions['cartopy_name'].str.contains('Ulyanovsk|Ul\'yanovsk', na=False, regex=True)]
        if len(match) > 0:
            return match.iloc[0]['cartopy_name']
    
    return None

def build_oblast_to_region_mapping(oblast_list, df_regions):
    """Map oblasts to regions"""
    oblast_to_region = {}
    unmapped = []
    
    for oblast in oblast_list:
        cartopy_name = get_cartopy_name_for_oblast(oblast, df_regions)
        if cartopy_name:
            region_match = df_regions[df_regions['cartopy_name'] == cartopy_name]
            if len(region_match) > 0:
                oblast_to_region[cartopy_name] = region_match.iloc[0]['region']
            else:
                unmapped.append(oblast)
        else:
            unmapped.append(oblast)
    
    if unmapped:
        print(f"Warning: Could not map the following oblasts to cartopy names: {unmapped}")
    
    return oblast_to_region

def create_region_map(ax, df_regions, included_oblasts_set, title, show_left_labels=True):
    """Create the region map with oblast code labels"""
    
    region_colors = CUSTOM_REGION_COLORS
    
    # Create mapping from cartopy_name to region and codes
    oblast_to_region = {}
    oblast_to_code = {}
    for _, row in df_regions.iterrows():
        oblast_to_region[row['cartopy_name']] = row['region']
        oblast_to_code[row['cartopy_name']] = row['region_oblast']
    
    # Set map extent
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
    
    # Add background features
    ax.add_feature(cfeature.OCEAN, facecolor='lightblue', alpha=0.3, zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.7, edgecolor='gray', zorder=2)
    ax.add_feature(cfeature.BORDERS, linewidth=1.5, edgecolor='black', zorder=3)
    
    # Draw each Russian oblast with its region color and store centroids for labels
    centroid_map = {}
    for record in get_russia_shapefile_records():
        name = record.attributes.get('name')
        
        # Determine color based on region
        if name in oblast_to_region:
            region = oblast_to_region[name]
            # Check if region exists in region_colors
            if region in region_colors:
                facecolor = region_colors[region]
            else:
                facecolor = 'lightgray'
            
            # Store centroid for label if code exists
            if name in oblast_to_code:
                centroid = record.geometry.representative_point()
                centroid_map[name] = (centroid.x, centroid.y)
        else:
            facecolor = 'lightgray'  # Oblasts not in data/not included
        
        # Add the oblast geometry
        ax.add_geometries([record.geometry], ccrs.PlateCarree(),
                        facecolor=facecolor, edgecolor='black', linewidth=0.5, zorder=2)
    
    # Add oblast code labels
    for name, code in oblast_to_code.items():
        if name in centroid_map:
            x, y = centroid_map[name]
            ax.text(x, y, code, fontsize=6, ha='center', va='center',
                   transform=ccrs.PlateCarree(), zorder=3,
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='white', 
                            alpha=0.9, edgecolor='none'))
    
    # Add gridlines
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
              linewidth=1, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.left_labels = show_left_labels
    
    # Set title with numeric weight (700 = bold)
    ax.set_title('Oblasts aggregated into federal districts', 
                 fontsize=TITLE_STYLE['font.size'], 
                 weight=TITLE_STYLE['font.weight'], 
                 pad=10)
    
    return region_colors

def main():
    df_regions = load_region_data()
    
    # Create figure
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection=ccrs.PlateCarree())
    
    # Create the region map
    region_colors = create_region_map(ax, df_regions, set(), 
                                     'Federal Districts of Russia for Oblasts included in Analysis', 
                                     show_left_labels=True)
    
    # Create legend elements
    legend_elements = [
        plt.Rectangle((0, 0), 1, 1, facecolor=region_colors[region], 
                     edgecolor='black', linewidth=0.5)
        for region in sorted(region_colors.keys())
    ]
    legend_labels = sorted(region_colors.keys())
    
    fig.subplots_adjust(hspace=0.15, left=0.05, right=0.95, top=0.96, bottom=0.08)
    
    ax.legend(legend_elements, legend_labels,
             loc='upper center', 
             bbox_to_anchor=(0.5, -0.05),
             frameon=False,
             fancybox=False,
             shadow=False,
             ncol=6,
             title='Federal district',
             fontsize=LEGEND_AXES_STYLE['font.size'])
    
    # Save figure
    output_path = os.path.join(PLOTS_OUTPUT_DIR, 'supplementary/map_oblasts_regions_with_code.png')
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved to: {output_path}")
    plt.close()


if __name__ == "__main__":
    main()
