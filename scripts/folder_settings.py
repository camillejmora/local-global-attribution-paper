import os
from matplotlib.colors import LinearSegmentedColormap

## ------------------------------------------------------------
## Project folders
## ------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

## ------------------------------------------------------------
## Data folders
## ------------------------------------------------------------
DATA_DIR = os.path.join(PROJECT_DIR, 'data')
ATTRIBUTION_DATA_DIR = os.path.join(DATA_DIR, 'attribution')
YIELD_MODEL_DATA_DIR = os.path.join(DATA_DIR, 'yield_model')
AGRIMATE_DATA_DIR = os.path.join(DATA_DIR, 'agrimate')
OTHER_DATA_DIR = os.path.join(DATA_DIR, 'other')

# Yield model results data
YIELD_MODEL_PATH = os.path.join(YIELD_MODEL_DATA_DIR, 'yield-model-performance-results.xlsx')

# Attribution results data
WINWHT_PROD_DATA_PATH = os.path.join(ATTRIBUTION_DATA_DIR, 'Rosstat_WinWhtProd.csv')
SPRWHT_PROD_DATA_PATH = os.path.join(ATTRIBUTION_DATA_DIR, 'Rosstat_SprWhtProd.csv')
RR_DATA_PATH = os.path.join(ATTRIBUTION_DATA_DIR, 'RR_by_oblast_2010_all_crops.csv')
TOTAL_FAC_CF_PATH = os.path.join(ATTRIBUTION_DATA_DIR, 'production_outputdata_combinedwheat_tpspecial2000-2020_trendAndAreaAsSpecialYr2010.pkl')
SPRING_FAC_CF_PATH = os.path.join(ATTRIBUTION_DATA_DIR, 'springwheat_production_outputdata_tpspecial2000-2020_trendAndAreaAsSpecialYr.pkl')  
WINTER_FAC_CF_PATH = os.path.join(ATTRIBUTION_DATA_DIR, 'winterwheat_production_outputdata_tpspecial2000-2020_trendAndAreaAsSpecialYr.pkl')  

# Other data paths
DATA_COMPARISON_PATH = os.path.join(OTHER_DATA_DIR, 'data_comparison_clean.xlsx')
REGION_MAPPING_PATH = os.path.join(OTHER_DATA_DIR, 'oblast_region_mapping.csv')
USDA_PSD_PATH = os.path.join(OTHER_DATA_DIR, 'psd_grains_pulses.xlsx')
FAOSTAT_PATH = os.path.join(OTHER_DATA_DIR, 'all-trade-data_FAOSTAT.csv') 

# Agrimate data
CONSUMPTION_HER_2011_BOOTSTRAP_SUMMARY_PATH = os.path.join(AGRIMATE_DATA_DIR, 'consumption_her_2011_bootstrap_summary.csv')
CONSUMPTION_FACCF_AVERAGE_DIFF_PATH = os.path.join(AGRIMATE_DATA_DIR, 'consumption_her_2011_factual_counterfactual_averages_differences.csv')
REGIONAL_CONSUMPTION_HER_PATH = os.path.join(AGRIMATE_DATA_DIR, 'regional_consumption_her.csv')
REGIONAL_CONSUMPTION_2010_FIT_PATH = os.path.join(AGRIMATE_DATA_DIR, 'regional_consumption_her_2010-fit.csv')
REGIONAL_CONSUMPTION_NER_PATH = os.path.join(AGRIMATE_DATA_DIR, 'regional_consumption_ner.csv')
REGIONAL_CONSUMPTION_NRR_PATH = os.path.join(AGRIMATE_DATA_DIR, 'regional_consumption_nrr.csv')
REGIONAL_CONSUMPTION_SKEWBOOT_2011_PATH = os.path.join(AGRIMATE_DATA_DIR, 'regional_consumption_skewboot_medians_year2011_B1000.csv')
WM_PRICES_HER_PATH = os.path.join(AGRIMATE_DATA_DIR, 'world_market_prices_her.csv')
WM_PRICES_NRR_PATH = os.path.join(AGRIMATE_DATA_DIR, 'world_market_prices_nrr.csv')
WM_PRICES_HER_2010_FIT_PATH = os.path.join(AGRIMATE_DATA_DIR, 'world_market_prices_her_2010-fit.csv')

## ------------------------------------------------------------
## Output folders
## ------------------------------------------------------------
OUTPUT_DIR = os.path.join(PROJECT_DIR, 'results')
PLOTS_OUTPUT_DIR = os.path.join(OUTPUT_DIR, 'plots')
DATA_OUTPUT_DIR = os.path.join(OUTPUT_DIR, 'data')

# Output data paths
COMPHREHENSIVE_PROD_CONTRIBUTION_PATH = os.path.join(DATA_OUTPUT_DIR, 'comprehensive_avg_production_contribution.csv')

## ------------------------------------------------------------
## Styling settings
## ------------------------------------------------------------
LEGEND_AXES_STYLE = {
    'font.size': 10,
}

TITLE_STYLE = {
    'font.size': 12,
    'font.weight': 'bold',
}


# Region colors for production plots
CUSTOM_REGION_COLORS = {
    'Central': '#0EB6AE',
    'Southern': '#7E84FB',
    'North Cauc': '#72E16A',
    'Volga': '#4046CA',
    'Urals': '#DE3E82',
    'Siberia': '#F68512',
}

# Custom yellow cmap for production plot
YELLOW_CMAP_COLORS = ['#ffffff', '#f5c71a']
YELLOW_CMAP = LinearSegmentedColormap.from_list("yellow_gradient", YELLOW_CMAP_COLORS)

# Create a ListedColormap for yield model results
PURPLE_ORANGE_CMAP_COLORS = ['orange', 'white', 'purple']
PUOR_CMAP = LinearSegmentedColormap.from_list("orange_white_purple", PURPLE_ORANGE_CMAP_COLORS)

# Define event years and styling
EVENT_YEARS = [2010]
EVENT_COLORS = ['black']
EVENT_LINESTYLE = '--'
EVENT_LABEL = '_nolegend_'
MAP_EXTENT = [30, 85, 40, 63]

SPRING_WHEAT_OBLASTS = ['Altay', 'Bashkortostan', 'Belgorod', 'Bryansk', 'Chelyabinsk', 'Chuvash', 'Ivanovo', 'Kaluga', 'Kirov', 'Kostroma', 'Kurgan', 'Kursk', 'Lipetsk', 'Mariy-El', 'Mordovia', 'Moskovskaya', 'Nizhegorod', 'Novosibirsk', 'Omsk', 'Orel', 'Orenburg', 'Penza', 'Perm', 'Rostov', 'Ryazan', 'Samara', 'Saratov', 'Smolensk', 'Stavropol', 'Tambov', 'Tatarstan', 'Tula', 'Tver', 'Udmurt', 'Ulyanovsk', 'Vladimir', 'Volgograd', 'Voronezh', 'Yaroslavl']
WINTER_WHEAT_OBLASTS = ['Bashkortostan', 'Belgorod', 'Bryansk', 'Chuvash', 'Ivanovo', 'Kaluga', 'Kirov', 'Kostroma', 'Krasnodar', 'Kurgan', 'Kursk', 'Lipetsk', 'Mariy-El', 'Mordovia', 'Moskovskaya', 'Nizhegorod', 'Orenburg', 'Penza', 'Perm', 'Rostov', 'Ryazan', 'Samara', 'Saratov', 'Smolensk', 'Stavropol', 'Tambov', 'Tatarstan', 'Tula', 'Tver', 'Udmurt', 'Ulyanovsk', 'Volgograd', 'Voronezh', 'Yaroslavl']
