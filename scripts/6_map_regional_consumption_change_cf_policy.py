#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
import sys
import os
from datetime import datetime
import geopandas as gpd
from matplotlib.colors import LinearSegmentedColormap, Normalize, BoundaryNorm
from cartopy import crs as ccrs
import cartopy.io.shapereader as shpreader
from matplotlib import cm
from scipy.stats import skewnorm
from matplotlib.colors import SymLogNorm
from functools import lru_cache

from folder_settings import (DATA_OUTPUT_DIR, AGRIMATE_DATA_DIR, PLOTS_OUTPUT_DIR, 
LEGEND_AXES_STYLE, TITLE_STYLE, REGIONAL_CONSUMPTION_HER_PATH, REGIONAL_CONSUMPTION_NRR_PATH)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

# ------------------------ args ------------------------
p = argparse.ArgumentParser(description="Map: median change via bootstrapped skew-normal fit with on-disk caching.")
p.add_argument("--with_egypt", type=int, default=1, help="Include Egypt as its own region.")
p.add_argument("--n_boot_param", type=int, default=1000, help="Bootstrap iterations for skew-normal parameter fits.")
p.add_argument("--abs_range", type=float, nargs='+', default=[-50, 50])
p.add_argument("--rel_range", type=float, nargs='+', default=[-5, 5])
p.add_argument("--year", type=int, default=2011)
p.add_argument("--force", type=int, default=0, help="Force recomputation even if cache exists.")
p.add_argument("--cache_csv", type=str, default="", help="Optional path to cache csv. If empty, an auto path is used.")
args = p.parse_args()

# ------------------------ helpers ------------------------
def _clean_array(a):
    a = np.asarray(a, dtype=float)
    return a[np.isfinite(a)]

def skewnorm_fit_bootstrap(x, B=1000, seed=123):
    """
    Nonparametric bootstrap → for each resample fit skew-normal; take its median via PPF(0.5).
    Returns array of bootstrap medians.
    """
    x = _clean_array(x)
    n = x.size
    if n < 3:
        raise ValueError("Need >=3 observations to bootstrap a skew-normal.")
    rng = np.random.default_rng(seed)
    med_b = np.empty(B)
    for b in range(B):
        xb = x[rng.integers(0, n, n)]
        try:
            a, loc, scale = skewnorm.fit(xb)
            if not np.isfinite(scale) or scale <= 1e-12:
                # fallback: roughly normal around sample stats
                loc = np.mean(xb); scale = np.std(xb, ddof=1) or 1.0; a = 0.0
        except Exception:
            loc = np.mean(xb); scale = np.std(xb, ddof=1) or 1.0; a = 0.0
        med_b[b] = skewnorm.ppf(0.5, a, loc=loc, scale=scale)
    return med_b

def default_cache_path(year, n_boot):
    # include year + boot count so caches stay well-separated
    # cf-fac: counterfactual - factual (impact of the event)
    return os.path.join(DATA_OUTPUT_DIR, f"regional_consumption_skewboot_medians_year{year}_B{n_boot}_cf-fac.csv")

def compute_skewboot_medians(df_her, df_nrr, regions_list, B):
    """
    Compute per-region absolute and relative median changes from skew-fit bootstraps.
    Calculates counterfactual - factual (i.e., impact of the event).
    For ALL regions: counterfactual from NRR minus factual from HER.
    Returns a DataFrame with columns:
      ['region','change_abs','change_abs_ci_lower','change_abs_ci_upper',
       'change_rel','change_rel_ci_lower','change_rel_ci_upper',
       'n_boot_param','year','computed_at']
    """
    rows = []
    eps = 1e-12
    print(f"Computing bootstrapped medians for {len(regions_list)} regions with B={B} iterations...")
    for i, region in enumerate(regions_list, 1):
        # For ALL regions (including Egypt): factual from HER, counterfactual from NRR
        fac_data = df_her.loc[(df_her["type"] == "factual") & (df_her["region"] == region), "consumption_Mcal_per_capita"].values
        cf_data = df_nrr.loc[(df_nrr["type"] == "counterfactual") & (df_nrr["region"] == region), "consumption_Mcal_per_capita"].values
        
        if fac_data.size == 0 or cf_data.size == 0:
            # still write region row for completeness (NaNs)
            rows.append({
                "region": region,
                "change_abs": np.nan,
                "change_abs_ci_lower": np.nan,
                "change_abs_ci_upper": np.nan,
                "change_rel": np.nan,
                "change_rel_ci_lower": np.nan,
                "change_rel_ci_upper": np.nan,
                "n_boot_param": B,
                "year": args.year,
                "computed_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            })
            continue

        med_fac_b = skewnorm_fit_bootstrap(fac_data, B=B, seed=42)
        med_cf_b  = skewnorm_fit_bootstrap(cf_data,  B=B, seed=43)
        n_pair = min(med_fac_b.size, med_cf_b.size)
        # Calculate counterfactual - factual
        diff_med_b = med_cf_b[:n_pair] - med_fac_b[:n_pair]
        change_abs = float(np.nanmedian(diff_med_b))
        # 90% CI: 5th and 95th percentiles
        change_abs_ci_lower = float(np.nanpercentile(diff_med_b, 5))
        change_abs_ci_upper = float(np.nanpercentile(diff_med_b, 95))

        denom = np.where(np.abs(med_fac_b[:n_pair]) > eps, med_fac_b[:n_pair], np.nan)
        rel_b = 100.0 * (med_cf_b[:n_pair] - med_fac_b[:n_pair]) / denom
        change_rel = float(np.nanmedian(rel_b))
        # 90% CI: 5th and 95th percentiles
        change_rel_ci_lower = float(np.nanpercentile(rel_b, 5))
        change_rel_ci_upper = float(np.nanpercentile(rel_b, 95))

        rows.append({
            "region": region,
            "change_abs": change_abs,
            "change_abs_ci_lower": change_abs_ci_lower,
            "change_abs_ci_upper": change_abs_ci_upper,
            "change_rel": change_rel,
            "change_rel_ci_lower": change_rel_ci_lower,
            "change_rel_ci_upper": change_rel_ci_upper,
            "n_boot_param": B,
            "year": args.year,
            "computed_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        })
        print(f"  [{i}/{len(regions_list)}] {region}: abs={change_abs:.2f} [{change_abs_ci_lower:.2f}, {change_abs_ci_upper:.2f}], rel={change_rel:.2f}% [{change_rel_ci_lower:.2f}, {change_rel_ci_upper:.2f}]")
    return pd.DataFrame(rows)

# ------------------------ region sets ------------------------
AgrimateRegionsAll = {
    "Argentina": ["ARG"],
    "Australia": ["AUS"],
    "Brazil": ["BRA"],
    "Canada": ["CAN"],
    "China": ["CHN", "HKG", "MAC", "TWN"],
    "EU-28": [
        "AUT", "BEL", "BGR", "CYP", "CZE", "DEU", "DNK","GBR", "ESP", "EST", "FIN", "FRA",
        "GRC", "HRV", "HUN", "IRL", "ITA", "LTU", "LUX", "LVA", "MLT", "NLD", "POL",
        "PRT", "ROU", "SVK", "SVN", "SWE"
    ],
    "India": ["IND"],
    "Pakistan": ["PAK"],
    "Russia": ["RUS"],
    "Turkey": ["TUR"],
    "USA": ["USA"],
    "Ukraine": ["UKR"],
    "Central America": [
        "ABW", "AIA", "ANT", "ATG", "BES", "BHS", "BLM", "BLZ", "BMU", "BRB", "CRI",
        "CUB", "CUW", "CYM", "DMA", "DOM", "GLP", "GRD", "GTM", "HND", "HTI", "JAM",
        "KNA", "LCA", "MAF", "MEX", "MSR", "MTQ", "NIC", "PAN", "PRI", "SLV", "SXM",
        "TCA", "TTO", "VCT", "VGB", "VIR"
    ],
    "Kazakhstan": ["KAZ"],
    "Central Asia": ["KGZ", "TJK", "TKM", "UZB"],
    "Eastern Africa": [
        "ATF", "BDI", "COM", "DJI", "ERI", "ETH", "IOT", "KEN", "MDG", "MOZ", "MUS",
        "MWI", "MYT", "REU", "RWA", "SOM", "SSD","SDS", "SYC", "TZA", "UGA", "ZMB", "ZWE"
    ],
    "Eastern Asia": ["JPN", "KOR", "MNG", "PRK"],
    "Non-EU Europe": [
        "ALA", "ALB", "AND", "BIH", "BLR", "CHE", "FRO", "GGY", "GIB", "IMN",
        "ISL", "JEY", "LIE", "MCO", "MDA", "MKD", "MNE", "NOR", "SCG", "SJM", "SMR",
        "SRB", "VAT", "YUG", "XKX", "KOS", "RKS",
    ],
    "Middle Africa": ["AGO", "CAF", "CMR", "COD", "COG", "GAB", "GNQ", "STP", "TCD"],
    "Northern Africa": ["DZA", "EGY", "ESH", "LBY", "MAR", "SDN", "TUN","SAH"],
    "Oceania": [
        "ASM", "CCK", "COK", "CXR", "FJI", "FSM", "GUM", "HMD", "JTN", "KIR", "MHL",
        "MID", "MNP", "NCL", "NFK", "NIU", "NRU", "NZL", "PCN", "PLW", "PNG", "PYF",
        "SLB", "TKL", "TON", "TUV", "UMI", "VUT", "WAK", "WLF", "WSM"
    ],
    "Rest of South America": [
        "BOL", "BVT", "CHL", "COL", "ECU", "FLK", "GUF", "GUY", "PER", "PRY", "SGS",
        "SUR", "URY", "VEN"
    ],
    "Rest of Southern Asia": ["AFG", "BGD", "BTN", "IRN", "LKA", "MDV", "NPL"],
    "Mainland Southeast Asia": ["KHM", "LAO", "THA", "VNM", "MMR", "MYS"],
    "Maritime Southeast Asia": ["BRN", "IDN", "PHL", "SGP", "TLS"],
    "Southern Africa": ["BWA", "LSO", "NAM", "SWZ", "ZAF"],
    "Western Africa": [
        "BEN", "BFA", "CIV", "CPV", "GHA", "GIN", "GMB", "GNB", "LBR", "MLI", "MRT",
        "NER", "NGA", "SEN", "SHN", "SLE", "TGO"
    ],
    "Western Asia": [
        "ARE", "ARM", "AZE", "BHR", "GEO", "IRQ", "ISR", "JOR", "KWT", "LBN", "OMN",
        "PSE", "QAT", "SAU", "SYR", "YEM", "YMD"
    ],
}
AgrimateRegionsAll_with_Egypt = dict(AgrimateRegionsAll)
AgrimateRegionsAll_with_Egypt["Egypt"] = ["EGY"]
region_dict = AgrimateRegionsAll_with_Egypt if args.with_egypt else AgrimateRegionsAll

# ------------------------ helpers for Natural Earth ------------------------
@lru_cache(maxsize=1)
def get_countries_shapefile_records():
    """Cache country shapefile records to avoid repeated reads."""
    shpfilename = shpreader.natural_earth(resolution='110m', category='cultural', 
                                          name='admin_0_countries')
    reader = shpreader.Reader(shpfilename)
    return list(reader.records())

def get_countries_geodataframe():
    """Get countries as a GeoDataFrame with filtering and CRS transformation."""
    records = get_countries_shapefile_records()
    
    # Convert to GeoDataFrame
    data = []
    for rec in records:
        attrs = rec.attributes.copy()
        attrs['geometry'] = rec.geometry
        data.append(attrs)
    
    countries_map = gpd.GeoDataFrame(data, crs='EPSG:4326')
    
    # Filter out Antarctica and Greenland
    countries_map = countries_map[countries_map["CONTINENT"] != "Antarctica"]
    countries_map = countries_map[countries_map["NAME"] != "Greenland"]
    
    # Fix some codes
    countries_map.loc[countries_map['NAME'] == 'France', 'ADM0_A3'] = 'FRA'
    countries_map.loc[countries_map['NAME'] == 'Norway', 'ADM0_A3'] = 'NOR'
    countries_map.loc[countries_map['NAME'] == 'Somaliland', 'ADM0_A3'] = 'SOM'
    countries_map.loc[countries_map['NAME'] == 'Kosovo', 'ADM0_A3'] = 'RKS'
    countries_map.loc[countries_map['NAME'] == 'N. Cyprus', 'ADM0_A3'] = 'NCY'
    
    # Transform to Robinson projection
    proj = "+proj=robin +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 +R=6370997 +units=m +no_defs"
    countries_map = countries_map.to_crs(proj)
    
    return countries_map

# ------------------------ map/geo prep ------------------------
fig = plt.figure(figsize=(8,8), dpi=300)
axs = [
    plt.subplot2grid((2, 1), (0, 0), colspan=1, rowspan=1, projection=ccrs.Robinson()),
    plt.subplot2grid((2, 1), (1, 0), colspan=1, rowspan=1, projection=ccrs.Robinson())
]

# Load country geometries using Natural Earth
countries_map = get_countries_geodataframe()
countries_map.plot(color="lightgrey", ax=axs[0])
countries_map.plot(color="lightgrey", ax=axs[1])

# Add titles to subplots
axs[0].set_title('a) Absolute median consumption change', fontsize=TITLE_STYLE['font.size'], fontweight=TITLE_STYLE['font.weight'], pad=5)
axs[1].set_title('b) Relative median consumption change', fontsize=TITLE_STYLE['font.size'], fontweight=TITLE_STYLE['font.weight'], pad=5)

# ------------------------ data load ------------------------
# Load HER (for factual) and NRR (for counterfactual) to match original logic
df_her = pd.read_csv(REGIONAL_CONSUMPTION_HER_PATH)
df_nrr = pd.read_csv(REGIONAL_CONSUMPTION_NRR_PATH)
df_her = df_her.loc[df_her['year'] == args.year]
df_nrr = df_nrr.loc[df_nrr['year'] == args.year]

# ------------------------ cache handling ------------------------
cache_path = args.cache_csv if args.cache_csv else default_cache_path(args.year, args.n_boot_param)

if (not args.force) and os.path.exists(cache_path):
    cached = pd.read_csv(cache_path)
    # sanity: only use rows matching year & n_boot_param
    cached = cached[(cached["year"] == args.year) & (cached["n_boot_param"] == args.n_boot_param)]
    have_cache = (len(cached) > 0)
else:
    have_cache = False

if not have_cache:
    # compute for *all* regions present in the data to make cache reusable
    print(f"Cache not found at: {cache_path}")
    # Get regions from HER file (where factual data is, matching original logic)
    regions_all = sorted(df_her["region"].dropna().unique().tolist())
    stats_df = compute_skewboot_medians(df_her, df_nrr, regions_all, args.n_boot_param)
    print(f"Saving cache to: {cache_path}")
    stats_df.to_csv(cache_path, index=False)
    print(f"Cache saved successfully!")
else:
    print(f"Using cached results from: {cache_path}")
    stats_df = cached

unit = 'Mcal/cap/year'
#unit = '$\mathrm{Mcal} \  \mathrm{cap}^{-1} \mathrm{yr}^{-1}$' 

# ------------------------ plotting ------------------------
cmap = plt.cm.PuOr
extend = 'both'

# Define discrete bins using the tick values as boundaries
bins_abs = [-80, -40, -20, -10, -1, 0, 1, 10, 20, 40, 80]
bins_rel = [-8, -4, -2, -1, 0, 1, 2, 4, 8]

# Use BoundaryNorm for discrete colormaps
norm_abs = BoundaryNorm(bins_abs, cmap.N, extend='both')
norm_rel = BoundaryNorm(bins_rel, cmap.N, extend='both')

# Ticks at boundaries
ticks_abs = bins_abs
ticks_rel = bins_rel

alpha = 1.0

for region, nations in region_dict.items():
    row = stats_df.loc[stats_df["region"] == region]
    if row.empty:
        # region not in cache (e.g., manually added grouping); skip gracefully
        continue
    change_abs = float(row["change_abs"].iloc[0])
    change_rel = float(row["change_rel"].iloc[0])

    region_geom = countries_map[countries_map["ADM0_A3"].isin(nations)]
    color_abs = cmap(norm_abs(change_abs)) if np.isfinite(change_abs) else (0.8, 0.8, 0.8, 1.0)
    color_rel = cmap(norm_rel(change_rel)) if np.isfinite(change_rel) else (0.8, 0.8, 0.8, 1.0)

    print(region, round(change_abs, 2) if np.isfinite(change_abs) else "NaN",
                  round(change_rel, 2) if np.isfinite(change_rel) else "NaN")
    region_geom.plot(color=color_abs, alpha=alpha, ax=axs[0])
    region_geom.plot(color=color_rel, alpha=alpha, ax=axs[1])

# colorbars
sm_abs = cm.ScalarMappable(cmap=cmap, norm=norm_abs)
sm_rel = cm.ScalarMappable(cmap=cmap, norm=norm_rel)
# Use ticks for labels - BoundaryNorm already handles the discrete bins
cbar_abs = plt.colorbar(sm_abs, ax=axs[0], orientation='vertical', pad=0.01, extend=extend, shrink=0.6, ticks=ticks_abs)
cbar_rel = plt.colorbar(sm_rel, ax=axs[1], orientation='vertical', pad=0.02, extend=extend, shrink=0.6, ticks=ticks_rel)
cbar_abs.set_label(f'counterfactual - factual ({unit})', fontsize=LEGEND_AXES_STYLE['font.size'], labelpad=10)
cbar_rel.set_label('counterfactual - factual (%)', fontsize=LEGEND_AXES_STYLE['font.size'], labelpad=15)  

cbar_abs.ax.tick_params(labelsize=LEGEND_AXES_STYLE['font.size'])
cbar_rel.ax.tick_params(labelsize=LEGEND_AXES_STYLE['font.size'])

plt.subplots_adjust(hspace=-0.3, wspace=0.05, left=0.02, top=0.98, right=0.88, bottom=0.05)
out_path = os.path.join(PLOTS_OUTPUT_DIR, f"6_map_consumption_change_skewboot_{args.year}_cf-fac.png")
fig = plt.gcf()
fig.savefig(out_path, bbox_inches='tight', dpi=200)
print(f"Saved to: {out_path}")

