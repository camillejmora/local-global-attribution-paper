import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
import sys
import csv
from matplotlib.ticker import MaxNLocator
import os
from scipy.stats import skewnorm  # NEW: skew-normal
from scipy.stats import t as tdist

from folder_settings import (AGRIMATE_DATA_DIR, PLOTS_OUTPUT_DIR, OTHER_DATA_DIR, 
REGIONAL_CONSUMPTION_2010_FIT_PATH, LEGEND_AXES_STYLE, TITLE_STYLE)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

p = argparse.ArgumentParser(description="Consumption hist + skew-normal-fit overlays + bootstrap summaries.")
p.add_argument("--year", type=int, default=2011)
p.add_argument("--alpha", type=float, default=0.6)
p.add_argument("--addon", type=str, default='_her')
p.add_argument("--version", type=str, default='Mcal_per_capita')
p.add_argument("--with_2010_fit", type=int, default=1)
p.add_argument("--n_boot", type=int, default=20000)        # empirical bootstrap for distribution metrics
p.add_argument("--n_boot_param", type=int, default=1000)   # nonparametric bootstrap for skew-normal params
args = p.parse_args()

# ---------- helpers ----------
def _fmt(ci, digit=2):
    if digit == 1:
        return f"[{ci[0]:.1f}, {ci[1]:.1f}]"
    elif digit == 2:
        return f"[{ci[0]:.2f}, {ci[1]:.2f}]"

def _clean_array(a):
    a = np.asarray(a, dtype=float)
    return a[~np.isnan(a)]

def _shortfall_props_le(x, t, cc=0.5):
    """
    Proportion at-or-below threshold (shortfall) with continuity correction.
    Returns p = (k+cc)/(n+2*cc) where k = count(x <= t)
    """
    x = np.asarray(x)
    n = x.size
    k = np.count_nonzero(x <= t)
    p = (k + cc) / (n + 2*cc)
    return p, k, n

def percentile_ci(arr, lo=5, hi=95):
    arr = np.asarray(arr)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (np.nan, np.nan)
    return (np.percentile(arr, lo), np.percentile(arr, hi))

def skewnorm_fit(x):
    """
    Fit skew-normal: returns (shape a, loc xi, scale omega).
    """
    x = _clean_array(x)
    if x.size < 3:
        raise ValueError("Need at least 3 observations to fit a skew-normal.")
    # Unconstrained MLE; will return (a, loc, scale)
    a, loc, scale = skewnorm.fit(x)
    # Guard tiny/negative scales
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = np.std(x, ddof=1)
        if scale <= 1e-12:
            scale = 1.0
    return a, loc, scale

def skewnorm_fit_bootstrap(x, B=1000, seed=123):
    """
    Nonparametric bootstrap of skew-normal parameters.
    Returns arrays of a, loc, scale and derived medians.
    """
    x = _clean_array(x)
    n = x.size
    if n < 3:
        raise ValueError("Need at least 3 observations to bootstrap skew-normal parameters.")
    rng = np.random.default_rng(seed)
    a_b = np.empty(B); loc_b = np.empty(B); scale_b = np.empty(B); med_b = np.empty(B)
    for b in range(B):
        xb = x[rng.integers(0, n, n)]
        try:
            a, loc, scale = skewnorm.fit(xb)
            if not np.isfinite(scale) or scale <= 1e-12:
                # fallback: moment-ish backup
                loc = np.mean(xb); scale = np.std(xb, ddof=1) or 1.0; a = 0.0
        except Exception:
            loc = np.mean(xb); scale = np.std(xb, ddof=1) or 1.0; a = 0.0
        a_b[b] = a; loc_b[b] = loc; scale_b[b] = scale
        med_b[b] = skewnorm.ppf(0.5, a, loc=loc, scale=scale)
    return a_b, loc_b, scale_b, med_b

def plot_skewnorm_fit(ax, data, bins, color, labelroot, unit_str, add_to_legend=True):
    """
    Overlay a skew-normal fit on a histogram plotted with percent weights.
    Scaling: pdf * 100 * bin_width to match histogram scale.
    """
    x = _clean_array(data)
    if x.size < 3:
        return
    a, loc, scale = skewnorm_fit(x)
    xs = np.linspace(bins.min(), bins.max(), 800)
    y = skewnorm.pdf(xs, a, loc=loc, scale=scale) * 100.0 * np.diff(bins)[0]
    med = skewnorm.ppf(0.5, a, loc=loc, scale=scale)
    label = labelroot if add_to_legend else ""
    ax.plot(xs, y, linestyle="-", linewidth=1.6, color=color, label=label)
    return a, loc, scale, med

def bootstrap_metrics_consumption(
    factual,
    counterfactual,
    threshold,
    n_boot=20000,
    paired=False,
    random_state=42,
):
    """
    Empirical (distribution-based) bootstrap:
      - medians (fac, cf) and delta median
      - shortfall probabilities at threshold (<=)
      - likelihood change and risk ratio
      - 'impact under' mean and delta
    """
    rng = np.random.default_rng(random_state)
    fac = _clean_array(factual)
    cf  = _clean_array(counterfactual)
    if fac.size == 0 or cf.size == 0:
        raise ValueError("Empty arrays after NaN removal.")

    if paired:
        m = min(fac.size, cf.size)
        fac = fac[:m]; cf  = cf[:m]

    n_fac, n_cf = fac.size, cf.size
    med_fac_b = np.empty(n_boot); med_cf_b = np.empty(n_boot); dmed_b = np.empty(n_boot)
    p_fac_b = np.empty(n_boot); p_cf_b = np.empty(n_boot); lc_b = np.empty(n_boot); rr_b = np.empty(n_boot)
    imp_fac_b = np.empty(n_boot); imp_cf_b = np.empty(n_boot); dimp_b = np.empty(n_boot)

    for b in range(n_boot):
        if paired:
            idx = rng.integers(0, n_fac, n_fac)
            fac_b = fac[idx]; cf_b = cf[idx]
        else:
            fac_b = fac[rng.integers(0, n_fac, n_fac)]
            cf_b  = cf[rng.integers(0, n_cf,  n_cf )]

        med_fac = np.median(fac_b); med_cf = np.median(cf_b)
        p_fac, _, _ = _shortfall_props_le(fac_b, threshold, cc=0.5)
        p_cf , _, _ = _shortfall_props_le(cf_b , threshold, cc=0.5)
        lc = 100.0 * (p_fac / p_cf - 1.0)
        rr = p_fac / p_cf

        fac_under = fac_b[fac_b <= threshold]
        cf_under  = cf_b [cf_b  <= threshold]
        m_fac_under = np.nan if fac_under.size == 0 else np.mean(fac_under)
        m_cf_under  = np.nan if cf_under.size  == 0 else np.mean(cf_under)
        dimp = (m_fac_under - m_cf_under) if (not np.isnan(m_fac_under) and not np.isnan(m_cf_under)) else np.nan

        med_fac_b[b] = med_fac; med_cf_b[b] = med_cf; dmed_b[b] = med_fac - med_cf
        p_fac_b[b] = p_fac; p_cf_b[b] = p_cf; lc_b[b] = lc; rr_b[b] = rr
        imp_fac_b[b] = m_fac_under; imp_cf_b[b] = m_cf_under; dimp_b[b] = dimp

    def pct_ci(arr, lo=5., hi=95.):
        return (np.nanpercentile(arr, lo), np.nanpercentile(arr, hi))

    out = {
        "boot": {
            "median_fac": med_fac_b, "median_cf":  med_cf_b, "delta_median": dmed_b,
            "p_fac": p_fac_b, "p_cf":  p_cf_b, "likelihood_change": lc_b, "risk_ratio": rr_b,
            "impact_under_fac": imp_fac_b, "impact_under_cf":  imp_cf_b, "delta_impact_under": dimp_b,
        },
        "ci": {
            "median_fac": pct_ci(med_fac_b), "median_cf":  pct_ci(med_cf_b), "delta_median": pct_ci(dmed_b),
            "p_fac": pct_ci(p_fac_b), "p_cf":  pct_ci(p_cf_b),
            "likelihood_change": pct_ci(lc_b), "risk_ratio": pct_ci(rr_b),
            "impact_under_fac": pct_ci(imp_fac_b), "impact_under_cf":  pct_ci(imp_cf_b), "delta_impact_under": pct_ci(dimp_b),
        },
        "point": {
            "median_fac": float(np.median(fac)),
            "median_cf":  float(np.median(cf)),
            "delta_median": float(np.median(fac) - np.median(cf)),
            "p_fac": _shortfall_props_le(fac, threshold, cc=0.5)[0],
            "p_cf":  _shortfall_props_le(cf,  threshold, cc=0.5)[0],
            "likelihood_change": 100.0 * (_shortfall_props_le(fac, threshold, 0.5)[0] /
                                          _shortfall_props_le(cf,  threshold, 0.5)[0] - 1.0),
            "risk_ratio": _shortfall_props_le(fac, threshold, 0.5)[0] /
                          _shortfall_props_le(cf,  threshold, 0.5)[0],
            "impact_under_fac": float(np.mean(fac[fac <= threshold])) if np.any(fac <= threshold) else np.nan,
            "impact_under_cf":  float(np.mean(cf [cf  <= threshold])) if np.any(cf  <= threshold) else np.nan,
            "delta_impact_under": (
                (float(np.mean(fac[fac <= threshold])) if np.any(fac <= threshold) else np.nan) -
                (float(np.mean(cf [cf  <= threshold])) if np.any(cf  <= threshold) else np.nan)
            )
        }
    }
    return out

# ---------- data ----------
df_2010_fit = pd.read_csv(REGIONAL_CONSUMPTION_2010_FIT_PATH)
df_2010_fit = df_2010_fit.loc[df_2010_fit['year']==args.year]

alpha_0 = args.alpha

if args.addon == '_extreme':
    df_fac = pd.read_csv(os.path.join(AGRIMATE_DATA_DIR, "regional_consumption_her.csv"))
    df_cf  = pd.read_csv(os.path.join(AGRIMATE_DATA_DIR, "regional_consumption_nrr.csv"))
else:
    df = pd.read_csv(os.path.join(AGRIMATE_DATA_DIR, f"regional_consumption{args.addon}.csv"))
    df_fac = df; df_cf = df

df_fac = df_fac.loc[df_fac['year']==args.year]
df_cf  = df_cf.loc[df_cf['year']==args.year]
regions_all = df_fac['region'].unique()

unit = '$\mathrm{Mcal} \  \mathrm{cap}^{-1} \mathrm{yr}^{-1}$' if args.version ==  'Mcal_per_capita' else 'Mt'
ll_header = ['region','factual mean','counterfactual mean','f_mean - cf_mean','100*(f_mean - cf_mean)/f_mean',
             'factual median','counterfactual median','f_median - cf_median','100*(f_median - cf_median)/f_median']

# CSV 1: original summary
orig_out = os.path.join(OTHER_DATA_DIR, f"consumption{args.addon}_{args.year}_factual_counterfactual_averages_differences.csv")
f1 = open(orig_out, "w", newline=""); writer = csv.writer(f1, delimiter=','); writer.writerow(ll_header)

# CSV 2: bootstrap/fit summary per region (empirical + skew-normal)
boot_out = os.path.join(OTHER_DATA_DIR, f"consumption{args.addon}_{args.year}_bootstrap_summary.csv")
f2 = open(boot_out, "w", newline="")
wboot = csv.writer(f2, delimiter=',')
wboot.writerow([
    "region",
    # empirical (distribution) bootstrap
    "median_fac","ci_median_fac_lo","ci_median_fac_hi",
    "median_cf","ci_median_cf_lo","ci_median_cf_hi",
    "delta_median","ci_delta_median_lo","ci_delta_median_hi",
    "p_fac","ci_p_fac_lo","ci_p_fac_hi",
    "p_cf","ci_p_cf_lo","ci_p_cf_hi",
    "likelihood_change","ci_lc_lo","ci_lc_hi",
    "impact_under_fac","ci_imp_fac_lo","ci_imp_fac_hi",
    "impact_under_cf","ci_imp_cf_lo","ci_imp_cf_hi",
    "delta_impact_under","ci_dimpu_lo","ci_dimpu_hi",
    # skew-normal (fit-based medians and RR)
    "skew_median_fac","skew_median_fac_ci_lo","skew_median_fac_ci_hi",
    "skew_median_cf","skew_median_cf_ci_lo","skew_median_cf_ci_hi",
    "skew_median_diff","skew_median_diff_ci_lo","skew_median_diff_ci_hi",
    "skew_rr_plugin","skew_rr_boot","skew_rr_ci_lo","skew_rr_ci_hi"
])

underline = r'\underline{{2010 events \& above}}'

# If you want all regions: set regions = regions_all
regions = ['Russia']

for region in regions:
    factual = df_fac.loc[(df_fac["type"] == "factual") & (df_fac["region"] == region)][f"consumption_{args.version}"]
    counterfactual = df_cf.loc[(df_cf["type"] == "counterfactual") & (df_cf["region"] == region)][f"consumption_{args.version}"]
    all_values = pd.concat([factual, counterfactual])

    # Binning for % hist
    if all_values.max() > all_values.min():
        bin_width = (all_values.max() - all_values.min()) / 100.0
    else:
        bin_width = 1.0
    bins = np.arange(all_values.min(), all_values.max() + bin_width, bin_width)

    # 2010-fit threshold (shortfall threshold, use <=)
    value_2010 = df_2010_fit.loc[(df_2010_fit["region"] == region)][f"consumption_{args.version}"].values[0]

    # --- figure ---
    fig, ax = plt.subplots(1, 1, figsize=(6,4), sharex=True, dpi=600)
    ax.hist(factual, bins=bins,
            weights=100*np.ones_like(factual)/len(factual),
            color='red', alpha=alpha_0, edgecolor=None, label='Factual')
    ax.hist(counterfactual, bins=bins,
            weights=100*np.ones_like(counterfactual)/len(counterfactual),
            color='blue', alpha=alpha_0, edgecolor=None, label='Counterfactual')

    # skew-normal overlays (and point est. of fit-based median via PPF 0.5)
    fit_fac = plot_skewnorm_fit(ax, factual.values,        bins, 'red',  "Skew-normal (factual)", unit, add_to_legend=True)
    fit_cf  = plot_skewnorm_fit(ax, counterfactual.values, bins, 'blue', "Skew-normal (counterfactual)", unit, add_to_legend=True)

    # raw medians
    ax.set_ylabel("Frequency (%)")
    # Title at top
    ax.set_title(f'Consumption in {args.year} for {region} (Factual policy response)', fontsize=TITLE_STYLE['font.size'], fontweight=TITLE_STYLE['font.weight'], pad=10)
    # X-axis label at bottom
    ax.set_xlabel('Consumption (Mcal/cap/year)', fontsize=LEGEND_AXES_STYLE['font.size'])

    # write old metrics
    row_old = [
        region,
        round(factual.mean(),2), round(counterfactual.mean(),2),
        round(factual.mean() - counterfactual.mean(),2),
        round(100*(factual.mean() - counterfactual.mean())/factual.mean(),2) if factual.mean()!=0 else np.nan,
        round(factual.median(),2), round(counterfactual.median(),2),
        round(factual.median() - counterfactual.median(),2),
        round(100*(factual.median() - counterfactual.median())/factual.median(),2) if factual.median()!=0 else np.nan
    ]
    writer.writerow(row_old)

    # --- empirical bootstrap (distribution-based) ---
    paired = False
    bs = bootstrap_metrics_consumption(
        factual.values,
        counterfactual.values,
        threshold=value_2010,   # <= threshold = shortfall
        n_boot=args.n_boot,
        paired=paired,
        random_state=1223,
    )

    # --- skew-normal fit (plugin) ---
    # If your tail is long on the LEFT, you should expect a negative shape (a < 0) from the fit.
    a_fac, loc_fac, scale_fac = skewnorm_fit(factual.values)
    a_cf,  loc_cf,  scale_cf  = skewnorm_fit(counterfactual.values)

    # fit-based medians (PPF at 0.5)
    med_fac_fit = skewnorm.ppf(0.5, a_fac, loc=loc_fac, scale=scale_fac)
    med_cf_fit  = skewnorm.ppf(0.5, a_cf,  loc=loc_cf,  scale=scale_cf)
    diff_med_fit_plugin = med_fac_fit - med_cf_fit
    
    # Add small tickmarks at median values at base of x-axis
    ax.plot([med_fac_fit], [0], marker='|', markersize=30, color='red', markeredgewidth=1.5, clip_on=True)
    ax.plot([med_cf_fit], [0], marker='|', markersize=30, color='blue', markeredgewidth=1.5, clip_on=True)

    # shortfall probability at threshold and risk ratio (plugin)
    eps = 1e-12
    p_fac_fit = skewnorm.cdf(value_2010, a_fac, loc=loc_fac, scale=scale_fac)
    p_cf_fit  = skewnorm.cdf(value_2010, a_cf,  loc=loc_cf,  scale=scale_cf)
    rr_skew_plugin = p_fac_fit / max(p_cf_fit, eps)

    # --- bootstrap skew-normal parameters, then medians and RR ---
    Bp = args.n_boot_param
    a_fac_b, loc_fac_b, scale_fac_b, med_fac_b = skewnorm_fit_bootstrap(factual.values, B=Bp, seed=42)
    a_cf_b,  loc_cf_b,  scale_cf_b,  med_cf_b  = skewnorm_fit_bootstrap(counterfactual.values, B=Bp, seed=43)

    # paired bootstrap for median diff and RR
    Bpair = min(len(med_fac_b), len(med_cf_b))
    diff_med_b = med_fac_b[:Bpair] - med_cf_b[:Bpair]

    rr_skew_b = np.empty(Bpair)
    for b in range(Bpair):
        pf = skewnorm.cdf(value_2010, a_fac_b[b], loc=loc_fac_b[b], scale=max(scale_fac_b[b], eps))
        pc = skewnorm.cdf(value_2010, a_cf_b[b],  loc=loc_cf_b[b],  scale=max(scale_cf_b[b],  eps))
        rr_skew_b[b] = pf / max(pc, eps)

    # 90% bootstrap CIs (5–95) for fit-based medians and RR
    med_fac_ci  = percentile_ci(med_fac_b, 5, 95)
    med_cf_ci   = percentile_ci(med_cf_b,  5, 95)
    diff_med_ci = percentile_ci(diff_med_b, 5, 95)
    rr_skew_boot = np.median(rr_skew_b)
    rr_skew_ci   = percentile_ci(rr_skew_b, 5, 95)

    # annotation text box - formatted for top left position
    if args.with_2010_fit:
        ax.axvline(value_2010, color='black', linestyle="-", label="2011 impact estimate")
        tt_text = (
            f"2011 RR: {rr_skew_boot:.2f} {_fmt(rr_skew_ci)}\n"
            f"Median change: {np.median(diff_med_b):.2f} {_fmt(diff_med_ci)}"
        )
    else:
        tt_text = (
            f"Median change: {np.median(diff_med_b):.2f} {_fmt(diff_med_ci)}"
        )

    ax.text(
        0.02, 0.98, tt_text, transform=ax.transAxes,
        va='top', ha='left',
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=1)
    )

    if args.with_2010_fit:
        ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.15), handlelength=0.5, columnspacing = 1., handletextpad = 0.4, fontsize=LEGEND_AXES_STYLE['font.size'])
    else:
        ax.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.15), handlelength=0.8, labelspacing=0.8, fontsize=LEGEND_AXES_STYLE['font.size'])

    plt.subplots_adjust(hspace=0.02, wspace=0.05, left=0.12, top=0.89, right=0.95, bottom=0.25)

    if args.version == 'Mcal_per_capita':
        fig.savefig(os.path.join(PLOTS_OUTPUT_DIR, f'4_histogram_{region}_consumption_{args.year}_skewnorm_fac_policy.png'))
    else:
        fig.savefig(os.path.join(PLOTS_OUTPUT_DIR, f'4_histogram_{region}_consumption_metric-ton_{args.year}_skewnorm_fac_policy.png'))

    # write bootstrap CSV row (empirical + skew-normal)
    wboot.writerow([
        region,
        # empirical
        bs["point"]["median_fac"], bs["ci"]["median_fac"][0], bs["ci"]["median_fac"][1],
        bs["point"]["median_cf"],  bs["ci"]["median_cf"][0],  bs["ci"]["median_cf"][1],
        bs["point"]["delta_median"], bs["ci"]["delta_median"][0], bs["ci"]["delta_median"][1],

        float(med_fac_fit), med_fac_ci[0], med_fac_ci[1],
        float(med_cf_fit),  med_cf_ci[0],  med_cf_ci[1],
        float(np.median(diff_med_b)), diff_med_ci[0], diff_med_ci[1],
        float(rr_skew_plugin), float(rr_skew_boot), rr_skew_ci[0], rr_skew_ci[1],
    ])

# close CSVs
f1.close()
f2.close()
print("Wrote:", orig_out)
print("Wrote:", boot_out)

