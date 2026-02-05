#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
import sys
from matplotlib.ticker import MaxNLocator
import os
import csv
from scipy.stats import skewnorm  # skew-normal only
import price_functions

from folder_settings import (AGRIMATE_DATA_DIR, PLOTS_OUTPUT_DIR, DATA_OUTPUT_DIR, 
LEGEND_AXES_STYLE, TITLE_STYLE)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

p = argparse.ArgumentParser(description="Histogram + skew-normal overlays + bootstrap summaries (no normal fit).")
p.add_argument("--price_year", type=str, default='price_2011_average', help="Column name for price.")
p.add_argument("--alpha", type=float, default=0.5)
p.add_argument("--with_2010_fit", type=int, default=1)
p.add_argument("--n_boot", type=int, default=20000, help="Empirical bootstrap iterations.")
p.add_argument("--n_boot_skew", type=int, default=1000, help="Bootstrap iterations for skew-normal-fit CIs.")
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

def _exceedance_props(x, t, cc=0.5):
    """
    Proportion at-or-above threshold (exceedance) with continuity correction.
    Returns p = (k+cc)/(n+2*cc) where k = count(x >= t)
    """
    x = np.asarray(x)
    n = x.size
    k = np.count_nonzero(x >= t)
    p = (k + cc) / (n + 2*cc)
    return p, k, n

def percentile_ci(arr, lo=5, hi=95):
    arr = np.asarray(arr)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (np.nan, np.nan)
    return (np.percentile(arr, lo), np.percentile(arr, hi))

def skew_fit_params(x):
    """
    Fit skew-normal: returns (a, loc, scale).
    Slight right tail -> expect a > 0 typically.
    """
    x = _clean_array(x)
    if x.size < 3:
        raise ValueError("Need at least 3 observations to fit skew-normal.")
    a, loc, scale = skewnorm.fit(x)  # MLE
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = np.std(x, ddof=1) or 1.0
    return a, loc, scale

def plot_skew_fit(ax, data, bins, color, labelroot, unit_str):
    """
    Overlay a skew-normal fit scaled to % histogram; returns (a,loc,scale,median_fit).
    """
    x = _clean_array(data)
    if x.size < 3:
        return None
    a, loc, scale = skew_fit_params(x)
    xs = np.linspace(x.min(), x.max(), 800)
    y = skewnorm.pdf(xs, a, loc=loc, scale=scale) * 100.0 * np.diff(bins)[0]
    med_fit = skewnorm.ppf(0.5, a, loc=loc, scale=scale)
    ax.plot(xs, y, linestyle="-", linewidth=1.6, color=color, label=labelroot)
    return a, loc, scale, med_fit

def bootstrap_metrics(
    factual,
    counterfactual,
    threshold,
    n_boot=20000,
    paired=False,
    random_state=42,
):
    """
    Empirical (distribution-based) bootstrap for medians and exceedance metrics (≥ threshold).
    """
    rng = np.random.default_rng(random_state)
    fac = _clean_array(factual)
    cf  = _clean_array(counterfactual)
    if fac.size == 0 or cf.size == 0:
        raise ValueError("Empty arrays after NaN removal.")

    if paired:
        m = min(fac.size, cf.size)
        fac = fac[:m]; cf  = cf[:m]

    n_fac = fac.size; n_cf  = cf.size
    med_fac_b = np.empty(n_boot); med_cf_b  = np.empty(n_boot); dmed_b = np.empty(n_boot)
    p_fac_b   = np.empty(n_boot); p_cf_b    = np.empty(n_boot); lc_b   = np.empty(n_boot); rr_b = np.empty(n_boot)
    imp_fac_b = np.empty(n_boot); imp_cf_b  = np.empty(n_boot); dimp_b = np.empty(n_boot)

    for b in range(n_boot):
        if paired:
            idx = rng.integers(0, n_fac, n_fac)
            fac_b = fac[idx]; cf_b = cf[idx]
        else:
            fac_b = fac[rng.integers(0, n_fac, n_fac)]
            cf_b  = cf[rng.integers(0, n_cf,  n_cf )]

        med_fac = np.median(fac_b); med_cf  = np.median(cf_b)
        p_fac, _, _ = _exceedance_props(fac_b, threshold, cc=0.5)
        p_cf , _, _ = _exceedance_props(cf_b , threshold, cc=0.5)
        lc = 100.0 * (p_fac / p_cf - 1.0)
        rr = p_fac / p_cf

        fac_over = fac_b[fac_b >= threshold]; cf_over  = cf_b [cf_b  >= threshold]
        m_fac_over = np.nan if fac_over.size == 0 else np.mean(fac_over)
        m_cf_over  = np.nan if cf_over.size  == 0 else np.mean(cf_over)
        dimp = (m_fac_over - m_cf_over) if (not np.isnan(m_fac_over) and not np.isnan(m_cf_over)) else np.nan

        med_fac_b[b] = med_fac; med_cf_b[b]  = med_cf; dmed_b[b]    = med_fac - med_cf
        p_fac_b[b]   = p_fac;   p_cf_b[b]    = p_cf;   lc_b[b]      = lc; rr_b[b] = rr
        imp_fac_b[b] = m_fac_over; imp_cf_b[b]  = m_cf_over; dimp_b[b]    = dimp

    def pct_ci(arr, lo=5., hi=95.):
        return (np.nanpercentile(arr, lo), np.nanpercentile(arr, hi))

    out = {
        "boot": {
            "median_fac": med_fac_b, "median_cf":  med_cf_b, "delta_median": dmed_b,
            "p_fac": p_fac_b, "p_cf":  p_cf_b, "likelihood_change": lc_b, "risk_ratio": rr_b,
            "impact_over_fac": imp_fac_b, "impact_over_cf":  imp_cf_b, "delta_impact_over": dimp_b,
        },
        "ci": {
            "median_fac": pct_ci(med_fac_b), "median_cf":  pct_ci(med_cf_b), "delta_median": pct_ci(dmed_b),
            "p_fac": pct_ci(p_fac_b), "p_cf":  pct_ci(p_cf_b),
            "likelihood_change": pct_ci(lc_b), "risk_ratio": pct_ci(rr_b),
            "impact_over_fac": pct_ci(imp_fac_b), "impact_over_cf":  pct_ci(imp_cf_b), "delta_impact_over": pct_ci(dimp_b),
        },
        "point": {
            "median_fac": float(np.median(fac)), "median_cf":  float(np.median(cf)),
            "delta_median": float(np.median(fac) - np.median(cf)),
            "p_fac": _exceedance_props(fac, threshold, cc=0.5)[0],
            "p_cf":  _exceedance_props(cf,  threshold, cc=0.5)[0],
            "likelihood_change": 100.0 * (_exceedance_props(fac, threshold, 0.5)[0] /
                                          _exceedance_props(cf,  threshold, 0.5)[0] - 1.0),
            "risk_ratio": _exceedance_props(fac, threshold, 0.5)[0] /
                          _exceedance_props(cf,  threshold, 0.5)[0],
            "impact_over_fac": float(np.mean(fac[fac >= threshold])) if np.any(fac >= threshold) else np.nan,
            "impact_over_cf":  float(np.mean(cf [cf  >= threshold])) if np.any(cf  >= threshold) else np.nan,
            "delta_impact_over": (
                (float(np.mean(fac[fac >= threshold])) if np.any(fac >= threshold) else np.nan) -
                (float(np.mean(cf [cf  >= threshold])) if np.any(cf  >= threshold) else np.nan)
            )
        }
    }
    return out

def skew_fit_bootstrap(x, B=1000, seed=123):
    """
    Nonparametric bootstrap of skew-normal parameters and fit-based median.
    Returns arrays of (a, loc, scale, median).
    """
    x = _clean_array(x); n = x.size
    if n < 3:
        raise ValueError("Need at least 3 observations to bootstrap skew-normal parameters.")
    rng = np.random.default_rng(seed)
    a_b = np.empty(B); loc_b = np.empty(B); scale_b = np.empty(B); med_b = np.empty(B)
    for b in range(B):
        xb = x[rng.integers(0, n, n)]
        try:
            a, loc, scale = skewnorm.fit(xb)
            if not np.isfinite(scale) or scale <= 1e-12:
                loc = np.mean(xb); scale = np.std(xb, ddof=1) or 1.0; a = 0.0
        except Exception:
            loc = np.mean(xb); scale = np.std(xb, ddof=1) or 1.0; a = 0.0
        a_b[b], loc_b[b], scale_b[b] = a, loc, scale
        med_b[b] = skewnorm.ppf(0.5, a, loc=loc, scale=scale)
    return a_b, loc_b, scale_b, med_b

# ---------- load data ----------
alpha_0 = args.alpha
mean_price_coefficent = price_functions.get_price_coefficent()

df_2010_fit = pd.read_csv(os.path.join(AGRIMATE_DATA_DIR, "world_market_prices_her_2010-fit.csv"))
price_2010_fit = mean_price_coefficent * df_2010_fit[args.price_year].values[0]

# Load data from world_market_prices_her.csv
df = pd.read_csv(os.path.join(AGRIMATE_DATA_DIR, "world_market_prices_her.csv"))
factual = mean_price_coefficent * df[df["type"] == "factual"][args.price_year]
counterfactual = mean_price_coefficent * df[df["type"] == "counterfactual"][args.price_year]

all_values = pd.concat([factual, counterfactual])
bin_width = (all_values.max() - all_values.min()) / 200.0 if all_values.max() > all_values.min() else 1.0 # change bin number given we have a smaller range because of x limit (originally 100)
bins = np.arange(all_values.min(), all_values.max() + bin_width, bin_width)

# ---------- figure ----------
fig, ax = plt.subplots(1, 1, figsize=(6, 4), sharex=True, dpi=600)
usd_p_t = 'USD/ton'

# histograms - dogerblue for the counterfactual climate + policy scenario
ax.hist(factual, bins=bins, weights=100*np.ones_like(factual) / len(factual),
        color='red', alpha=alpha_0, edgecolor=None, label='Factual')
ax.hist(counterfactual, bins=bins, weights=100*np.ones_like(counterfactual) / len(counterfactual),
        color='blue', alpha=alpha_0, edgecolor=None, label='Counterfactual')

# --- skew-normal fit overlays & plug-in metrics ---
sk_fac = plot_skew_fit(ax, factual.values,        bins, 'red',  "Skew-normal (factual)", usd_p_t)
sk_cf  = plot_skew_fit(ax, counterfactual.values, bins, 'blue', "Skew-normal (counterfactual)", usd_p_t)

# default NaNs in case fit fails
a_fac = a_cf = loc_fac = loc_cf = scale_fac = scale_cf = np.nan
med_fac_sk = med_cf_sk = rr_skew_plugin = rr_skew_boot = np.nan
med_fac_sk_ci = med_cf_sk_ci = diff_med_sk_ci = (np.nan, np.nan)
rr_skew_ci = (np.nan, np.nan)

eps = 1e-12
if sk_fac is not None and sk_cf is not None:
    a_fac, loc_fac, scale_fac, med_fac_sk = sk_fac
    a_cf,  loc_cf,  scale_cf,  med_cf_sk  = sk_cf

    # plug-in exceedance probabilities & RR (≥ threshold → survival function)
    p_fac_sk = skewnorm.sf(price_2010_fit, a_fac, loc=loc_fac, scale=scale_fac)
    p_cf_sk  = skewnorm.sf(price_2010_fit, a_cf,  loc=loc_cf,  scale=scale_cf)
    rr_skew_plugin = p_fac_sk / max(p_cf_sk, eps)

    # bootstrap skew-normal params & derived metrics
    Bsk = args.n_boot_skew
    a_fac_b, loc_fac_b, scale_fac_b, med_fac_sk_b = skew_fit_bootstrap(factual.values, B=Bsk, seed=52)
    a_cf_b,  loc_cf_b,  scale_cf_b,  med_cf_sk_b  = skew_fit_bootstrap(counterfactual.values, B=Bsk, seed=53)

    Bpair_sk = min(len(med_fac_sk_b), len(med_cf_sk_b))
    diff_med_sk_b = med_fac_sk_b[:Bpair_sk] - med_cf_sk_b[:Bpair_sk]

    rr_skew_b = np.empty(Bpair_sk)
    for b in range(Bpair_sk):
        pf = skewnorm.sf(price_2010_fit, a_fac_b[b], loc=loc_fac_b[b], scale=max(scale_fac_b[b], eps))
        pc = skewnorm.sf(price_2010_fit, a_cf_b[b],  loc=loc_cf_b[b],  scale=max(scale_cf_b[b],  eps))
        rr_skew_b[b] = pf / max(pc, eps)

    med_fac_sk_ci  = percentile_ci(med_fac_sk_b, 5, 95)
    med_cf_sk_ci   = percentile_ci(med_cf_sk_b,  5, 95)
    diff_med_sk_ci = percentile_ci(diff_med_sk_b, 5, 95)
    rr_skew_boot   = np.median(rr_skew_b)
    rr_skew_ci     = percentile_ci(rr_skew_b, 5, 95)
    
    # Add small tickmarks at median values at base of x-axis
    ax.plot([med_fac_sk], [0], marker='|', markersize=30, color='red', markeredgewidth=1.5, clip_on=True)
    ax.plot([med_cf_sk], [0], marker='|', markersize=30, color='blue', markeredgewidth=1.5, clip_on=True)

# ---------- empirical bootstrap (distribution-based) ----------
paired = False
bs = bootstrap_metrics(
    factual.values,
    counterfactual.values,
    threshold=price_2010_fit,
    n_boot=args.n_boot,
    paired=paired,
    random_state=42,
)

# ---------- annotate ----------
ax.set_ylabel("Frequency (%)", fontsize=LEGEND_AXES_STYLE['font.size'])
ax.set_xlabel(f"Average price ({usd_p_t})", fontsize=LEGEND_AXES_STYLE['font.size'])
ax.set_title("World market wheat price 2011 (Factual policy response)", fontsize=TITLE_STYLE['font.size'], fontweight=TITLE_STYLE['font.weight'], pad=10)

# annotation text box - formatted for top left position
if args.with_2010_fit:
    ax.axvline(price_2010_fit, color='black', linestyle="-", label="2011 impact estimate") # this uses the 2010 inputs from attribution, but is the 2011 impact estimate (originally 2010-fit)
    tt_text = (
        f"2011 RR: {rr_skew_boot:.2f} {_fmt(rr_skew_ci)}\n"
        f"Median change: {np.median(diff_med_sk_b):.2f} {_fmt(diff_med_sk_ci)}"
    )
else:
    tt_text = (
        f"Median change: {np.median(diff_med_sk_b):.2f} {_fmt(diff_med_sk_ci)}"
    )

ax.text(
    0.02, 0.98, tt_text, transform=ax.transAxes,
    va='top', ha='left',
    fontsize=LEGEND_AXES_STYLE['font.size'],
    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=1)
)

if args.with_2010_fit:
    ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.15), 
              handlelength=0.5, columnspacing=1., handletextpad=0.4, fontsize=10)
else:
    ax.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.15), 
              handlelength=0.5, columnspacing=1., handletextpad=0.4, fontsize=10)

ax.xaxis.set_major_locator(MaxNLocator(integer=True))
ax.set_xlim(left=331)

plt.subplots_adjust(hspace=0.02, wspace=0.05, left=0.12, top=0.89, right=0.95, bottom=0.25)

fig.savefig(os.path.join(PLOTS_OUTPUT_DIR, f"3_wm_price_histogram_fac_policy.png"))

# ---------- console summary ----------
print("\nBootstrap summary (percentile 90% CIs) [empirical bootstrap]:")
print(f"median(factual)        = {bs['point']['median_fac']:.3f}   CI {_fmt(bs['ci']['median_fac'])}")
print(f"median(counterfactual) = {bs['point']['median_cf']:.3f}    CI {_fmt(bs['ci']['median_cf'])}")
print(f"Δ median               = {bs['point']['delta_median']:.3f} CI {_fmt(bs['ci']['delta_median'])}")

# ---------- CSV export (empirical + skew-normal only) ----------
out_csv = os.path.join(DATA_OUTPUT_DIR, f"wm_price_{args.price_year}_bootstrap_summary.csv")
with open(out_csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["metric","point","ci_low","ci_high"])

    # empirical bootstrap
    for k in ["median_fac","median_cf","delta_median"]:
        w.writerow([k, bs["point"][k], bs["ci"][k][0], bs["ci"][k][1]])

    # skew-normal fit (if available)
    w.writerow(["skew_median_fac", med_fac_sk, med_fac_sk_ci[0], med_fac_sk_ci[1]])
    w.writerow(["skew_median_cf",  med_cf_sk,  med_cf_sk_ci[0],  med_cf_sk_ci[1]])
    w.writerow(["skew_median_diff",
                np.median(diff_med_sk_b) if np.isfinite(med_fac_sk) and np.isfinite(med_cf_sk) else np.nan,
                diff_med_sk_ci[0], diff_med_sk_ci[1]])

print("Wrote:", out_csv)
