import pickle
import numpy as np
import os
from scipy.stats import norm
import scipy.stats
import random
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

from folder_settings import PLOTS_OUTPUT_DIR, DATA_OUTPUT_DIR
from folder_settings import TOTAL_FAC_CF_PATH, SPRING_FAC_CF_PATH, WINTER_FAC_CF_PATH
from folder_settings import LEGEND_AXES_STYLE, TITLE_STYLE

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

# Simulation color and label mappings
SIM_STYLES = {
	'historical': {'color': 'red', 'label': 'Factual'},
	'hist-nat': {'color': 'blue', 'label': 'Counterfactual'}
}
SIMULATIONS = ['historical', 'hist-nat']

def bootstrap_fit(data, n_bootstrap=1000, seed=42): #seed is set to 42 for reproducibility
	"""Perform bootstrap fitting of normal distributions."""
	random.seed(seed)
	bootstrapped_fits = []
	data_list = list(data)
	n = len(data_list)
	
	for _ in range(n_bootstrap):
		indices = [random.choice(range(n)) for _ in range(n)]
		sample = [data_list[i] for i in indices]
		bootstrapped_fits.append(norm.fit(sample)[:])
	
	return bootstrapped_fits

def calculate_risk_ratio(factual_dist, counterfactual_dist, threshold, gev_fits, gev_fits_bootstrapped):
	"""Calculate Risk Ratio (RR) with confidence intervals."""
	# Best estimate
	cdf_fac = norm.cdf(threshold, *gev_fits['historical'])
	cdf_cf = norm.cdf(threshold, *gev_fits['hist-nat'])
	RR_q = cdf_fac / cdf_cf
	
	# Bootstrap confidence intervals
	RR_bootstrap = []
	for i in range(len(gev_fits_bootstrapped['historical'])):
		cdf_fac_boot = norm.cdf(threshold, *gev_fits_bootstrapped['historical'][i])
		cdf_cf_boot = norm.cdf(threshold, *gev_fits_bootstrapped['hist-nat'][i])
		RR_bootstrap.append(cdf_fac_boot / cdf_cf_boot)
	
	RR_bootstrap = np.array(RR_bootstrap)
	
	# Calculate 5-95 percentile range
	range_min = np.percentile(RR_bootstrap, 5)
	range_max = np.percentile(RR_bootstrap, 95)
	
	# Format string
	if RR_q == np.inf:
		str_rr = "inf"
	elif np.isnan(RR_q):
		str_rr = str(RR_q)
	else:
		if range_max == np.inf:
			str_rr = f"{RR_q:.2f} [{range_min:.2f}-inf]"
		else:
			str_rr = f"{RR_q:.2f} [{range_min:.2f}-{range_max:.2f}]"
	
	return RR_q, str_rr

def create_panel_plot(combined_pickle_path, spring_pickle_path, winter_pickle_path, output_path, yr=2010):
	"""Create a panel plot."""
	print(f"\nCreating panel plot for year {yr}...")
	
	# Create figure with 1x3 grid
	fig = plt.figure(figsize=(12, 4))
	gs = fig.add_gridspec(1, 3, height_ratios=[1], width_ratios=[1, 1, 1], hspace=0.3, wspace=0.25, bottom=0.2)
	
	axes_dict = {
		'combined': (fig.add_subplot(gs[0, 0]), combined_pickle_path, 'a) Combined wheat (spring + winter)'),
		'spring': (fig.add_subplot(gs[0, 1]), spring_pickle_path, 'b) Spring wheat'),
		'winter': (fig.add_subplot(gs[0, 2]), winter_pickle_path, 'c) Winter wheat')
	}
	
	# Store handles and labels for shared legend
	legend_handles = []
	legend_labels = []
	
	for crop_type, (ax, pickle_path, title) in axes_dict.items():
		print(f"  Processing {crop_type}...")
		
		# Load pickle file
		with open(pickle_path, 'rb') as fop:
			datadic_pkl = pickle.load(fop)
		
		# Extract distribution data
		distr_myyrtp_dic = {}
		
		if crop_type == 'combined':
			# Combined wheat has different structure (arrays, not nested dicts)
			for sim in SIMULATIONS:
				distr_myyrtp_dic[sim] = np.concatenate([datadic_pkl['production_cmip'][ens][sim] 
				                                         for ens in datadic_pkl['production_cmip'].keys()])
		else:
			# Individual crops have nested structure with year keys
			for sim in SIMULATIONS:
				distr_myyrtp_dic[sim] = np.concatenate([datadic_pkl['production_cmip'][ens][sim][yr] 
				                                         for ens in datadic_pkl['production_cmip'].keys()])
		
		# Fit normal distributions and bootstrap
		gev_fits = {sim: norm.fit(distr_myyrtp_dic[sim])[:] for sim in SIMULATIONS}
		gev_fits_bootstrapped = {sim: bootstrap_fit(distr_myyrtp_dic[sim]) for sim in SIMULATIONS}
		
		# Get observed and fitted values
		yr_index = list(datadic_pkl['YEARS_tp_cropmodel']).index(yr)
		if crop_type == 'combined':
			yobs_special = datadic_pkl['production_obs'][yr_index]
			ymod_special = datadic_pkl['production_w5e5'][yr_index]
		else:
			yobs_special = datadic_pkl['production_obs'][yr][yr_index]
			ymod_special = datadic_pkl['production_w5e5'][yr][yr_index]
		
		# Calculate RR
		_, str_rrGEV = calculate_risk_ratio(distr_myyrtp_dic['historical'], 
		                                     distr_myyrtp_dic['hist-nat'], 
		                                     ymod_special, gev_fits, gev_fits_bootstrapped)
		
		# Plot histograms
		for sim in SIMULATIONS:
			style = SIM_STYLES[sim]
			_, _, patches = ax.hist(distr_myyrtp_dic[sim], label=style['label'], 
			                        alpha=0.5, color=style['color'], density=True, bins=30)
			if crop_type == 'combined' and len(legend_handles) < 2:
				legend_handles.append(patches[0])
				legend_labels.append(style['label'])
			
			# Plot mean line
			mean_val = np.nanmean(distr_myyrtp_dic[sim])
			ax.plot([mean_val, mean_val], [0, ax.get_ylim()[1]/15], color=style['color'], lw=1)
		
		# Add normal fits
		for sim in SIMULATIONS:
			style = SIM_STYLES[sim]
			n, bins, _ = ax.hist(distr_myyrtp_dic[sim], density=True, color=style['color'], alpha=0.0)
			bins_more = np.linspace(bins[0]-1, bins[-1]+1, 1000)
			line = ax.plot(bins_more, norm.pdf(bins_more, *gev_fits[sim]), lw=2, 
			               color=style['color'], label=f'Normal fit ({style["label"]})', alpha=0.5)
			
			if crop_type == 'combined' and len(legend_handles) < 4:
				legend_handles.append(line[0])
				legend_labels.append(f'Normal fit ({style["label"]})')
		
		# Add observed and fitted lines
		obs_line = ax.axvline(yobs_special, label=f'obs, {yr}', color='black', lw=1.5)
		fit_line = ax.axvline(ymod_special, label=f'fit, {yr}', color='black', lw=1.5, ls='-.', alpha=0.85)
		
		if crop_type == 'combined' and len(legend_handles) < 6:
			legend_handles.extend([obs_line, fit_line])
			legend_labels.extend([f'obs, {yr}', f'fit, {yr}'])
		
		# Add RR and t-test text
		test_rel = scipy.stats.ttest_rel(distr_myyrtp_dic['historical'], distr_myyrtp_dic['hist-nat'])
		combined_text = f"{yr} RR: {str_rrGEV}\nt: {test_rel[0]:.2f}, p: {test_rel[1]:.2f}"
		ax.text(0.02, 0.98, combined_text, ha='left', va='top', transform=ax.transAxes,
		        fontsize=LEGEND_AXES_STYLE['font.size'], color='black',
		        bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
		
		# Labels and title
		ax.set_xlabel('Production (Mt)', fontsize=LEGEND_AXES_STYLE['font.size'])
		ax.set_ylabel('Relative frequency', fontsize=LEGEND_AXES_STYLE['font.size'])
		ax.set_title(title, fontsize=TITLE_STYLE['font.size'], fontweight=TITLE_STYLE['font.weight'])
		ax.autoscale(enable=True, axis='both', tight=True)
		ax.xaxis.set_major_locator(MultipleLocator(5))
		ax.xaxis.set_major_formatter(FormatStrFormatter('%d'))
	
	# Add shared legend at the bottom center
	fig.legend(legend_handles, legend_labels, loc='lower center', ncol=6, 
	           bbox_to_anchor=(0.5, 0.02), fontsize=LEGEND_AXES_STYLE['font.size'], frameon=False)
	
	# Save figure
	plt.savefig(output_path, dpi=300, bbox_inches='tight')
	plt.close()
	print(f"  Saved panel plot: {output_path}")

if __name__ == "__main__":
	print("\nDone!")
	
	# Create panel plot with combined wheat + spring + winter wheat
	print("\n" + "="*60)
	print("Creating panel plot...")
	print("="*60)
	
	combined_pickle_path = TOTAL_FAC_CF_PATH
	spring_pickle_path = SPRING_FAC_CF_PATH
	winter_pickle_path = WINTER_FAC_CF_PATH
	panel_output_path = os.path.join(PLOTS_OUTPUT_DIR, "1_production_panel_plot_combined_spring_winter_2010.png")
	
	create_panel_plot(combined_pickle_path, spring_pickle_path, winter_pickle_path, panel_output_path, yr=2010)
	
	print("\n" + "="*60)
	print("All processing complete!")
	print("="*60)
