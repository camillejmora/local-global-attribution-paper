# Codes to reproduce the plots for the manuscript

This repository contains the codes to produce the plots and processed data published in the manuscript "Global food security implications from local wheat production failure in Russia attributed to anthropogenic climate change". The code to produce the yield modelling, climate change attribution, and *Agrimate* model results is available in other repositories (See Code Availability section of the manuscript). 

The repository contains: 
- /scripts
Users are recommended to review the "folder_settings.py" file to see the datapaths and structure of the repo. 

  --> /supplementary 

- /data (contains output data from the modelling steps used in the plots)

  --> /agrimate 

  --> /attribution

  --> /yield model

  --> /other (contains other data used to produce plots)

- /results (contains the plots in the manuscript and any plotting data outputs)

  --> /plots

  --> /data

For more information about using this repository please contact camillejmora. 

*Notes* 
1) The .pkl files are available upon request and will be publicly accessible once the manuscript is published. This affects the following .py file: scripts/1_production_panel_plot_combined_spring_winter_2010.py. 

2) The wheat production data from Russia's statistical agency (Rosstat) is publicly unavailable. Users are recommended to contact Rosstat for access. This affects the following .py files: scripts/supplementary/wheat_dataset_comparison.py & scripts/supplementary/panel_plot_production_anomalies_export_change.py & scripts/2_avg_wheat_production_rr.py.

3) ERA5 reanalysis data is available to download from https://cds.climate.copernicus.eu/datasets/derived-era5-single-levels-daily-statistics. Users wishing to produce the anomaly plot: /Users/cmor7802/repos/local-global-attribution-paper/scripts/supplementary/panel_plot_temperature_anomaly_plot.ipynb should download this data. It is also recommended that this code is run on a machine (HPC) with larger resources. 

References: 
**Yield modelling approach**: Romanovska, P., Undorf, S., Schauberger, B., Duisenbekova, A., & Gornott, C. (2024). Human-induced climate change has decreased wheat production in northern Kazakhstan. Environmental Research: Climate, 3(3), 031005. https://doi.org/10.1088/2752-5295/ad53f7

**Climate change impact attribution method**: Sabine Undorf, L Jansen, P Romanovska, B Schauberger, and C Gornott. LINKING CLIMATE CHANGE TO AGRICULTURAL PRODUCTION LOSS. In The Impact of Disasters on Agriculture and Food Security 2023 – Avoiding and reducing losses through investment in resilience. Flagship report by the FAO. FAO, Rome, Italy, 10 2023. https://openknowledge.fao.org/items/cd76116f-0269-43e4-8146-d912329f411c

***Agrimate* model**: Kuhla, K., Kubiczek, P., & Otto, C. (2025). Understanding agricultural market dynamics in times of crisis: The dynamic agent-based network model Agrimate. Ecological Economics, 231, 108546. https://doi.org/10.1016/j.ecolecon.2025.108546