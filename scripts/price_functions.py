import numpy as np
import pandas as pd
import os
from folder_settings import AGRIMATE_DATA_DIR

def get_price_coefficent(year_start = 2007, year_end = 2009,cpi_year_start = 2010, cpi_year_end = 2010 ):
    
    infile = os.path.join(AGRIMATE_DATA_DIR, 'input/historical_hrw_price_based_on_cmo_calendar_year.csv')
    var = 'hrw'
   
    df = pd.read_csv(infile)
    df_cpi = pd.read_csv(os.path.join(AGRIMATE_DATA_DIR, 'input/historical_CPI-U.csv'))
    
    df = df.loc[df['year'] >= year_start].loc[df['year'] <= year_end]
    mean_cpi_wanted_deflated_year = df_cpi.loc[(df_cpi['year'] >= cpi_year_start) & (df_cpi['year'] <= cpi_year_end), 'cpi'].mean()

    df_cpi['cpi'] = 100 * df_cpi['cpi'] / mean_cpi_wanted_deflated_year
    df_cpi = df_cpi.loc[df_cpi['year'] >= year_start].loc[df_cpi['year'] <= year_end]

    df[f'{var} price deflated [$/mt]'] = df[f'{var} price [$/mt]'] / (df_cpi['cpi'] / 100)
    mean_price_coefficent = df.loc[(df['year'] >= year_start) & (df['year'] <= year_end), f'{var} price deflated [$/mt]'].mean()
    return mean_price_coefficent
