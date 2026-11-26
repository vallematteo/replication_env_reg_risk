import pandas as pd #type: ignore
import numpy as np #type: ignore

def compounded_return(x):
   """"
   Compute the compounded return over a period for a sequence of returns.

   Parameters
   ----------
   x : pd.Series or np.ndarray
      Series of returns to transform into comp. at lower frequency.

   Returns the compounded return over the period.

   """
   return (x + 1).prod() - 1

def import_and_preprocess_probabilitydf(probability_df_path, digits=4):
   """
   Compute weighted sum of regulatory stringency: RegStringency_{j,t} = sum_p Relevance_{j,p,t} * RestRatio_{p,t}
   
   Parameters
   ----------
   probability_df_path : str
      Path to the processed probability CSV file (e.g., 4-digit level).
   digits : int or str, optional
      Industry code digit level (default is 4).

   Returns
   -------
   weighted_sum_restratio : pd.DataFrame
      DataFrame with regulatory stringency measures including weighted_sum, standardized, rescaled, and diff versions.
   """
   # 1. Import the probability data
   dfprobabilityprocessed = pd.read_csv(probability_df_path, index_col=0)
   
   # 2. Compute the weighted sum
   weighted_sum_restratio = (dfprobabilityprocessed
        .groupby(['date', 'industry'])
        .apply(lambda x: (x['restratio_2_0'] * x['probability']).sum())
        .reset_index(name=f'weighted_sum_{digits}')
   )
   
   # 3. Add standardized and rescaled versions
   standardized_values = weighted_sum_restratio.groupby('date')[f'weighted_sum_{digits}'].transform(
       lambda x: (x - x.mean()) / x.std()
   )
   rescaled_values = weighted_sum_restratio.groupby('date')[f'weighted_sum_{digits}'].transform(
       lambda x: (x - x.min()) / (x.max() - x.min())
   )
   weighted_sum_restratio[f'rs_weighted_sum_{digits}'] = rescaled_values
   weighted_sum_restratio[f'st_weighted_sum_{digits}'] = standardized_values
   
   # 4. Add difference version
   weighted_sum_restratio[f'weighted_sum_diff_{digits}'] = weighted_sum_restratio.groupby('industry')[f'weighted_sum_{digits}'].diff()
   
   # 5. Rename and clean
   weighted_sum_restratio.rename(columns={'date': 'year_merge', 'industry': f'industry_{digits}'}, inplace=True)
   weighted_sum_restratio.fillna(0, inplace=True)
   
   return weighted_sum_restratio


def import_and_preprocess_assetprices(
   assetprices_path, 
   indexing_unique, 
   permno_to_gvkey, 
   start_year=2002, 
   end_year=2021
):
   """
   Import and preprocess asset prices data for panel regression analysis.
   Matches the exact logic from the original notebook.

   Parameters
   ----------
   assetprices_path : str
      Path to the asset prices CSV file.
   indexing_unique : pd.DataFrame
      DataFrame containing 'gvkey', 'naics3', and 'naics4' columns.
   permno_to_gvkey : dict
      Dictionary mapping permno to gvkey.
   start_year : int, optional
      Start year for filtering the data (default is 2002).
   end_year : int, optional
      End year for filtering the data (default is 2021).

   Returns
   -------
   lhs : pd.DataFrame
      Melted DataFrame with columns: ['date', 'gvkey', 'ret', 'year_merge', 'momentum', 'volatilty', 'industry_3', 'industry_4'].
   assetprices_mon_rets_with_gvkey : pd.DataFrame
      Monthly returns DataFrame with gvkey columns.
   """

   # 1. Load asset prices data
   assetprices = pd.read_csv(assetprices_path, index_col='date')
   assetprices.index = pd.to_datetime(assetprices.index)

   # 2. Ensure columns are integer permnos
   assetprices.columns = assetprices.columns.astype(float).astype(int)

   # 3. Restrict to years of analysis and drop columns with any missing values
   assetprices = assetprices.loc[(assetprices.index.year >= start_year) & (assetprices.index.year <= end_year)]
   assetprices = assetprices.dropna(axis=1)

   # 4. Compute daily returns and resample to monthly compounded returns
   assetprices = assetprices.pct_change()
   assetprices_mon_rets = assetprices.resample('ME').apply(compounded_return)

   # 5. Fill any remaining missing values with zero
   assetprices.fillna(0, inplace=True)

   # 6. Map column names from permno to gvkey
   assetprices_mon_rets_with_gvkey = assetprices_mon_rets.copy()
   assetprices_mon_rets_with_gvkey.columns = assetprices_mon_rets_with_gvkey.columns.map(permno_to_gvkey)

   # 7. Reshape DataFrame to panel shape (melted format)
   lhs = assetprices_mon_rets_with_gvkey.reset_index().melt(
      id_vars=['date'], var_name='gvkey', value_name='ret'
   )
   lhs['date'] = pd.to_datetime(lhs['date'])
   lhs['year_merge'] = lhs['date'].dt.year

   # 8. Add rolling momentum (12-month mean) and volatility (36-month std) by gvkey
   lhs['momentum'] = lhs.groupby('gvkey')['ret'].transform(lambda x: x.rolling(window=12, min_periods=1).mean())
   lhs['volatilty'] = lhs.groupby('gvkey')['ret'].transform(lambda x: x.rolling(window=36, min_periods=1).std())

   # 9. Add industry codes for each gvkey (keep as string initially to match original)
   lhs['industry_3'] = lhs['gvkey'].map(indexing_unique.set_index('gvkey')['naics3'])
   lhs['industry_4'] = lhs['gvkey'].map(indexing_unique.set_index('gvkey')['naics4'])

   return lhs, assetprices_mon_rets_with_gvkey


def import_and_preprocess_emission_data(
   emission_path: str,
   names_path: str,
   gvkeys_in_assetprices: list,
   start_year: int = 2002,
   end_year: int = 2021,
   missing_threshold: float = 0.1
):
   """
   Imports and preprocesses emission data for panel regression analysis.
   Returns data in WIDE format (one column per emission variable) to match original notebook.

   Args:
      emission_path (str): Path to the emission data CSV.
      names_path (str): Path to the column renaming CSV.
      gvkeys_in_assetprices (list): List of gvkeys from assetprices.
      start_year (int): Start year for restriction.
      end_year (int): End year for restriction.
      missing_threshold (float): Max allowed missing ratio per gvkey.

   Returns:
      emission_wide (pd.DataFrame): Wide format emission data with log-transformed values, indexed by ['year_merge', 'gvkey']
      common_gvkeys (list): List of gvkeys common between emission and assetprices data
      env_variables (list): List of emission variable names
   """
   # 1. Assign corresponding names to the variable code used in WRDS
   names_emission = pd.read_csv(names_path, index_col=0)['name'].to_dict()
   scope_emission = pd.read_csv(emission_path, index_col=0).dropna(subset=['gvkey'])
   scope_emission = scope_emission.rename(columns=names_emission)
   
   # 2. Years restriction for the analysis, define columns to remove
   scope_emission = scope_emission[(scope_emission['fiscalyear'] >= start_year) & (scope_emission['fiscalyear'] <= end_year)]
   
   columns_to_remove = [
      'fiscalyear', 'periodenddate', 'gvkey', 'companyname',
      'Absolute: GHG Scope 1 As Reported', 
      'Absolute: GHG Scope 2 Location-based As Reported',
      'Absolute: GHG Scope 2 Market-based As Reported', 
      'Absolute: GHG Scope 3 Downstream Total',
      'Intensity: GHG Scope 3 Downstream Total', 
      'Absolute: GHG Scope 2 Market-based',
      'Intensity: GHG Scope 2 Market-based'
   ]
   env_variables = [col for col in scope_emission.columns if col not in columns_to_remove]

   # 3. Filter gvkeys with too many missing values for scope 1
   emission_pivot = scope_emission.pivot_table(
      index='fiscalyear', columns='gvkey', values='Intensity: GHG Scope 1', aggfunc='first'
   )
   emission_pivot = emission_pivot.loc[(emission_pivot.index >= start_year) & (emission_pivot.index <= end_year)]
   nan_percentage = emission_pivot.isna().mean()
   gvkeys_in_emission = nan_percentage[nan_percentage < missing_threshold].index.tolist()
   gvkeys_in_emission = list(set(gvkeys_in_emission))
   
   # 4. Filter gvkeys, keep the ones in common with the assetprices data
   common_gvkeys = list(set(gvkeys_in_emission) & set(gvkeys_in_assetprices))
   print('common_gvkeys', len(common_gvkeys))
   
   # 5. Create wide format emission data (one column per variable)
   melted_list = []
   for variable in env_variables:
      pivot1 = scope_emission.pivot_table(index='fiscalyear', columns='gvkey', values=variable, aggfunc='first')
      melted = pivot1.reset_index().melt(id_vars='fiscalyear', var_name='gvkey', value_name=variable)
      
      melted.rename(columns={'fiscalyear': 'year_merge'}, inplace=True)
      melted.set_index(['year_merge', 'gvkey'], inplace=True)
      melted = melted.loc[melted.index.get_level_values('gvkey').isin(common_gvkeys)]
      
      # 6. Take the log of the emission variables
      melted[variable] = melted[variable].replace(0, 1)
      melted[variable] = np.log(melted[variable])
      melted_list.append(melted)
   
   # 7. Concatenate all variables into wide format
   emission_wide = pd.concat(melted_list, axis=1)
   
   return emission_wide, common_gvkeys, env_variables


def import_and_preprocess_controls(controls_yr_path, controls_mon_path, permno_to_gvkey):
   """
   Import and preprocess controls data.

   Parameters
   ----------
   controls_yr_path : str
      Path to the yearly controls CSV file.
   controls_mon_path : str
      Path to the monthly controls CSV file.
   permno_to_gvkey : dict
      Dictionary mapping permno to gvkey.

   Returns
   -------
   controls_yr : pd.DataFrame
      Preprocessed yearly controls DataFrame.
   controls_mon : pd.DataFrame
      Preprocessed monthly controls DataFrame.
   """
   # Import controls data
   controls_yr = pd.read_csv(controls_yr_path)
   controls_mon = pd.read_csv(controls_mon_path)

   # Drop unnecessary columns from controls_yr
   cols_to_drop = ['indfmt', 'popsrc', 'consol', 'curcd', 'datafmt', 'costat']
   controls_yr = controls_yr.drop(columns=[col for col in cols_to_drop if col in controls_yr.columns], errors='ignore')

   # Rename columns for merging
   controls_yr = controls_yr.rename(columns={'fyear': 'year_merge'})

   # Feature engineering for controls_yr
   controls_yr['capx/total_assets'] = controls_yr['capx'] / controls_yr['total_assets_at']
   controls_yr['ppe/total_assets'] = controls_yr['property_plant_equip_ppent'] / controls_yr['total_assets_at']
   controls_yr = controls_yr.replace([np.inf, -np.inf], np.nan)
   controls_yr['asset_growth'] = controls_yr['total_assets_at'].groupby(controls_yr['gvkey']).pct_change()
   controls_yr['sales_growth'] = controls_yr['sales_turnover'].groupby(controls_yr['gvkey']).pct_change()
   controls_yr[['log(sales)', 'log(total_assets_at)']] = np.log(
      controls_yr[['sales_turnover', 'total_assets_at']].replace(0, 1)
   )

   # Preprocess controls_mon
   controls_mon['public_date'] = pd.to_datetime(controls_mon['public_date'])
   controls_mon['permno'] = controls_mon['permno'].map(permno_to_gvkey)
   controls_mon = controls_mon.rename(columns={'permno': 'gvkey', 'public_date': 'date'})

   return controls_yr, controls_mon


def merge_all_data(lhs, weighted_sum_3, weighted_sum_4, controls_mon, controls_yr, emission_wide):
   """
   Merge all data sources into final panel DataFrame.
   
   Parameters
   ----------
   lhs : pd.DataFrame
      Left-hand side data with returns, momentum, volatility, and industry codes.
   weighted_sum_3 : pd.DataFrame
      3-digit regulatory stringency measures.
   weighted_sum_4 : pd.DataFrame
      4-digit regulatory stringency measures.
   controls_mon : pd.DataFrame
      Monthly control variables.
   controls_yr : pd.DataFrame
      Yearly control variables.
   emission_wide : pd.DataFrame
      Wide-format emission data.
   
   Returns
   -------
   pd.DataFrame
      Merged panel DataFrame.
   """
   # Merge regulatory stringency at 3-digit level
   df = lhs.merge(weighted_sum_3, on=['year_merge', 'industry_3'], how='left')
   
   # Clean industry_4 codes and merge 4-digit regulatory stringency
   df['industry_4'] = df['industry_4'].str.replace('.', '').astype(int)
   df = df.merge(weighted_sum_4, on=['year_merge', 'industry_4'], how='left')
   
   # Sort and filter
   df = df.sort_values(by=['gvkey', 'year_merge'])
   df = df.loc[~df['weighted_sum_3'].isna()]
   
   # Merge monthly controls (no lag applied here)
   df = df.merge(
      controls_mon[['gvkey', 'date', 'bm', 'de_ratio', 'roa']], 
      on=['gvkey', 'date'], 
      how='left'
   )
   
   # Merge yearly controls
   df = df.merge(
      controls_yr[['gvkey', 'year_merge', 'log(total_assets_at)', 'log(sales)', 
                  'capx/total_assets', 'ppe/total_assets', 'asset_growth', 'sales_growth']], 
      on=['gvkey', 'year_merge'], 
      how='left'
   )
   
   # Merge emission data (yearly)
   df = df.merge(emission_wide, on=['gvkey', 'year_merge'], how='left')
   
   return df


def shift_yearly_variables(df, emission_cols):
   """
   Shift all yearly variables by 12 months (1 year lag).
   
   Parameters
   ----------
   df : pd.DataFrame
      Panel DataFrame with yearly variables.
   emission_cols : list
      List of emission variable column names.
   
   Returns
   -------
   pd.DataFrame
      DataFrame with shifted yearly variables.
   """
   yearly_cols = [
      # 3-digit regulatory stringency
      'weighted_sum_3', 'rs_weighted_sum_3', 'st_weighted_sum_3', 'weighted_sum_diff_3',
      # 4-digit regulatory stringency
      'weighted_sum_4', 'rs_weighted_sum_4', 'st_weighted_sum_4', 'weighted_sum_diff_4',
      # Yearly controls
      'log(total_assets_at)', 'log(sales)', 
      'capx/total_assets', 'ppe/total_assets', 'asset_growth', 'sales_growth'
   ] + emission_cols
   
   # Filter to only existing columns
   existing_cols = [col for col in yearly_cols if col in df.columns]
   
   # Shift by 12 months grouped by firm
   df[existing_cols] = df.groupby('gvkey')[existing_cols].shift(12)
   
   return df


def clean_panel_data(df):
   """
   Clean panel data: remove duplicates, handle infinities, fill missing values.
   
   Steps:
   1. Drop duplicate (gvkey, date) pairs
   2. Set multi-index
   3. Replace infinities with NaN
   4. Forward-fill and back-fill missing values by firm
   5. Fill remaining NaN with 0
   
   Parameters
   ----------
   df : pd.DataFrame
      Raw panel DataFrame.
   
   Returns
   -------
   pd.DataFrame
      Cleaned panel DataFrame indexed by ['gvkey', 'date'].
   """
   df = (df
      .drop_duplicates(subset=['gvkey', 'date'], keep='first')
      .set_index(['gvkey', 'date'])
      .replace([np.inf, -np.inf], np.nan)
      .reset_index()
      .groupby('gvkey', group_keys=False)
      .apply(lambda group: group.ffill().bfill())
      .fillna(0)
      .set_index(['gvkey', 'date'])
   )
   
   return df


def print_data_summary(df, stage='FINAL'):
   """
   Print panel data dimensions summary.
   
   Parameters
   ----------
   df : pd.DataFrame
      Panel DataFrame with multi-index ['gvkey', 'date'].
   stage : str, optional
      Label for the data processing stage (default is 'FINAL').
   """
   n_firms = df.index.get_level_values('gvkey').nunique()
   n_periods = df.index.get_level_values('date').nunique()
   print(f'{stage} CS dimension: {n_firms}, TS dimension: {n_periods}')