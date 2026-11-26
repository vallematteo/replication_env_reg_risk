import numpy as np #type: ignore
import pandas as pd #type: ignore
import os
import statsmodels.api as sm
from sklearn.linear_model import LassoCV, RidgeCV
import matplotlib.pyplot as plt
from pandas.tseries.offsets import MonthEnd
import matplotlib.dates as mdates
from matplotlib.patches import Ellipse
from datetime import timedelta

all_possible_factors = [ 
   'Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'Mom',
   'oil_ret','R_MKT', 'R_ME', 'R_IA', 'R_ROE', 'R_EG',]
# create the color map
original_cmap = plt.colormaps['tab20b']
color_palette = original_cmap(np.linspace(0.2, 1, len(all_possible_factors)))
factor_color_map = dict(zip(all_possible_factors, color_palette))


###### Helper functions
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


def calculate_weighted_sum(prob, suffix):
   """
   RegStringency for one industry-digit level: for each year and industry, the sum over
   documents of the restriction ratio weighted by the document-industry probability.

   Parameters
   ----------
   prob : pd.DataFrame
      A RegData extract with columns `date`, `industry`, `probability`, `restratio_2_0`.
   suffix : str
      Industry digit level, '3' or '4', used to name the output columns.

   Returns
   -------
   pd.DataFrame
      Columns `date`, `industry_{suffix}`, `weighted_sum_{suffix}`.
   """
   weighted_sum_restratio = (prob
      .groupby(['date', 'industry'])
      .apply(lambda x: (x['restratio_2_0'] * x['probability']).sum())
      .reset_index(name=f'weighted_sum_{suffix}')
   )
   weighted_sum_restratio.rename(columns={'industry': f'industry_{suffix}'}, inplace=True)
   return weighted_sum_restratio


def build_hl_portfolio(assetprices_path, indexing_path, dfprob_path,
                       start_year=1974, end_year=2021):
   """
   Construct the RegStringencyHL long-short portfolio from the raw daily price panel.

   This is the procedure that produced asset_data/HL_portfolio.csv. Firms are sorted
   each July into RegStringency quintiles and the portfolio is the equal-weighted return
   of the lowest quintile minus the highest.

   Every path is a required argument: the series depends on which price extract is used,
   so there is no default.

   Steps
   -----
   1. Daily prices to monthly compounded returns.
   2. Map permno to gvkey; permnos that do not link are dropped, and where several
      permnos map to one gvkey only the first is kept.
   3. Reshape to long form and attach the 3- and 4-digit NAICS codes and RegStringency.
   4. Drop firms with no 4-digit RegStringency value.
   5. Shift RegStringency forward 7 months, so the July sort uses the value published
      before the formation date.
   6. Each July, cut the cross-section into 5 quintiles on the shifted RegStringency and
      hold that assignment for the following twelve months.
   7. Average returns within each quintile; `hl_4` is quintile 0 minus quintile 4.

   Parameters
   ----------
   assetprices_path : str
      Wide daily price panel, `date` index and one column per permno.
   indexing_path : str
      permno - gvkey - NAICS link table (asset_data/indexing.csv).
   dfprob_path : str
      RegData 4-digit extract (epa_data/dfprobabilityprocessed4digit.csv).
   start_year, end_year : int, optional
      First and last July in which the quintiles are formed.

   Returns
   -------
   ret_ptf_hl_4 : pd.DataFrame
      Monthly quintile returns plus the `hl_4` long-short column.
   july_dates_estimation : list
      The July dates present in the panel, used as expanding-window estimation dates.
   assetprices_long : pd.DataFrame
      The firm-month panel the portfolio was formed from, indexed by ('date', 'gvkey').
   """
   # 1. Daily prices to monthly compounded returns.
   assetprices = pd.read_csv(assetprices_path, index_col='date')
   assetprices.index = pd.to_datetime(assetprices.index)
   assetprices.columns = pd.to_numeric(assetprices.columns, errors='coerce').astype(int)
   assetprices = assetprices.pct_change()
   assetprices = assetprices.resample('ME').apply(compounded_return)

   # 2. RegStringency and the identifier map.
   dfprob = pd.read_csv(dfprob_path, index_col=0)
   weighted_sum_restratio_4 = calculate_weighted_sum(dfprob, '4')
   weighted_sum_restratio_4.rename(columns={'date': 'year'}, inplace=True)

   indexing = pd.read_csv(indexing_path, index_col=0)
   indexing['naics4'] = indexing['naics'].apply(lambda x: str(x)[:4])
   indexing['permno'] = indexing['permno'].astype(int)
   indexing['naics4'] = indexing['naics4'].str.replace('.', '').astype(int)
   permno_to_gvkey = indexing.set_index('permno')['gvkey'].to_dict()

   # 3. permno -> gvkey; unlinked permnos and repeated gvkeys are dropped.
   mapped = assetprices.columns.to_series().map(permno_to_gvkey.get)
   keep = mapped.notna()
   assetprices = assetprices.loc[:, keep]
   assetprices.columns = mapped[keep].astype(int).values
   assetprices = assetprices.loc[:, ~assetprices.columns.duplicated()]

   # 4. Long form, with industry codes and RegStringency attached.
   assetprices_long = assetprices.stack().to_frame(name='ret')
   assetprices_long.index.names = ['date', 'gvkey']
   assetprices_long.reset_index(inplace=True)
   assetprices_long = assetprices_long.merge(
      indexing[['gvkey', 'naics3', 'naics4']], on='gvkey', how='left')
   assetprices_long['year'] = assetprices_long['date'].dt.year
   assetprices_long = assetprices_long.merge(
      weighted_sum_restratio_4[['year', 'industry_4', 'weighted_sum_4']],
      left_on=['year', 'naics4'], right_on=['year', 'industry_4'], how='left')

   assetprices_long.dropna(subset=['weighted_sum_4'], inplace=True)
   assetprices_long.set_index(['date', 'gvkey'], inplace=True)
   assetprices_long.drop(['industry_3', 'industry_4'], axis=1, inplace=True, errors='ignore')

   # 5. The July sort uses the RegStringency published before formation.
   assetprices_long['weighted_sum_4_shifted'] = (
      assetprices_long.groupby('gvkey')['weighted_sum_4'].shift(7).fillna(0))
   assetprices_long = assetprices_long[~assetprices_long.index.duplicated(keep='first')]

   # 6. Quintiles formed every July and held for the following twelve months.
   assetprices_long['quintile_weighted_sum_4_shifted'] = np.nan
   dates = assetprices_long.index.get_level_values('date')
   for year in range(start_year, end_year + 1):
      selection = assetprices_long[(dates.year == year) & (dates.month == 7)]
      if selection.empty:
         continue
      quintile_map = pd.qcut(selection['weighted_sum_4_shifted'], 5,
                             labels=False, duplicates='drop')
      gvkey_to_quintile = pd.Series(quintile_map.values,
                                    index=selection.index.get_level_values('gvkey'))
      period = (dates.year == year)
      assetprices_long.loc[period, 'quintile_weighted_sum_4_shifted'] = (
         assetprices_long[period].index.get_level_values('gvkey').map(gvkey_to_quintile))

   # 7. Quintile means, and the long-short leg.
   ret_ptf_hl_4 = (assetprices_long
      .groupby(['date', 'quintile_weighted_sum_4_shifted'])['ret'].mean()
      .reset_index()
      .pivot(index='date', columns='quintile_weighted_sum_4_shifted', values='ret'))
   ret_ptf_hl_4['hl_4'] = ret_ptf_hl_4[0] - ret_ptf_hl_4[4]

   july_dates_estimation = [d for d in
                            assetprices_long.index.get_level_values('date').unique().tolist()
                            if d.month == 7]

   return ret_ptf_hl_4, july_dates_estimation, assetprices_long


def import_factors_and_climate_index(frequency="monthly", start_year: int = 1973, end_year: int = 2021):
    """
    Load the Fama-French 5 factors, trimmed to [start_year, end_year].

    Only the market excess return ('Mkt-RF') is used in the analysis, as the control
    in the climate/regulation index regressions (Tables 5 and 9).

    Parameters:
        frequency: 'monthly' or 'daily'

    Returns:
        ff5: DataFrame of FF5 returns (in decimals), indexed by date
    """
    if frequency == "monthly":
        ff5_path = 'asset_data/F-F_Research_Data_5_Factors_2x3.csv'
        date_fmt = '%Y%m'
    elif frequency == "daily":
        ff5_path = 'asset_data/F-F_Research_Data_5_Factors_2x3_daily.csv'
        date_fmt = '%Y%m%d'
    else:
        raise ValueError("frequency must be 'monthly' or 'daily'")

    ff5 = pd.read_csv(ff5_path)
    ff5.set_index('date', inplace=True)
    ff5.index = pd.to_datetime(ff5.index, format=date_fmt)
    ff5 = ff5 / 100

    if frequency == "monthly":
        ff5.index = ff5.index + MonthEnd(0)

    mask = (ff5.index.year >= int(start_year)) & (ff5.index.year <= int(end_year))
    return ff5.loc[mask]


def monthly_to_yearly_returns(df, end_month=7):
    """
    Convert monthly returns to yearly compounded returns.
    Each year's return is computed by compounding 12 months ending at end_month.
    
    Parameters
    ----------
    df : pd.DataFrame or pd.Series
        DataFrame or Series with monthly returns, indexed by date.
    end_month : int, default=7
        The ending month for the annual period (e.g., 7 for July year-end).
    
    Returns
    -------
    pd.DataFrame or pd.Series
        Yearly compounded returns, with one observation per year at the end_month.
    """
    if isinstance(df, pd.Series):
        df = df.to_frame()
        was_series = True
    else:
        was_series = False
    
    # Create year groups based on the end_month
    # For end_month=7 (July), the year runs from Aug of previous year to July of current year
    df = df.copy()
    df['year'] = df.index.year
    df.loc[df.index.month < end_month, 'year'] -= 1
    
    # Group by fiscal year and compound returns
    yearly_returns = df.groupby('year').apply(
        lambda x: compounded_return(x.iloc[:, :-1])  # exclude fiscal_year column
    )
    
    # Create the date index (last day of end_month for each year)
    yearly_returns.index = pd.to_datetime(
        yearly_returns.index.astype(str) + f'-{end_month:02d}',
        format='%Y-%m'
    ) + pd.offsets.MonthEnd(0)
    
    if was_series:
        return yearly_returns.iloc[:, 0]
    return yearly_returns


### Mimicking portfolio analysis functions

def estimate_analyze_mimicking_ptf(
    target_returns_df,
    target_col,
    factor_returns_df,
    factor_cols,
    estimation_dates,
    method,
    factor_name_map,
    fully_invested = False,
    verbose = False,
    add_constant: bool = True,
    year_cutoff = 2000,
    region_of_interest = 'Before',
    ):
    """
        Estimate Equation 3 using expanding window regression on annualized returns.
        Estimate Equation 4.
        
        Workflow:
        1. Convert monthly returns to yearly (July year-end) for estimation
        2. Run expanding window regression (OLS, WLS_EWMA, Lasso, Ridge)
        3. Calculate portfolio weights from coefficients (normalized if fully_invested=True)
        4. Compute monthly OOS returns (1983-2021)
        5. Evaluate performance 
        
        Args:
            target_returns_df (pd.DataFrame): Target returns (monthly), e.g., RegStringencyHL_t.
            target_col (str): Target column name.
            factor_returns_df (pd.DataFrame): Factor returns (monthly).
            factor_cols (list): Factor column names to use.
            estimation_dates (list): Dates for end of each estimation window (typically July).
            method (str): 'OLS', 'WLS_EWMA[_lambda]', 'Lasso', or 'Ridge'.
            fully_invested (bool): Normalize weights to sum to 1.
            factor_name_map (dict): Factor string to display name mapping.
            verbose (bool): Print detailed statistics. Default: False.
            add_constant (bool): Add constant in estimation (excluded from weights). Default: True.
            year_cutoff (int): Year to split analysis regions. Default: 2000.
            region_of_interest (str): 'Before', 'After', or 'All'. Default: 'Before'.
            
        Returns:
            tuple: (performance_stats dict, monthly_weights DataFrame, monthly_returns DataFrame)
                performance_stats includes: avg_rsq, avg_mse, avg_mon_exc_rets, t_stat, 
                sharpe_ratio, msfe, mda, rsq (Eq.4), coeff_eq4, t_stat_eq4.
        
        Notes:
            - Returns scaled by 1000 for numerical stability
    """
    # model naming
    factor_cols_str = ', '.join(factor_cols)
    factor_model_name = factor_name_map.get(factor_cols_str, factor_cols_str)

    # expanding window estimation
    beginning_date = estimation_dates[0]
    betas = []
    rsq = []
    mses = []
    estimation_dates_list = []
    # Convert monthly returns to yearly compounded returns
    target_returns_yearly = monthly_to_yearly_returns(target_returns_df[[target_col]], end_month=7)
    factor_returns_yearly = monthly_to_yearly_returns(factor_returns_df[factor_cols], end_month=7)

    for i, t in enumerate(estimation_dates[10:-1]): # first estimation with 10 observations (last one removed)
        # Estimation is on a expanding window starting from 10yrs
        # annualized returns
        date_range_mask = (target_returns_yearly.index >= beginning_date) & (target_returns_yearly.index <= t)
        date_range_mask_factors = (factor_returns_yearly.index >= beginning_date) & (factor_returns_yearly.index <= t)

        y = target_returns_yearly.loc[date_range_mask, target_col]
        x = factor_returns_yearly.loc[date_range_mask_factors, factor_cols]

        common_index = y.index.intersection(x.index)
        y = y.loc[common_index] * 1000
        x = x.loc[common_index] * 1000
        
        if not y.empty and not x.empty:
            n_samples = len(y)
            cv_eff = min(5, max(2, n_samples // 2)) # adapt cv to the sample size
            
            # Different treatment of models estimated with statsmodels and sklearn
            if method == 'OLS':
                x_reg = sm.add_constant(x, has_constant='add')
            else:
                # For sklearn methods, do NOT add an explicit constant column, sklearn fit intercept internally
                x_reg = x.copy()

            if method.startswith('WLS_EWMA'):
                # Parse lambda from method name (e.g., 'WLS_EWMA_0.95')
                if '_' in method:
                    parts = method.split('_')
                    if len(parts) >= 3:
                        ewma_lambda = float(parts[2])
                    else:
                        ewma_lambda = 0.95  # default
                else:
                    ewma_lambda = 0.95

                n_obs = len(y)
                # Create EWMA weights: more recent obs have higher weight
                # weights[i] = (1 - lambda) * lambda^(n-1-i) for i = 0, ..., n-1
                weights = np.array([ (ewma_lambda ** (n_obs - i)) for i in range(n_obs)])
                # Add constant for WLS
                x_reg = sm.add_constant(x, has_constant='add')

                # Fit WLS model
                wls_model = sm.WLS(y, x_reg, weights=weights).fit()
                params = wls_model.params.values
                residuals = wls_model.resid.values
                estimated_params = params[1:] if add_constant else params
                r_squared = wls_model.rsquared
                
                    
            elif method == 'OLS':
                # estimate the parameters
                model = sm.OLS(y, x_reg).fit()
                params = model.params.values
                residuals = model.resid.values
                estimated_params = params[1:] if add_constant else params

                
            elif method == 'Lasso':
                lasso_model = LassoCV(cv=cv_eff, fit_intercept=True, verbose=False, n_jobs=-1, max_iter=10000).fit(x_reg, y)
                # sklearn keeps the intercept out of coef_, so add_constant does not apply here
                estimated_params = lasso_model.coef_
                residuals = y - lasso_model.predict(x_reg)
                
            elif method == 'Ridge':                
                ridge_model = RidgeCV(cv=cv_eff, fit_intercept=True, scoring = 'neg_mean_squared_error').fit(x_reg, y)
                # sklearn keeps the intercept out of coef_, so add_constant does not apply here
                estimated_params = ridge_model.coef_
                residuals = y - ridge_model.predict(x_reg)
                        
            if method.startswith('WLS_EWMA'):
                pass
            else:
                ss_res = np.sum(residuals**2)
                ss_tot = np.sum((y.values - np.mean(y.values))**2)
                r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
            
            rsq.append(r_squared)

            mse = np.mean((residuals / 1000)**2) 
            mses.append(mse)
            #print('r_squared', r_squared)
            beta_row = {'date': t}
            estimation_dates_list.append(t)
            beta_row.update(dict(zip(factor_cols, estimated_params))) #no constant for the weights calculation
            betas.append(beta_row)

    # 2. Calculate the relevant statistics for Equation 3 (Table 4)
    rsq_series = pd.Series(rsq, index=estimation_dates_list)
    mse_series = pd.Series(mses, index=estimation_dates_list)

    if region_of_interest == 'Before':
        filtered_rsq = rsq_series[rsq_series.index.year < year_cutoff]
        filtered_mse = mse_series[mse_series.index.year < year_cutoff]
    elif region_of_interest == 'After':
        filtered_rsq = rsq_series[rsq_series.index.year > year_cutoff]
        filtered_mse = mse_series[mse_series.index.year > year_cutoff]
    else:
        # If 'All' or no filter, use everything
        filtered_rsq = rsq_series
        filtered_mse = mse_series
    
    avg_rsq = filtered_rsq.mean()
    avg_mse = filtered_mse.mean()

    # 3. Calculate Mimicking Portfolio Weights: mimic_ptf_weights_mon (normalize if required)
    betas_df = pd.DataFrame(betas).set_index('date')
    if fully_invested:
        row_sums = betas_df.sum(axis=1)
        zero_sum_mask = (row_sums == 0)
        # if estimated coefficients are zeros
        if (row_sums.iloc[6:] == 0).any(): # don't check the first 5 rolling window length of the first estimation
            n_zero = int(zero_sum_mask.iloc[6:].sum())
            print(f"Warning: {n_zero} estimation window(s) have betas summing to zero. Setting weights to 0 for those periods.")

            row_sums = np.abs(row_sums)
            mimic_ptf_weights_yr = betas_df.copy()
            # non-zero rows are normalized
            mimic_ptf_weights_yr.loc[~zero_sum_mask] = betas_df.loc[~zero_sum_mask].div(row_sums[~zero_sum_mask], axis=0)
            # zero rows are set to zero
            mimic_ptf_weights_yr.loc[zero_sum_mask] = 0.0
        else:
            mimic_ptf_weights_yr = betas_df.div(row_sums, axis=0)
    else:
        mimic_ptf_weights_yr = betas_df
    
    # reindex to monthly frequency: mimic_ptf_weights_mon
    mimic_ptf_weights_mon = mimic_ptf_weights_yr.reindex(target_returns_df.index, method='ffill')
    mimic_ptf_weights_mon_shifted = mimic_ptf_weights_mon.shift(1)
    # 4. Calculate Mimicking Portfolio Returns
    #locate the factor returns corresponding to that period
    factor_returns_period = factor_returns_df.loc[
        (factor_returns_df.index.year >= 1983) & (factor_returns_df.index.year <= 2021)
        , factor_cols]
    
    common_cols = mimic_ptf_weights_mon_shifted.columns.intersection(factor_returns_period.columns)
    mimic_ptf_returns_mon = (mimic_ptf_weights_mon_shifted[common_cols] * factor_returns_period[common_cols]).sum(axis=1)
    mimic_ptf_returns_mon = mimic_ptf_returns_mon.loc[
        (mimic_ptf_returns_mon.index.year >= 1983) & (mimic_ptf_returns_mon.index.year <= 2021)
        ].to_frame(name='ptf_ret')
    mimic_ptf_returns_mon = mimic_ptf_returns_mon.dropna()

    # 5. Portfolio performance Analysis
    # t-test (HAC 12-lags corrected t-statistic)
    model_oos = sm.OLS(mimic_ptf_returns_mon['ptf_ret'], np.ones(len(mimic_ptf_returns_mon)))
    results = model_oos.fit(cov_type='HAC', cov_kwds={'maxlags': 12})
    t_stat = results.tvalues.iloc[0]
    avg_rets_monthly = mimic_ptf_returns_mon['ptf_ret'].mean()
    std_rets_monthly = mimic_ptf_returns_mon['ptf_ret'].std()
    avg_exc_rets_annual = avg_rets_monthly * 12
    std_exc_rets_annual = std_rets_monthly * np.sqrt(12)
    sharpe_ratio = avg_exc_rets_annual / std_exc_rets_annual if std_exc_rets_annual != 0 else 0
    
    # 6. Goodness of fit: Equation 4
    mimic_ptf_returns_yearly = monthly_to_yearly_returns(mimic_ptf_returns_mon[['ptf_ret']], end_month=7)

    # Get yearly compounded target returns for the comparison period
    target_returns_yearly_full = monthly_to_yearly_returns(target_returns_df[[target_col]], end_month=7)
    filt = (target_returns_yearly_full.index.year >= 1983) & \
           (target_returns_yearly_full.index.year <= 2021)
    true_target_returns = target_returns_yearly_full[filt]
    
    common_dates = true_target_returns.index.intersection(mimic_ptf_returns_yearly.index)
    #print(common_dates.year)
    if region_of_interest == 'Before':
        common_dates = common_dates[common_dates.year < year_cutoff]
    elif region_of_interest == 'After':
        common_dates = common_dates[common_dates.year > year_cutoff]
    #print(common_dates)
    y = true_target_returns.loc[common_dates, target_col]
    x = mimic_ptf_returns_yearly.loc[common_dates, 'ptf_ret']

    model_4 = sm.OLS(y, x).fit(cov_type='HAC', cov_kwds={'maxlags': 10})
    # Estimate Statistics of OOS fit
    msfe_oos = np.mean(model_4.resid**2)
    predicted_values = model_4.predict()
    mda_oos = np.mean(np.sign(predicted_values) == np.sign(y)) * 100
    
    
    if verbose :
        print("\n--- Eq. 3  Expanding Window Estimation ---")
        print(f'Average R-squared (Eq.3): {avg_rsq:.4f}')
        print(f'Average MSE (Eq.3): {avg_mse:.4f}')
        print(f'Annualized Avg. Excess Returns: {avg_exc_rets_annual:.4f}')
        print(f'Annualized Sharpe Ratio: {sharpe_ratio:.4f}')
        print(f'HAC(12) t-statistic on Avg. Excess Return: {t_stat:.4f}')
        
        print("\n--- Eq. 4 Goodness of fit (OOS) ---")
        print(f'MSFE of the model (Eq.4): {msfe_oos:.8f}')
        print(f'Mean Directional Accuracy (MDA) (Eq.4): {mda_oos:.2f}%')
            
    # Save statistics
    performance_stats = {
        'factors':factor_model_name,
        'method':method,
        'avg_rsq Eq.3': avg_rsq,
        'avg_mse Eq.3': avg_mse,
        'avg_mon_exc_rets': avg_exc_rets_annual,
        't_stat': t_stat,
        'sharpe_ratio': sharpe_ratio,
        'msfe Eq.4': msfe_oos,
        'mda Eq.4': mda_oos,
        'rsq Eq.4': model_4.rsquared,
        'coeff_eq4': model_4.params.iloc[0],
        't_stat_eq4': model_4.tvalues.iloc[0],
    }
    
    return performance_stats, mimic_ptf_weights_mon, mimic_ptf_returns_mon



def run_climate_news_regression(
    mimic_ptf_weights_mon,
    factor_returns,
    climate_attention_data,
    controls_data=None,
    frequency='daily',
    climate_col='Aggregate',
    include_mkt_control=False,
    standardize=False,
    sample_end=None,
    cov_type='HC3',
    cov_kwds=None,
    verbose=False,
    ):
    """
    Regress portfolio returns on climate attention index.

    Univariate (default):  r_t = xi * delta_index_t + e_t
    Multivariate:          r_t = xi * delta_index_t + gamma * mkt_t + e_t

    Args:
        mimic_ptf_weights_mon: Monthly portfolio weights.
        factor_returns: Factor returns at specified frequency.
        climate_attention_data: DataFrame with 'date' and ``climate_col``.
            The column is used as-is — apply any differencing or filtering
            (e.g. AR(1) innovations) before passing.
        controls_data: DataFrame indexed by date with a market return column.
            Required when ``include_mkt_control=True``; ignored otherwise.
        frequency: 'daily' or 'monthly'.
        climate_col: Column in ``climate_attention_data`` to use as signal.
        include_mkt_control: If True, add the first column of ``controls_data``
            as an additional regressor (market return factor).
        standardize: If True, z-score y and all regressors on the joint
            estimation sample before OLS, yielding scale-free standardized betas.
        sample_end: Optional pd.Timestamp. If provided, factor_returns is
            truncated at this date before portfolio construction.
        cov_type: Covariance estimator passed to statsmodels .fit().
            'HC3' (default) — heteroskedasticity-robust.
            'HAC' — Newey-West; requires cov_kwds={'maxlags': k}.
        cov_kwds: Dict of keyword arguments forwarded to .fit() alongside
            cov_type. E.g. {'maxlags': 12} when cov_type='HAC'.
    Returns:
        tuple: (regression model, portfolio returns DataFrame)
    """
    # 0. Optional sample cap
    if sample_end is not None:
        factor_returns = factor_returns.loc[:sample_end]

    # 1. Portfolio returns from weights
    if frequency == 'daily':
        ptf_weights = mimic_ptf_weights_mon.reindex(factor_returns.index, method='ffill')
    else:
        ptf_weights = mimic_ptf_weights_mon.reindex(factor_returns.index).ffill()

    common_factors = ptf_weights.columns.intersection(factor_returns.columns)
    if len(common_factors) == 0:
        raise ValueError("Mismatching between the input names of the weights and the factors returns names")
    mimick_ptf_returns = (ptf_weights[common_factors] * factor_returns[common_factors]).sum(axis=1)
    mimick_ptf_returns = mimick_ptf_returns.to_frame(name='ret')
    y = mimick_ptf_returns

    # 2. Climate index: use column as-is
    climate_att = climate_attention_data[['date', climate_col]].copy()
    climate_att['Aggregate_dif'] = climate_att[climate_col]
    climate_att = climate_att[['date', 'Aggregate_dif']].set_index('date')

    # 3. Build regressor matrix
    if include_mkt_control:
        if controls_data is None:
            raise ValueError("controls_data must be provided when include_mkt_control=True")
        mkt = controls_data.copy().rename_axis('date')
        mkt.columns = ['mkt']
        x_df = climate_att.join(mkt, how='inner').fillna(0)
        regressors = ['Aggregate_dif', 'mkt']
    else:
        x_df = climate_att.copy().fillna(0)
        regressors = ['Aggregate_dif']

    # 4. Align
    common_dates = y.index.intersection(x_df.index)
    y_aligned = y.loc[common_dates].reset_index(drop=True)
    x_aligned = x_df.loc[common_dates][regressors].reset_index(drop=True)

    # 5. Optional standardization (z-score on joint sample)
    if standardize:
        y_aligned = (y_aligned - y_aligned.mean()) / y_aligned.std()
        x_aligned = (x_aligned - x_aligned.mean()) / x_aligned.std()

    _cov_kwds = (cov_kwds if cov_kwds is not None else {}) if cov_type == 'HAC' else {}
    model = sm.OLS(y_aligned['ret'], x_aligned).fit(cov_type=cov_type, cov_kwds=_cov_kwds)

    if verbose:
        print(model.summary())
    return model, mimick_ptf_returns

### conversion of results to LaTeX functions
def mimicking_portfolio_results_to_latex(
    results_df,
    label="tab:eval_mimick_port",
    methods_order=None,
    factors_order=None,
    panel_title="Panel A:",
    method_labels=None,
    factor_labels=None,
):
    """
    Convert mimicking portfolio results to LaTeX table format.

    Parameters
    ----------
    results_df : pd.DataFrame or dict
        DataFrame with columns: factors, method, avg_rsq Eq.3, avg_mse Eq.3, sharpe_ratio,
        msfe Eq.4, mda Eq.4, rsq Eq.4, coeff_eq4, t_stat_eq4.
        Pass a dict {panel title: DataFrame} to stack several panels in one table
        (panel_title is then ignored).
    label : str
        LaTeX label for referencing
    methods_order : list, optional
        Order of methods to display
    factors_order : list, optional
        Order of factor models to display
    panel_title : str, optional
        Section title, e.g. "Panel A: Pre-2000" or "Panel B: Post-2000"
    method_labels : dict, optional
        Display names for methods, e.g. {'WLS_EWMA_0.98': r'RLS$_{0.80}$'}.
        Mapped names are inserted verbatim; unmapped names are escaped.
    factor_labels : dict, optional
        Display names for factor models, e.g. {'Spec-1': 'D'}

    Returns
    -------
    str
        LaTeX table code
    """
    # Default orderings
    if methods_order is None:
        methods_order = ['OLS', 'Lasso', 'Ridge']
    if factors_order is None:
        factors_order = ['FF3', 'FF5', 'FF5+Mom', 'FF5+Mom+Oil', 'HXZ']

    # Helper function to format values
    def format_value(val, fmt=':.3f'):
        """Safely format numeric values, handling NaN, None, and numpy types."""
        if pd.isna(val) or val is None:
            return ""
        try:
            val = float(val)
            fmt_spec = fmt.lstrip(':')
            return f"{val:{fmt_spec}}"
        except (ValueError, TypeError, AttributeError):
            return ""

    # Helper function to escape underscores in method names
    def escape_method_name(method):
        """Escape underscores in method names for LaTeX."""
        # Escape underscores outside of math mode
        return method.replace('_', r'\_')

    # Helper function to create panel rows
    def create_panel_rows(df_panel, factors_order, methods_order):
        rows = []
        for factor in factors_order:
            factor_data = df_panel[df_panel['factors'] == factor]
            if factor_data.empty:
                continue

            for idx, method in enumerate(methods_order):
                method_data = factor_data[factor_data['method'] == method]
                if method_data.empty:
                    continue

                row = method_data.iloc[0]

                # Mapped labels are used verbatim (may contain LaTeX); others are escaped
                if method_labels and method in method_labels:
                    method_display = method_labels[method]
                else:
                    method_display = escape_method_name(method)
                factor_display = (factor_labels or {}).get(factor, factor)

                # Build row values - matching NEW column names
                values = [
                    factor_display if idx == 0 else "",  # Show factor only for first method
                    method_display,
                    format_value(row.get('avg_rsq Eq.3', np.nan), ':.3f'),
                    format_value(row.get('avg_mse Eq.3', np.nan), ':.2e'),
                    format_value(row.get('msfe Eq.4', np.nan), ':.2e'),
                    format_value(row.get('mda Eq.4', np.nan), ':.3f'),
                    format_value(row.get('rsq Eq.4', np.nan), ':.3f'),
                    format_value(row.get('coeff_eq4', np.nan), ':.3f'),
                    format_value(row.get('t_stat_eq4', np.nan), ':.3f'),
                ]

                rows.append(r"    " + " & ".join(values) + r" \\")

            # Add spacing between factor groups (but not after last factor)
            if factor != factors_order[-1]:
                rows.append(r"    \addlinespace")

        return rows

    # Start building LaTeX
    lines = []
    lines.append(r"\begin{sidewaystable}")
    lines.append(r"    \centering")
    lines.append(r"    \caption{We report the in-sample and out-of-sample performance of the ERRP portfolios constructed using different factor models and estimation methods, evaluated against the regulatory stringency low-high environmental regulatory stringency exposure portfolio. We report the summary statistics before and after 2000 to determine potential time dependent changes in performance. We find that the ERRP portfolios explain a substantial share of variation in environmental regulatory stringency in-sample, with performance varying across factor structures and estimators. Out-of-sample results show that RLS–based specifications perform particularly well in terms of $R^2$, whereas for mspa, the picture is at times reversed. The results show good out-of-sample performance of the portfolios, but no set of factors and estimation method outperforms over time.}")
    lines.append(r"    \label{" + label + "}")
    lines.append(r"    \scriptsize")
    lines.append(r"    \setlength{\tabcolsep}{4pt}")
    lines.append(r"    \renewcommand{\arraystretch}{0.80}")
    # 9 columns (2 label + 7 data) = l rrr rr rrr
    lines.append(r"    \begin{tabular*}{\linewidth}{l @{\extracolsep{\fill}} rrr rr rrr}")
    lines.append(r"    \toprule")

    header_cols = [
        "",
        "Estimation",
        "Avg $R^2$",
        "In sample mse",
        "mse",
        "mspa",
        "$R^2$",
        r"coeff ($\alpha$)",
        r"[t] $\alpha$",
    ]

    # A dict {panel title: results DataFrame} stacks several panels in one table:
    # the first title sits above the column header, later ones follow a \midrule
    panels = list(results_df.items()) if isinstance(results_df, dict) else [(panel_title, results_df)]

    lines.append(r"    \multicolumn{9}{c}{" + panels[0][0] + r"}\\")
    lines.append(r"    & & \multicolumn{2}{c}{Eq. 3} & \multicolumn{5}{c}{Eq. 5} \\")
    lines.append(r"    \cmidrule(lr){3-4} \cmidrule(lr){5-9}")
    lines.append(r"    " + " & ".join(header_cols) + r"\\")
    lines.append(r"    \midrule")

    for i, (panel_name, df_panel) in enumerate(panels):
        if i > 0:
            lines.append(r"    \midrule")
            lines.append(r"    \multicolumn{9}{c}{" + panel_name + r"}\\")
            lines.append(r"    \addlinespace")
        lines.extend(create_panel_rows(df_panel, factors_order, methods_order))

    lines.append(r"    \bottomrule")
    lines.append(r"    \end{tabular*}")
    lines.append(r"\end{sidewaystable}")

    return "\n".join(lines)



def load_factor_zoo(
    jpk_path='asset_data/jpk_data/[usa]_[all_factors]_[monthly]_[ew].csv',
):
    """
    Load the JPK factor zoo (153 factors) in wide format.

    The analysis uses the equal-weighted (ew) factors, monthly and daily; both
    files are provided in asset_data/jpk_data/.

    Parameters:
        jpk_path: Path to JPK factor zoo CSV (monthly or daily, equal-weighted)

    Returns:
        factors_df: DataFrame with factors indexed by date (wide format)
                   Each column is a factor, each row is a date
    """
    jpk_raw = pd.read_csv(jpk_path)

    # Pivot to wide format: date as index, factors as columns
    jpk_wide = jpk_raw.pivot_table(
        index='date',
        columns='name',
        values='ret',
        aggfunc='first'
    )

    jpk_wide.index = pd.to_datetime(jpk_wide.index)
    jpk_wide = jpk_wide.sort_index()

    return jpk_wide


# =============================================================================
# FACTOR CATEGORIZATION
# Source: Jensen, Kelly & Pedersen (2023), "Is There a Replication Crisis in Finance?"
#         Journal of Finance 78(5), 2465-2518. Cluster taxonomy from Table 9 of the
#         Global Factor Data documentation: https://jkpfactors.com/
# =============================================================================

# Exact cluster assignment per JKP Table 9 (factor code -> cluster label)
_JKP_CLUSTER_MAP = {
    # Accruals
    'cowc_gr1a':    'Accruals',
    'oaccruals_at': 'Accruals',
    'oaccruals_ni': 'Accruals',
    'taccruals_at': 'Accruals',
    'taccruals_ni': 'Accruals',
    # Debt Issuance
    'capex_abn':    'Debt Issuance',
    'debt_gr3':     'Debt Issuance',
    'fnl_gr1a':     'Debt Issuance',
    'ncol_gr1a':    'Debt Issuance',
    'nfna_gr1a':    'Debt Issuance',
    'ni_ar1':       'Debt Issuance',
    'noa_at':       'Debt Issuance',
    # Investment
    'aliq_at':      'Investment',
    'at_gr1':       'Investment',
    'be_gr1a':      'Investment',
    'capx_gr1':     'Investment',
    'capx_gr2':     'Investment',
    'capx_gr3':     'Investment',
    'coa_gr1a':     'Investment',
    'col_gr1a':     'Investment',
    'emp_gr1':      'Investment',
    'inv_gr1':      'Investment',
    'inv_gr1a':     'Investment',
    'lnoa_gr1a':    'Investment',
    'mispricing_mgmt': 'Investment',
    'ncoa_gr1a':    'Investment',
    'nncoa_gr1a':   'Investment',
    'noa_gr1a':     'Investment',
    'ppeinv_gr1a':  'Investment',
    'ret_60_12':    'Investment',
    'sale_gr1':     'Investment',
    'sale_gr3':     'Investment',
    'saleq_gr1':    'Investment',
    # Low Leverage
    'age':          'Low Leverage',
    'aliq_mat':     'Low Leverage',
    'at_be':        'Low Leverage',
    'bidaskhl_21d': 'Low Leverage',
    'cash_at':      'Low Leverage',
    'netdebt_me':   'Low Leverage',
    'ni_ivol':      'Low Leverage',
    'rd_sale':      'Low Leverage',
    'rd5_at':       'Low Leverage',
    'tangibility':  'Low Leverage',
    'z_score':      'Low Leverage',
    # Low Risk
    'beta_60m':         'Low Risk',
    'beta_dimson_21d':  'Low Risk',
    'betabab_1260d':    'Low Risk',
    'betadown_252d':    'Low Risk',
    'earnings_variability': 'Low Risk',
    'ivol_capm_21d':    'Low Risk',
    'ivol_capm_252d':   'Low Risk',
    'ivol_ff3_21d':     'Low Risk',
    'ivol_hxz4_21d':    'Low Risk',
    'ocfq_saleq_std':   'Low Risk',
    'rmax1_21d':        'Low Risk',
    'rmax5_21d':        'Low Risk',
    'rvol_21d':         'Low Risk',
    'turnover_126d':    'Low Risk',
    'zero_trades_21d':  'Low Risk',
    'zero_trades_126d': 'Low Risk',
    'zero_trades_252d': 'Low Risk',
    # Momentum
    'prc_highprc_252d': 'Momentum',
    'resff3_6_1':       'Momentum',
    'resff3_12_1':      'Momentum',
    'ret_3_1':          'Momentum',
    'ret_6_1':          'Momentum',
    'ret_9_1':          'Momentum',
    'ret_12_1':         'Momentum',
    # Profit Growth
    'dsale_dinv':       'Profit Growth',
    'dsale_drec':       'Profit Growth',
    'dsale_dsga':       'Profit Growth',
    'niq_at_chg1':      'Profit Growth',
    'niq_be_chg1':      'Profit Growth',
    'niq_su':           'Profit Growth',
    'ocf_at_chg1':      'Profit Growth',
    'ret_12_7':         'Profit Growth',
    'sale_emp_gr1':     'Profit Growth',
    'saleq_su':         'Profit Growth',
    'seas_1_1an':       'Profit Growth',
    'tax_gr1a':         'Profit Growth',
    # Profitability
    'dolvol_var_126d':  'Profitability',
    'ebit_bev':         'Profitability',
    'ebit_sale':        'Profitability',
    'f_score':          'Profitability',
    'ni_be':            'Profitability',
    'niq_be':           'Profitability',
    'o_score':          'Profitability',
    'ocf_at':           'Profitability',
    'ope_be':           'Profitability',
    'ope_bel1':         'Profitability',
    'turnover_var_126d':'Profitability',
    # Quality
    'at_turnover':      'Quality',
    'cop_at':           'Quality',
    'cop_atl1':         'Quality',
    'dgp_dsale':        'Quality',
    'gp_at':            'Quality',
    'gp_atl1':          'Quality',
    'mispricing_perf':  'Quality',
    'ni_inc8q':         'Quality',
    'niq_at':           'Quality',
    'op_at':            'Quality',
    'op_atl1':          'Quality',
    'opex_at':          'Quality',
    'qmj':              'Quality',
    'qmj_growth':       'Quality',
    'qmj_prof':         'Quality',
    'qmj_safety':       'Quality',
    'sale_bev':         'Quality',
    # Seasonality
    'corr_1260d':       'Seasonality',
    'coskew_21d':       'Seasonality',
    'dbnetis_at':       'Seasonality',
    'kz_index':         'Seasonality',
    'lti_gr1a':         'Seasonality',
    'pi_nix':           'Seasonality',
    'seas_1_1na':       'Seasonality',
    'seas_2_5na':       'Seasonality',
    'seas_2_5an':       'Seasonality',
    'seas_6_10na':      'Seasonality',
    'seas_6_10an':      'Seasonality',
    'seas_11_15an':     'Seasonality',
    'seas_11_15na':     'Seasonality',
    'seas_16_20na':     'Seasonality',
    'seas_16_20an':     'Seasonality',
    'sti_gr1a':         'Seasonality',
    # Size
    'ami_126d':         'Size',
    'dolvol_126d':      'Size',
    'market_equity':    'Size',
    'prc':              'Size',
    'rd_me':            'Size',
    # Short-Term Reversal
    'iskew_capm_21d':   'Short-Term Reversal',
    'iskew_ff3_21d':    'Short-Term Reversal',
    'iskew_hxz4_21d':   'Short-Term Reversal',
    'ret_1_0':          'Short-Term Reversal',
    'rmax5_rvol_21d':   'Short-Term Reversal',
    'rskew_21d':        'Short-Term Reversal',
    # Value
    'at_me':            'Value',
    'be_me':            'Value',
    'bev_mev':          'Value',
    'chcsho_12m':       'Value',
    'debt_me':          'Value',
    'div12m_me':        'Value',
    'ebitda_mev':       'Value',
    'eq_dur':           'Value',
    'eqnetis_at':       'Value',
    'eqnpo_12m':        'Value',
    'eqnpo_me':         'Value',
    'eqpo_me':          'Value',
    'fcf_me':           'Value',
    'ival_me':          'Value',
    'netis_at':         'Value',
    'ni_me':            'Value',
    'ocf_me':           'Value',
    'sale_me':          'Value',
}

# Colors for each JKP cluster (for plotting)
JKP_CLUSTER_COLORS = {
    'Accruals':            '#1f77b4',
    'Debt Issuance':       '#aec7e8',
    'Investment':          '#2ca02c',
    'Low Leverage':        '#98df8a',
    'Low Risk':            '#9467bd',
    'Momentum':            '#d62728',
    'Profit Growth':       '#ff7f0e',
    'Profitability':       '#ffbb78',
    'Quality':             '#8c564b',
    'Seasonality':         '#c49c94',
    'Short-Term Reversal': '#e377c2',
    'Size':                '#7f7f7f',
    'Value':               '#bcbd22',
    'Other':               '#c7c7c7',
}


def categorize_factor(factor_name):
    """
    Categorize a JKP factor into one of the 13 official clusters.

    Clusters follow Jensen, Kelly & Pedersen (2023), "Is There a Replication Crisis in
    Finance?", Journal of Finance 78(5), 2465-2518. Full factor-to-cluster mapping is
    documented in Table 9 of the Global Factor Data documentation (https://jkpfactors.com/).

    Parameters
    ----------
    factor_name : str
        JKP factor code (e.g. 'rd5_at', 'at_gr1', 'ret_12_1')

    Returns
    -------
    category : str
        One of: 'Accruals', 'Debt Issuance', 'Investment', 'Low Leverage',
        'Low Risk', 'Momentum', 'Profit Growth', 'Profitability', 'Quality',
        'Seasonality', 'Short-Term Reversal', 'Size', 'Value', or 'Other'
    """
    f = factor_name.lower().strip()
    return _JKP_CLUSTER_MAP.get(f, 'Other')

def create_and_plot_erriindex(erri_premium, save_path='output/ERRI_riskpremium.png'):
    col = erri_premium.columns[0]
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.plot(erri_premium.index, erri_premium[col], linewidth=1.5, color='mediumblue', alpha=0.6)
    ax.axhline(0, color='black', linewidth=0.8, linestyle='dotted')
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.tick_params(axis='x', labelsize=22)
    ax.tick_params(axis='y', labelsize=22)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_xlabel('Year', fontsize=22)
    ax.set_ylabel('ERRI Risk Premium', fontsize=22)

    events = [
        ('1987-11-01', 'Global Climate\nProtection Act', 0.10, -100),
        ('1990-09-01', 'Clean Air Act\nAmendments',     0.15, -100),
        ('1996-08-01', 'Food Quality\nProtection Act',  0.10, -1200),
        ('1997-07-01', 'Byrd-Hagel\nResolution',        0.25, -860),
        ('1997-11-01', 'Kyoto Protocol\nsigned',         0.28, -410),
        ('1998-08-31', 'EPA diesel\nannouncement',       0.20,   150),
        ('2000-10-01', 'Gore-Bush\nElection',            0.11,   100),
        ('2001-09-28', 'Sikes Pits\nSuperfund\nrecovery',    0.115,  580),
        ('2002-09-30', 'Clear Skies\nand emission\nrulings',  0.087, 1450),
        ('2008-11-04', 'Barack Obama\nelection',         0.07,    0),
        ('2019-01-31', 'Fridays for\nfuture movement',   0.07, -500),
        ('2020-03-28', 'EU Green Deal',                  0.13,  330),
    ]

    circled_periods = [
        ('2018-06-01', '2019-10-30'),
        ('2008-05-04', '2009-05-04'),   # Obama election, Nov 4 2008
    ]

    # events whose arrow should point at the top of a circled oval instead of
    # at their raw data point, so the arrow/oval don't overlap
    event_oval = {
        'Fridays for\nfuture movement': circled_periods[0],
        'Barack Obama\nelection': circled_periods[1],
    }

    oval_tops = {}
    for start_str, end_str in circled_periods:
        start_date = pd.to_datetime(start_str)
        end_date   = pd.to_datetime(end_str)
        mid_date   = start_date + (end_date - start_date) / 2
        period_mask = (erri_premium.index >= start_date) & (erri_premium.index <= end_date)
        if period_mask.any():
            period_data = erri_premium.loc[period_mask, col]
            y_center = (period_data.min() + period_data.max()) / 2
            width  = (end_date - start_date).days
            height = (period_data.max() - period_data.min()) * 1.3
            oval = Ellipse((mdates.date2num(mid_date), y_center), width, height,
                           fill=False, edgecolor='black', linewidth=2, zorder=10, alpha=0.8)
            ax.add_patch(oval)
            oval_tops[(start_str, end_str)] = (mid_date, y_center + height / 2)

    # vertical gap left above an oval's top edge so the arrowhead stops short
    # of the oval line instead of touching/overlapping it
    oval_margin = 0.004

    for date_str, label, y_offset, x_offset_days in events:
        event_date = pd.to_datetime(date_str)
        if event_date not in erri_premium.index:
            idx = erri_premium.index.get_indexer([event_date], method='nearest')[0]
            event_date = erri_premium.index[idx]
        y_val = erri_premium.loc[event_date, col]
        oval_key = event_oval.get(label)
        if oval_key in oval_tops:
            base_x, base_y = oval_tops[oval_key]
            xy_point = (base_x, base_y + oval_margin)
        else:
            base_x, base_y = event_date, y_val
            xy_point = (base_x, base_y)
        text_date = base_x + timedelta(days=x_offset_days)
        # anchor the text's near edge (not its center) at xytext, so the arrow
        # terminates at the edge of the label instead of running into it
        va = 'bottom' if y_offset > 0 else 'top'
        arrow_kw = dict(arrowstyle='->', lw=1.5, color='black', shrinkA=8, shrinkB=6)
        ax.annotate(label,
                    xy=xy_point,
                    xytext=(text_date, base_y + y_offset),
                    arrowprops=arrow_kw,
                    fontsize=14, ha='center', va=va)

    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + 0.16)
    plt.tight_layout()
    plt.savefig(save_path, dpi=600, bbox_inches='tight', format='png')
    plt.show()