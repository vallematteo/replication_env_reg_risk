import numpy as np # type: ignore
import pandas as pd  # type: ignore
from scipy.stats import norm  # type: ignore

############## HELPER FUNCTIONS ####################
def forward_demeaning_plus(X, y):
   """
   Apply forward demeaning to a panel of regressors (X) and a dependent variable (y)

   For each time t, subtracts from the current value the sum of the current and all
   future values, divided by (T - t + 1):

      y_dd[t] = y[t] - sum(y[t:]) / (T - t + 1)

   Note that y[t:] holds T - t values, so the divisor exceeds the number of terms by
   one and the subtracted quantity is not the plain forward average of y[t:]; the gap
   widens as t approaches T, where the last observation is halved rather than sent to
   zero. This documents the divisor as implemented; it differs from the forward mean
   in Hjalmarsson (2010), Eq. 25.

   Parameters
   ----------
   X : np.ndarray
      2D array of shape (T, k), where T is the time dimension and k is the number of regressors.
   y : np.ndarray
      1D array of shape (T,), the dependent variable.

   Returns
   -------
   X_dd : np.ndarray
      Forward demeaned regressors, same shape as X.
   y_dd : np.ndarray
      Forward demeaned dependent variable, same shape as y.
   """
   T = X.shape[0]
   y_dd = np.zeros_like(y)
   X_dd = np.zeros_like(X)
   for t in range(T):
      y_dd[t] = y[t] - np.sum(y[t:]) / (T - t + 1)
      X_dd[t, :] = X[t, :] - np.sum(X[t:, :], axis=0) / (T - t + 1) #axis=0 to sum over columns
   return X_dd, y_dd


def significance_stars(pval):
   if pval < 0.001:
      return '***'
   elif pval < 0.01:
      return '**'
   elif pval < 0.05:
      return '*'
   elif pval < 0.1:
      return '$^{\\dagger}$'
   else:
      return ''
   
def calculate_predictive_r2(df, regressor_cols, beta_hat):
   """
   Calculates the predictive R-squared using lagged regressors and original returns.

   Args:
      df (pd.DataFrame): DataFrame containing the original returns and lagged regressors.
      regressor_cols (list): List of the original regressor column names.
      beta_hat (np.ndarray): Array of estimated beta coefficients.

   Returns:
      float: The predictive R-squared value.
   """
   # Use the lagged, M_H_bar-projected columns written by compute_Beta_RD_plus_if
   lagged_cols = [f'{col}_hat_minus_1' for col in regressor_cols]

   # Drop rows with NaNs in the relevant columns to align data
   df_temp = df.dropna(subset=lagged_cols + ['ret']).copy()

   # Prepare X and Y matrices
   X_lagged = df_temp[lagged_cols].values
   Y_original = df_temp['ret'].values

   # Calculate predicted returns
   predicted_ret = X_lagged @ beta_hat 

   # squared correlation calculation
   predictive_r2 = np.corrcoef(Y_original, predicted_ret.flatten())[0, 1] ** 2
   return predictive_r2



def calculate_demeaned_r2(df, regressor_cols, beta_hat):
   """
   R-squared in the forward-demeaned projection space (consistent with Hjalmarsson 2010).
   Uses y_dd_hat and {reg}_dd_hat_minus_1 columns written by compute_Beta_RD_plus_if.
   """
   dd_cols = [f'{col}_dd_hat_minus_1' for col in regressor_cols]
   df_temp = df.dropna(subset=dd_cols + ['y_dd_hat']).copy()
   Y_dd = df_temp['y_dd_hat'].values
   X_dd = df_temp[dd_cols].values
   residuals = Y_dd - (X_dd @ beta_hat).flatten()
   ss_res = np.sum(residuals ** 2)
   ss_tot = np.sum((Y_dd - np.mean(Y_dd)) ** 2)
   return 1 - ss_res / ss_tot


############## ESTIMATOR FUNCTIONS ####################

def compute_Beta_RD_plus_if(panel_df, y_col, regressor_cols, if_col):
   """
   Estimate panel regression coefficients allowing for indicator function regressors (Hjalmarsson, E. (2010)).
   Hjalmarsson, E. (2010). “Predicting Global Stock Returns”. Journal of Financial and Quantitative Analysis.
   
   Mainly focusing on the Equation 28 of the paper, for the details of M_H_bar see below Equation 25.
   Indicator function regressors are not premultiplied by M_H_bar, but are otherwise treated as normal regressors.
   
   for variables saved back in the df after the computation:
   - variables with the '_hat' stands for projected (premultiplied by M_H_bar), as in the notation of Hjalmarsson (2010).
   - variables with '_lag' are variables lagged in the computation noted
   Parameters
   ----------
   panel_df : pd.DataFrame
      Panel data with a MultiIndex (gvkey, date)
   y_col : str
      Name of the dependent variable columns
   regressor_cols : list of str
      List of all regressor column names (including indicator function regressors).
   if_col : list of str
      List of indicator function regressor column names (subset of regressor_cols).

   Returns
   -------
   beta_RD_plus : np.ndarray
      Estimated regression coefficients.
   M_H_bar : np.ndarray
      Projection matrix used in the estimation.
   panel_df : pd.DataFrame
      DataFrame with additional columns for projected and demeaned variables.
   
   
   This means premultiplied by M_H_bar
   variables with '_lag'
   """
   if_col = list(if_col)

   # 1. Create lagged regressors
   for reg in regressor_cols:
      panel_df[f'{reg}_lag'] = panel_df.groupby(level='gvkey')[reg].shift(1)
      panel_df = panel_df.fillna(0)
      
   # 2. Separate indicator and non-indicator regressors
   regressor_cols_not_if = [reg for reg in regressor_cols if reg not in if_col]
   

   # 3. Compute cross-sectional averages and projection matrix
   H_t = panel_df.groupby(level='date')[[f'{reg}_lag' for reg in regressor_cols]].mean()  
   H_t = H_t.fillna(0)
   H_t = H_t.values
   H_t_prime_H_t = H_t.T @ H_t
   try:
      central = np.linalg.inv(H_t_prime_H_t)
   except np.linalg.LinAlgError:
      raise ValueError("Matrix is singular")
   second = H_t @ central @ H_t.T
   M_H_bar = np.eye(H_t.shape[0]) - second
   
   # 4. Initialize accumulators
   denominator = np.zeros((len(regressor_cols), len(regressor_cols)))  # accumulate X_hat^T * X
   numerator = np.zeros(len(regressor_cols))  # accumulate X_hat^T * Y_hat
   X_hat_i_minus_1_dd_list = []
   Y_hat_i_dd_list = []
   X_i_minus_1_hat_list = []
   Y_i_hat_list =[]
   
   # 5. Loop over entities
   for gvkey in panel_df.index.get_level_values('gvkey').unique():
      gvkey_data = panel_df[panel_df.index.get_level_values('gvkey') == gvkey]
      
      # projection of X and Y
      X_i_minus_1 = gvkey_data[[f'{reg}_lag' for reg in regressor_cols_not_if]].values
      X_i_minus_1_if = gvkey_data[[f'{reg}_lag' for reg in if_col]].values
      Y_i = gvkey_data[y_col].values
      X_i_minus_1_hat = M_H_bar @ X_i_minus_1
      X_i_minus_1_hat = np.concatenate((X_i_minus_1_hat, X_i_minus_1_if), axis=1)
      Y_i_hat = M_H_bar @ Y_i
      
      #forward demeaning of X and Y applied to the projected data
      X_hat_i_minus_1_dd, Y_hat_i_dd = forward_demeaning_plus(X_i_minus_1_hat, Y_i_hat)
      if X_hat_i_minus_1_dd.shape[1] != X_i_minus_1_hat.shape[1]:
         raise ValueError(f"Shape mismatch: X_hat_i_minus_1_dd has {X_hat_i_minus_1_dd.shape[1]} columns, but X_i_minus_1_hat has {X_i_minus_1_hat.shape[1]} columns")
      
      #accumulate by summation over companies (gvkey) 
      denominator += X_hat_i_minus_1_dd.T @ X_i_minus_1_hat
      numerator += X_i_minus_1_hat.T @ Y_hat_i_dd
      
      X_hat_i_minus_1_dd_list.append(X_hat_i_minus_1_dd)
      Y_hat_i_dd_list.append(Y_hat_i_dd)
      X_i_minus_1_hat_list.append(X_i_minus_1_hat)
      Y_i_hat_list.append(Y_i_hat)
   
   # 6. Save projected and demeaned data back to panel_df
   X_hat_i_minus_1_dd_concat = np.concatenate(X_hat_i_minus_1_dd_list)
   Y_hat_i_dd_concat = np.concatenate(Y_hat_i_dd_list)
   X_i_minus_1_hat_concat = np.concatenate(X_i_minus_1_hat_list)
   Y_i_hat_concat = np.concatenate(Y_i_hat_list)
   df_dd_hat_minus_1 = pd.DataFrame(
      {f'{reg}_dd_hat_minus_1': X_hat_i_minus_1_dd_concat[:, i] for i, reg in enumerate(regressor_cols)},
      index=panel_df.index
   )
   df_hat_minus_1 = pd.DataFrame(
      {f'{reg}_hat_minus_1': X_i_minus_1_hat_concat[:, i] for i, reg in enumerate(regressor_cols)},
      index=panel_df.index
   )
   # remove the old columns from precedent runs of the code
   panel_df = panel_df.drop(columns=df_dd_hat_minus_1.columns, errors='ignore')
   panel_df = panel_df.drop(columns=df_hat_minus_1.columns, errors='ignore')
   
   panel_df = pd.concat([panel_df, df_dd_hat_minus_1, df_hat_minus_1], axis=1)
   panel_df['y_dd_hat'] = Y_hat_i_dd_concat
   panel_df['y_hat'] = Y_i_hat_concat

   # 7. Final computation, Equation 28
   beta_RD_plus = np.linalg.inv(denominator) @ numerator
   return beta_RD_plus, M_H_bar, panel_df


def compute_residuals_and_t_test(panel_df, beta_RD, regressor_cols, n, T, cluster_col=None):
   """
   Estimate panel regression std errs, pvals, t-stats (Hjalmarsson, E. (2010))
   Hjalmarsson, E. (2010). “Predicting Global Stock Returns”. Journal of Financial and Quantitative Analysis.

   Mainly focusing on Equation (30) of the paper, notation folllows the paper.
   The function works with standard errors clustering and without, it only affects Phi_ux.
   
   Parameters
   ----------
   panel_df : pd.DataFrame
      DataFrame containing projected and demeaned variables.
   beta_RD : np.ndarray
      Estimated regression coefficients.
   regressor_cols : list of str
      List of regressor column names.
   n : int
      Number of cross-sectional units (e.g., firms).
   T : int
      Number of time periods.
   cluster_col : str or None, optional
      Column name for clustering. If None, no clustering is used.

   Returns
   -------
   t_stats : np.ndarray
      t-statistics for each regressor.
   p_values : np.ndarray
      Two-sided p-values for each regressor.
   standard_errors : np.ndarray
      Standard errors for each regressor.
   """
   # 1. residuals
   if beta_RD.shape[0] != len(regressor_cols):
      raise ValueError('the length of the vector beta_RD must be the same as regressor_cols')
   X_dd = panel_df[[f'{reg}_dd_hat_minus_1' for reg in regressor_cols]].values
   y_dd = panel_df['y_dd_hat'].values
   dot_product = X_dd @ beta_RD
   panel_df['u_dd'] = y_dd - dot_product
   
   # 2. Phi_ux with or without clustering
   Phi_ux = np.zeros((len(regressor_cols), len(regressor_cols)))
   if cluster_col:
      unique_clusters = panel_df[cluster_col].unique()
      C = len(unique_clusters)
      for _, group in panel_df.groupby(cluster_col):  # loop over clusters
         T = len(group)
         x_lag = group[[f'{reg}_hat_minus_1' for reg in regressor_cols]].values
         u_dd = group['u_dd'].values
         asset_contribution = np.einsum('i,ij,k,kl->jl', u_dd, x_lag, u_dd, x_lag) / T**2
         Phi_ux += asset_contribution  # sum over clusters
      Phi_ux /= C  # Scale by number of clusters
   else:
      for _, group in panel_df.groupby('gvkey'):  # loop over single entities
         T = len(group)
         x_lag = group[[f'{reg}_hat_minus_1' for reg in regressor_cols]].values
         u_dd = group['u_dd'].values
         asset_contribution = np.einsum('i,ij,k,kl->jl', u_dd, x_lag, u_dd, x_lag) / T**2
         Phi_ux += asset_contribution  # sum over entities
      Phi_ux /= n  # Scale by number of entities

   # 3. Omega_xx (X'X); inverted below
   Omega_xx = np.zeros((len(regressor_cols), len(regressor_cols)))
   for _, group in panel_df.groupby('gvkey'):  # loop over entities
      T = len(group)
      x_lag = group[[f'{reg}_hat_minus_1' for reg in regressor_cols]].values  # lagged and projected regressors
      product = (x_lag.T @ x_lag)/ T**2
      Omega_xx += product
   Omega_xx /= n
   
   Omega_inv = np.linalg.inv(Omega_xx)
   asymptotic_cov_matrix = Omega_inv @ Phi_ux @ Omega_inv / (n * T**2)

   # 4. Combine and obtain t-stats, p-vals, and standard errors
   standard_errors = np.sqrt(np.diag(asymptotic_cov_matrix))
   t_stats = beta_RD / standard_errors
   p_values = 2 * (1 - norm.cdf(np.abs(t_stats)))
   
   return t_stats, p_values, standard_errors


def run_panel_regression(df, x_vector, y_col='ret', cluster_col=None, if_col=[]):
   """
   Run panel predictive regression using beta RD+ estimator.
   
   Parameters:
   -----------
   df : pd.DataFrame
      Panel dataframe with MultiIndex (gvkey, date)
   x_vector : list
      List of regressor column names
   y_col : str, default='ret'
      Name of dependent variable column
   cluster_col : str or None, default=None
      Column name for clustered standard errors (e.g., 'industry_3')
   if_col : list, default=[]
      List of instrumental factor columns
      
   Returns:
   --------
   results_df : pd.DataFrame
      DataFrame with coefficients, standard errors, and formatted output
   r_squared : float
      Predictive R-squared
   n_obs : int
      Number of observations
   df_updated : pd.DataFrame
      Updated dataframe with residuals
   """
   # Get panel dimensions
   n = df.index.get_level_values('gvkey').nunique()
   T = df.index.get_level_values('date').nunique()
   
   # Compute RD+ estimator
   beta_hat_RD_plus, _, df_updated = compute_Beta_RD_plus_if(
      df, y_col=y_col, regressor_cols=x_vector, if_col=if_col
   )
   
   # Compute t-statistics and standard errors
   if cluster_col:
      t_stats, p_values, std_errs = compute_residuals_and_t_test(
         panel_df=df_updated, beta_RD=beta_hat_RD_plus, 
         regressor_cols=x_vector, n=n, cluster_col=cluster_col, T=T
      )
   else:
      t_stats, p_values, std_errs = compute_residuals_and_t_test(
         panel_df=df_updated, beta_RD=beta_hat_RD_plus, 
         regressor_cols=x_vector, n=n, T=T
      )
   
   # Create results dataframe
   results_df = pd.DataFrame({
      "beta_hat_RD_plus": beta_hat_RD_plus.flatten(),
      "p_values_RD_cls": p_values[:len(x_vector)],
      "std_errs_RD_clust": std_errs[:len(x_vector)]
   }, index=x_vector)
   
   # Add significance stars next to the coefficient
   results_df["beta_hat_RD_plus"] = results_df.apply(
      lambda row: f"{row['beta_hat_RD_plus']:.6f}{significance_stars(row['p_values_RD_cls'])}", 
      axis=1
   )
   results_df.drop(columns=["p_values_RD_cls"], inplace=True)
   results_df = results_df.round(6)
   #n_obs = df_updated[x_vector].shape[0] * df_updated[x_vector].shape[1]
   n_obs = df_updated[x_vector].shape[0]
   r_squared = calculate_predictive_r2(df_updated, x_vector, beta_hat_RD_plus)
   
   return results_df, r_squared, n_obs, df_updated

