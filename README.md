# "Environmental regulatory risk" Reproduction Package

## Overview

This package provides a reproducible pipeline for "Environmental regulatory risk" by
Boswijk, Diks, Trimborn and Valle.

**`regression_analysis_replication.ipynb`**

| Output | Content |
|---|---|
| **Table 1** | Summary statistics |
| **Table 2** | Panel predictive regression (Eq. 1) |
| **Table 3** | Environmental profile estimation (Eq. 2) |
| **Table 7** | Residual diagnostics (Eq. 1 cash sub-samples, Eq. 2) |
| **Table 8** | Robustness of Eq. 1 with an industry-growth control |
| **Figure 1** | Industry composition |
| **Figure 2** | RegStringency time series |

**`mimick_ptf_analysis_replication.ipynb`**

| Output | Content |
|---|---|
| **Table 4** | Mimicking portfolio performance (Eq. 3 & 4) |
| **Table 5** | Climate and regulation index regression |
| **Table 9** | R² stability across estimation methods |
| **Figure 3** | ERRI risk premium time series |

**`ERRI_index_construction.R`**

| Output | Content |
|---|---|
| **Table 6** | Model Confidence Set for the ERRI index |

## Code

| File | Role |
|---|---|
| `data_construction/download_wrds_data.py` | downloads the five licensed WRDS extracts |
| `data_construction/download_market_index_sp500.py` | refreshes the S&P 500 market index (optional) |
| `functions/preprocessing_regression.py` | builds the regression panel |
| `functions/panelestimators.py` | the panel estimator of Hjalmarsson (2010) and its diagnostics |
| `functions/utils.py` | RegStringencyHL, mimicking portfolios, climate regressions, ERRI |


## Usage Instructions

### Requirements
- The package requires Python 3.11, the pinned package versions below match this. If python3.11 is not already installed (or a different version is installed), install it with `pyenv`, that creates a self-contained virtual environment. Install the requirements with:
  ```bash
  pip install -r requirements.txt
  ```
  Alternatively, if you use conda/mamba, the `environment.yml` file creates a self-contained environment with Python 3.11 and the same pinned packages in one step:
  ```bash
  conda env create -f environment.yml
  conda activate env_reg_risk
  ```
- The code requires also to have R installed, and the R packages 'IndexConstruction', 'MCS' and 'xts' ('parallel' ships with base R). Run `Rscript install_packages.R` to install them at the pinned versions. The code was tested with R 4.3.2. `renv` can creates a self-contained virtual environment for R, in the same way as described above for python. **Windows only:** `xts` is pinned to a version with no prebuilt binary and compiles from source, so [Rtools](https://cran.r-project.org/bin/windows/Rtools/) (matching your R version) must be installed first.
- The two `.ipynb` files can be opened and run in any Jupyter-compatible environment (Jupyter Notebook, JupyterLab, VS Code, PyCharm, ...); `ipykernel`, pinned in `requirements.txt`, is what lets these register and use the package's virtual environment as a kernel.

All paths in the code are relative to the package root, so run the notebooks and the R script from there.

### Quick Start

Run everything from the package root, in this order. Step 1 needs a **WRDS subscription**; steps 2 to 5 do not. All shipped data files are already in place, so no download step other than step 1 is required. Timings below were measured on a MacBook Pro with an M3 Pro chip and 16GB RAM; actual runtime will vary with your hardware.

**1. Download the licensed data** (about 15 minutes)

```bash
python data_construction/download_wrds_data.py
```

Writes five extracts to `data_construction/raw/`: CRSP daily prices, Compustat annual fundamentals and cash, the WRDS Financial Ratios, and the Trucost emission data. Peak memory used is about 3 GB.

**2. `regression_analysis_replication.ipynb`** — run all cells in order (about 10 minutes)

Produces **Tables 1, 2, 3, 7 and 8** and **Figures 1 and 2**. The data import cell rebuilds the panel dataframe `df` in memory through `functions/preprocessing_regression.py`. Nothing is copied between folders, the inputs are read from `data_construction/raw/` (WRDS data) and the files that ship with the package from `epa_data/` and `asset_data/`.

**3. `mimick_ptf_analysis_replication.ipynb`, all cells except the last one (the ERRI index ploting cell)** (under a minute)

By default this reads the RegStringencyHL portfolio shipped in `asset_data/HL_portfolio.csv`. Setting `REBUILD_HL = True` in the data import cell reconstructs it from the downloaded prices instead; see the note on RegStringencyHL below before doing so.

Produces **Tables 4, 5 and 9**, the notebook writes `output/mimic_ts_df_dai_d.csv`. Only the final cell is left for step 5, because it is the one that needs the R script's output.



**4. `ERRI_index_construction.R`** (about 25 minutes)

First install the required R packages (one-time step):

```bash
Rscript install_packages.R
```

Then run the script:

```bash
Rscript ERRI_index_construction.R
```

Writes **Table 6** to `output/table6_mcs.tex` and the risk premium series to `output/ERRI_risk_premium_sp500.csv`, the ERRI index in excess of the S&P 500 (`asset_data/market_index_sp500.csv`; see [`DATA.md`](DATA.md)). This is by far the slowest step: about 25 minutes.

It also writes `output/ERRI_logreturn.csv`, the ERRI log-return series itself. 


**5. `mimick_ptf_analysis_replication.ipynb` last cell** (under a minute)

It reads `output/ERRI_risk_premium_sp500.csv` to plot **Figure 3**, saved to `output/ERRI_riskpremium_sp500.png`.

### Data and Additional Information

**See [`DATA.md`](DATA.md)** for the data documentation: where every input comes from, how
to obtain it, and what is and is not reproducible from a fresh download.


**Output formats**: the tables are **printed by the notebooks in LaTeX format**. **Table 6** is also written to .tex file (`output/table6_mcs.tex`). Figures are saved as PNG to `output/`, and the R script also writes the ERRI risk premium series to `output/ERRI_risk_premium_sp500.csv` and the ERRI log returns to `output/ERRI_logreturn.csv`.