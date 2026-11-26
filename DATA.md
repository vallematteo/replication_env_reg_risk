# Data

Five extracts are licensed through WRDS and are not included; `data_construction/download_wrds_data.py` rebuilds all five, and no manual download is required for any of them.

---

## 1. Licensed data (WRDS subscription required)

`regression_analysis_replication.ipynb` builds its panel from CRSP, Compustat and
Trucost. Running `python data_construction/download_wrds_data.py` from the package root
writes five files to `data_construction/raw/`:

| file | source table | contents |
|---|---|---|
| `assetprices.csv` | `crsp.dsf` joined to `crsp.msenames` | daily prices, wide, one column per permno |
| `controls_yr.csv` | `comp.funda` | annual fundamentals: assets, capex, PP&E, sales |
| `controls_mon.csv` | `wrdsapps.firm_ratio` | monthly book-to-market, ROA, debt-to-equity |
| `scope_emission.csv` | `trucost_environ.wrds_environment` joined to `trucost_common.wrds_companies` | greenhouse gas data |
| `cash_annual_fyear.csv` | `comp.funda` | annual cash holdings, for Table 2 columns (2)-(3) |


The download takes about 15 minutes and peaks at roughly 3 GB of memory.

### Accounting presentation

Compustat reports a firm that files in both layouts twice, industrial and
financial-services. Where the two give different cash — nine firms in our sample, 51
firm-years, differing by a median of 55% — the median split behind **Table 2 columns
(2)–(3)** uses the **financial-services** figure, which is what the original extract
supplied. The `controls_yr.csv` pull is restricted to the industrial presentation instead;
there the two agree to within 0.2% on the three firm-years affected. The mechanism is in
the `download_annual_cash()` docstring.

### The firm universe is fixed, not rebuilt

Every query is restricted to identifiers listed in a file that ships with the package, so
the extracts cover exactly the firms behind the published results rather than a wider
universe filtered afterwards.

The universe is composed by all the data available on the 3 major Exchanges (NYSE AMEX and NASDAQ), and contained in **`asset_data/permno_universe.csv`** lists the 25,058 `permno`s of the daily price panel. It is wider than `indexing.csv` (19,648) so that the downloaded `assetprices.csv` reproduces the original extract column for column. The 5,410 unlinked series carry no `gvkey` and are dropped by both pipelines, so they affect no result.

**`asset_data/indexing.csv`** maps each CRSP `permno` to its Compustat `gvkey` and NAICS
industry code. It was built from the CRSP/Compustat Merged linking table
`crsp.ccmxpf_lnkused`, restricted to primary links (`ulinkprim` in `'P'`, `'C'`) flagged
as used (`usedflag = 1`), joined to the historical NAICS code `naicsh` from `comp.funda`;
where a `gvkey` reports several codes over time, the highest is kept.

It is provided rather than rebuilt because both source tables are restated over time
by WRDS.

### Emission data and variable names

Trucost's greenhouse gas values are keyed on `institutionid`, the S&P entity identifier,
and that table carries no `gvkey`; the script joins it to `trucost_common.wrds_companies`
to attach one. Entities Trucost covers that never linked to Compustat therefore have no
`gvkey` and are dropped by `import_and_preprocess_emission_data()`.

Trucost identifies each variable by a numeric data item code (`di_319407` and so on).
`asset_data/names/names_emission.csv` maps those codes to the names used throughout the
paper and this package — `di_319407` becomes `Intensity: GHG Scope 1`. These are our own
labels, the crosswalk is applied in `import_and_preprocess_emission_data()`, and every emission variable named in the notebook, in Table 1 and in Table 3 follows it.

---

## 2. Publicly available data (shipped with the package)

### Factor returns: the JKP global factor zoo

`asset_data/jpk_data/[usa]_[all_factors]_[monthly]_[ew].csv` and
`[usa]_[all_factors]_[daily]_[ew].csv` hold the 153 equity factors of the Global Factor
Data of Jensen, Kelly and Pedersen (2023), "Is There a Replication Crisis in Finance?",
*Journal of Finance* 78(5). The files cover the United States, all factors, equal-weighted
("ew"), monthly and daily, 1926-01-31 to 2024-12-31 in the monthly file.

To reconstruct them, go to https://jkpfactors.com, select region **United States**,
weighting **equal-weighted**, and download the full factor set at monthly and daily
frequency; save the files under `asset_data/jpk_data/` under the names above. The same
data is available to WRDS subscribers in the `contrib.global_factor` library. The daily
file is large (about 200 MB) and only the columns `name`, `date` and `ret` are read by
`load_factor_zoo()` in `functions/utils.py`.

### Factor returns: Fama-French and momentum

`asset_data/F-F_Research_Data_5_Factors_2x3.csv` and `..._daily.csv` hold the five factors
of Fama and French (2015); `asset_data/F-F_Momentum_Factor.csv` and `..._daily.csv` hold
the momentum factor. Both come from the Kenneth R. French Data Library at
https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html — the files
*Fama/French 5 Factors (2x3)* and *Momentum Factor (Mom)*, in their monthly and daily
versions.

The shipped copies have been reformatted from the originals: the multi-table CSVs that
the Data Library distributes have had their headers and trailing annual tables removed,
and the leading date column is named `date`. Percentages are converted to decimals inside
`import_factors_and_climate_index()` rather than in the files. Monthly dates are stored in
`YYYYMM` form, so the momentum file runs from `192701` to `202507`.

### Climate attention and climate policy indexes

Four files in `asset_data/climate_attention_index/`, all obtained from their authors'
public distributions:

- **`EGLKS_data.xlsx`** — the Wall Street Journal climate change news index of Engle,
  Giglio, Kelly, Lee and Stroebel (2020), "Hedging Climate Change News", *Review of
  Financial Studies* 33(3). The sheet `data` holds `Date`, `wsj` and its AR(1) innovation
  `wsj_AR1_Innovation`, together with the negative-sentiment series `chneg` and its
  innovation. The notebook uses `wsj` and `wsj_AR1_Innovation`; the `chneg` series is
  present in the file but not used.

- **`Sentometrics_US_Media_Climate_Change_Index.xlsx`** — the US media climate change
  concern index of Ardia, Bluteau, Boudt and Inghelbrecht, distributed by Sentometrics.
  The workbook carries a `readme` and three versions of the index: the 2020 National Bank
  of Belgium working paper version (Working Paper Research No. 395, October 2020) built on
  eight newspapers, the 2022 *Management Science* version built on ten newspapers and two
  newswires, and a 2023 update, the last two at both daily and monthly frequency. **The
  notebook reads the sheets `2023 update monthly` and `2023 update daily`**, and uses the
  `Aggregate_diff` series.

- **`cpu_pu.xlsx`** — the climate policy uncertainty and sentiment dataset of Gavriilidis,
  Känzig, Raghavan and Stock (2026), "The Macroeconomic Effects of Climate Policy
  Uncertainty". The sheet `data` holds `cpu_index_narrow` and `cpu_index_broad`, the
  earlier index of Gavriilidis (2021) as `cpu_index_gavriilidis`, the climate policy news
  and sentiment indexes, and the instrument and shock series. The notebook uses the two
  dictionary-based CPU indexes and the Gavriilidis index.

- **`efotw-2025-master-index-data-for-researchers-iso.xlsx`** — the Fraser Institute's
  actual "master index data for researchers" workbook for the Economic Freedom of the
  World (EFW) index, the worldwide (not North-America-only) index the submitted paper
  actually cites (Gwartney, Lawson and Murphy, *Economic Freedom of the World: 2023
  Annual Report*). The sheet `EFW Panel Dataset` holds `ISO_Code`, `Year`, `Summary`,
  and `Area 1`-`Area 5` for every country; the notebook's setup cell filters to
  `ISO_Code == 'USA'` and reads `Area 5` (Regulation: credit market regulation, labor
  market regulation, business regulation) as `regulation`, diffed year-over-year, into
  `efw_usa` — the same pattern used to load EGLKS/Sentometrics/CPU above, no separate
  script or intermediate CSV. This is the same workbook an earlier version of this
  notebook (`Env_regulation_rep_package/mimick_ptf_analysis_replication_v2.ipynb`,
  found while tracing the submission's numbers) read from, and it was downloaded by
  hand from fraserinstitute.org/economic-freedom/dataset — that site sits behind a
  Cloudflare JS challenge that blocks non-browser downloads (curl, `requests` all get a
  403), so a browser download is the only route in.

  Being annual, `regulation` enters **Table 5** as a Pearson correlation (of its
  year-over-year change against the annual ERRP return, no market control) rather than
  through the monthly/daily regression used for the other indexes — note that the diff
  is taken over the *whole* 1970-2023 span with no restriction to the contiguous-annual
  portion, so pre-2000 rows mix 5-year and 1-year changes; the reported `n` (27) comes
  from inner-joining that diffed series against the annual ERRP return, which is itself
  capped at `SAMPLE_END = 2021-12-31`, not from filtering the EFW series directly. This
  reproduces the D and DP correlations of the submitted paper exactly (-0.1656, 0.0856)
  and DPL/DPLI closely (0.089/0.079 here vs. 0.113/0.092 in the paper — a small,
  unrelated drift in the underlying JKP factor data between notebook versions).

### Regulatory stringency: RegData

`epa_data/dfprobabilityprocessed4digit.csv` and `epa_data/dfprobabilityprocessed3digit.csv`
are document-level extracts from RegData US (McLaughlin and Nelson, 2021; Al-Ubaydli et
al., 2014), restricted to CFR Title 40, "Protection of Environment". Each is cut down to
the four fields entering the $RegStringency$ weighted sum: `date` (year), `industry`
(4- and 3-digit NAICS respectively), `probability` (document-industry relevance
probability) and `restratio_2_0`. Row granularity is unchanged, so the
aggregation is identical to the one run on the full processed files.

### Industrial production

`asset_data/ip_raw_indices.csv` holds the Federal Reserve industrial production indexes
used in the industry-growth robustness check of **Table 8**, downloaded from FRED. The series are the
sector indexes named in `FRED_SERIES` in the notebook (`IPG211S`, `IPG212S`, `IPG2211S`
and so on), plus `INDPRO` as the fallback for industries with no specific series.

### Market index

`asset_data/market_index_sp500.csv` is the **S&P 500 index**, Yahoo Finance ticker `^GSPC`,
as a daily price level: 14,312 rows from 1971-02-05 to 2025-12-15, of which 13,832 are
trading days and 480 are market holidays carrying an empty value. The two columns are
`observation_date` and `market_index`. It is the benchmark subtracted from the ERRI index
to form the risk premium of **Figure 3**, and it is the only place it is used.

The file is regenerated by `data_construction/download_market_index_sp500.py`, which fetches
the series and writes this layout. It ships with the package, so the script is needed only to
refresh or extend the series.

The empty holiday rows are deliberate. The R script forward-fills the level with `na.locf()`
before taking log differences, so a padded weekday calendar reproduces the correct two-day
return across a holiday. ERRI itself is undefined on those dates and `na.omit()` drops them,
so the padding changes no result — it is kept because it makes the calendar explicit.

---

## 3. Sseries shipped with the package

**`asset_data/HL_portfolio.csv`** is the RegStringencyHL long-short portfolio, the target
series of `mimick_ptf_analysis_replication.ipynb`. Firms are sorted each July into
quintiles on $RegStringency$ lagged seven months, and the portfolio is the equal-weighted
return of the lowest quintile minus the highest, 1974-01 to 2021-12. The construction is
`build_hl_portfolio()` in `functions/utils.py`, and the notebook exposes it through a
switch in the data import cell:

- `REBUILD_HL = False` (default) reads the shipped series. No WRDS subscription is needed
  and the published tables are reproduced exactly.
- `REBUILD_HL = True` reconstructs it from `data_construction/raw/assetprices.csv` and
  prints the maximum deviation and correlation against the shipped series.


**`asset_data/july_dates_estimation.csv`** holds the 49 July measurement dates used for
the expanding-window estimation. `build_hl_portfolio()` derives the same list; the two
agree exactly.

**`asset_data/names/naics4dignames.csv`** maps 4-digit NAICS codes to industry names. The
regression notebook reads it when plotting **Figure 2**, to label each panel with the
industry name alongside its NAICS code.

---

## 4. Reproducibility caveats

Several inputs are not bit-reproducible from a fresh download. The differences are due to update in vintages of the data by WRDS and Trucost.

- **Trucost revises past emission values.** Its methodology guide states that a company
  disclosure often contains information about previous financial years, which "allows S1
  to refine its modeling or take a disclosed value for a prior year instead of previously
  estimated values", and that "such historical revisions may occur at any point in the
  year" (S&P Global Sustainable1, *Trucost Environmental Data Methodology*, November 2025).
  About 5% of firm-years in our sample carry revised values; for 11 of the 217 sample
  firms the revision exceeds a factor of e. Emissions enter **Table 1** and **Table 3**. We reproduced our work in August 2026, and the economic interpretation of the results remains the same.



- **CRSP revises its history, both identifiers and prices.** The share and exchange codes
  it assigns are revised. `asset_data/indexing.csv` is shipped rather than rebuilt for the same reason. None of this measurably affects the 1st regression. The sample is restricted to 2002–2021 and to firms with a complete daily price series over that window. A full run on a fresh download gives the same 217 firms over the same 240 months, 52,080 observations, with no firm entering or leaving. A rebuilt RegStringencyHL differs slightly, with `REBUILD_HL = True` the series correlates almost perfectly with the shipped one. Tables 4, 5 and 9 then move in the third or fourth decimal with no change in significance, and Table 6 eliminates zero models either way.

