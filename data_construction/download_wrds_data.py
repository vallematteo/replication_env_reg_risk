"""
Download the five licensed WRDS extracts into data_construction/raw/.
Running this script requires a WRDS subscription.

Usage
-----
`python data_construction/download_wrds_data.py`

Run from the package root (after installing requirements.txt or environment.yml.)
Ask for a WRDS username, password and multi-factor authentication.
A full run takes about 15 minutes and peaks at about 3 GB of memory.

Files written to data_construction/raw/
---------------------------------------
    assetprices.csv              daily CRSP prices, wide, one column per permno
    controls_yr.csv                 Compustat Fundamentals Annual
    controls_mon.csv                 WRDS Financial Ratios, monthly
    scope_emission.csv   Trucost greenhouse gas data
    cash_annual_fyear.csv         Compustat annual cash holdings

Every query is restricted to identifiers in permno_universe.csv list that ship with the package, so the 
extracts cover exactly the firms behind the published results:


Re-running
----------
Files already in data_construction/raw/ are skipped. Delete the file to download it again.
this script never writes to asset_data/, reads only
"""

import os
import numpy as np  # type: ignore
import pandas as pd  # type: ignore
import pyarrow as pa  # type: ignore
import pyarrow.csv as pa_csv  # type: ignore
import wrds  # type: ignore

# The two identifier lists that ship with the package and define what is downloaded.
# - indexing.csv drives everything that enters the regression panel: its gvkeys for the Compustat and Trucost pulls, its permnos for the monthly financial ratios.
# - permno_universe.csv drives the daily price panel alone. The prices are also the input to the RegStringencyHL long-short portfolio in mimick_ptf_analysis_replication.ipynb, which is formed on every listed asset rather than on the firms that link to Compustat.

_ASSET_DATA = os.path.join(
   os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'asset_data'
)
SHIPPED_INDEXING = os.path.join(_ASSET_DATA, 'indexing.csv')
SHIPPED_PERMNO_UNIVERSE = os.path.join(_ASSET_DATA, 'permno_universe.csv')

# Sample period for the download.
START_YEAR = 1973
END_YEAR = 2021

# Nothing after 2021 enters any result. The regression panel stops at END_YEAR and the RegStringencyHL quintiles are formed only through 2021.
PRICE_END_DATE = '2022-12-31'

#batch size for download
PRICE_BATCH_SIZE = 2000

# Exchanges, by CRSP exchcd: NYSE, AMEX, NASDAQ.
EXCHANGE_CODES = {'NYSE': 1, 'AMEX': 2, 'NASDAQ': 3}

# Ordinary common shares only.
SHARE_CODES = (10, 11)

# The Trucost data items downloaded, in the order they appear in the extract. The
# trucost_environ.wrds_environment table carries 217 of them; these are the greenhouse
# gas series the paper uses. The comment on each line is the name used in the paper. Also stored in asset_data/names/names_emission.csv.

EMISSION_DATA_ITEMS = [
   'di_319407',   # Intensity: GHG Scope 1
   'di_319408',   # Intensity: GHG Scope 2 Location-based
   'di_319409',   # Intensity: GHG Scope 3 Upstream
   'di_319413',   # Absolute: GHG Scope 1
   'di_319414',   # Absolute: GHG Scope 2 Location-based
   'di_319415',   # Absolute: GHG Scope 3 Upstream Total
   'di_326737',   # Absolute: GHG Scope 3 Downstream Total
   'di_326738',   # Intensity: GHG Scope 3 Downstream Total
   'di_376883',   # Absolute: GHG Scope 1 As Reported
   'di_376884',   # Absolute: GHG Scope 2 Location-based As Reported
   'di_367750',   # Absolute: GHG Scope 2 Market-based
   'di_368314',   # Intensity: GHG Scope 2 Market-based
   'di_376886',   # Absolute: GHG Scope 2 Market-based As Reported
]

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'raw')




def gvkey_in_clause(gvkey_list):
   """
   Render a gvkey list for a SQL IN clause.

   Compustat stores gvkey as a zero-padded six-character string, but the shipped link
   table carries it as an integer, so the padding has to be restored before the values
   are compared against comp.funda.
   """
   return ', '.join(f"'{int(g):06d}'" for g in gvkey_list)


def trading_calendar(conn, permno_list):
   """
   The date index of the price panel: the trading days common to the three exchanges.

   Fetching this first lets each batch of permnos be reindexed onto a fixed calendar, so
   the panel does not depend on which permnos happen to fall in which batch. It is an
   aggregate query, one row per exchange-day, so it costs almost nothing.

   Over the full universe the three exchanges share an identical calendar, so the
   intersection taken here equals their union; the intersection is kept because that is
   what concatenating the exchange frames on an inner join originally produced.

   Returns
   -------
   pd.DatetimeIndex
      Sorted trading days, 12611 of them between START_YEAR and PRICE_END_DATE.
   """
   permnos = ', '.join(str(p) for p in permno_list)
   days = conn.raw_sql(f"""
      SELECT b.exchcd, a.date
      FROM crsp.dsf AS a
      JOIN crsp.msenames AS b
         ON a.permno = b.permno
         AND a.date BETWEEN b.namedt AND COALESCE(b.nameendt, CURRENT_DATE)
      WHERE b.shrcd IN {SHARE_CODES}
         AND b.exchcd IN ({', '.join(str(e) for e in EXCHANGE_CODES.values())})
         AND a.permno IN ({permnos})
         AND a.date BETWEEN '{START_YEAR}-01-01' AND '{PRICE_END_DATE}'
      GROUP BY b.exchcd, a.date
   """)
   days['date'] = pd.to_datetime(days['date'])

   common = None
   for exchcd in EXCHANGE_CODES.values():
      dates = set(days.loc[days['exchcd'] == exchcd, 'date'])
      common = dates if common is None else (common & dates)

   return pd.DatetimeIndex(sorted(common), name='date')


def daily_prices_one_exchange(conn, exchcd, permno_list, calendar):
   """
   Download the daily price series of every common stock on one exchange.

   The permnos are fetched in batches of PRICE_BATCH_SIZE. Each batch is pivoted to wide
   form and reindexed onto `calendar` before the next is fetched. Full run: 10-15 min,
   ~3.3 GB peak memory.

   Parameters
   ----------
   conn : wrds.Connection
      Open WRDS connection.
   exchcd : int
      CRSP exchange code (1 = NYSE, 2 = AMEX, 3 = NASDAQ).
   permno_list : list
      Permnos to restrict the download to, taken from the shipped link table.
   calendar : pd.DatetimeIndex
      The panel's date index, from trading_calendar().

   Returns
   -------
   prices : pd.DataFrame
      Wide DataFrame indexed by `calendar`, one column per permno that traded on this
      exchange. Permnos with no quote on a given day carry NaN, as before.
   """
   batches = []
   starts = range(0, len(permno_list), PRICE_BATCH_SIZE)
   n_batches = len(starts)
   for batch_num, start in enumerate(starts, start=1):
      chunk = permno_list[start:start + PRICE_BATCH_SIZE]
      permnos = ', '.join(str(p) for p in chunk)
      print(f'   batch {batch_num}/{n_batches}')

      # crsp.msenames carries the share and exchange codes; the join on the name window
      # [namedt, nameendt] attributes each day to the listing in force on that day.
      data = conn.raw_sql(f"""
         SELECT a.permno, a.date, a.prc
         FROM crsp.dsf AS a
         JOIN crsp.msenames AS b
            ON a.permno = b.permno
            AND a.date BETWEEN b.namedt AND COALESCE(b.nameendt, CURRENT_DATE)
         WHERE b.shrcd IN {SHARE_CODES}
            AND b.exchcd = {exchcd}
            AND a.permno IN ({permnos})
            AND a.date BETWEEN '{START_YEAR}-01-01' AND '{PRICE_END_DATE}'
      """)
      if data.empty:
         continue

      data['date'] = pd.to_datetime(data['date'])
      data = data[data['date'].dt.year >= START_YEAR]

      # Cast to a plain float32 Doing this here, per batch, keeps peak memory down through the rest of the pipeline
      data['prc'] = data['prc'].to_numpy(dtype='float32', na_value=np.nan)

      # CRSP flags closing prices derived from a bid-ask average with a negative sign.
      data['prc'] = data['prc'].abs()

      # One quote per permno-day before pivoting.
      data = data.groupby(['date', 'permno']).agg({'prc': 'first'}).reset_index()

      # Column labels are the permno rendered as a float, e.g. '10000.0'.
      data['permno'] = data['permno'].astype(float).astype(str)

      wide = data.pivot(index='date', columns='permno', values='prc')
      batches.append(wide.reindex(calendar).astype('float32'))
      del data, wide

   if not batches:
      return pd.DataFrame(index=calendar)
   return pd.concat(batches, axis=1)


def download_daily_prices(conn, permno_list):
   """
   Build assetprices.csv, the wide daily price panel across the three exchanges.

   Exchanges are concatenated in the order NASDAQ, AMEX, NYSE; a permno already
   contributed by an earlier exchange is not added again. Every exchange frame is built
   on the calendar from trading_calendar(), so the concatenation aligns on a shared index
   rather than intersecting whatever days each frame happens to contain. Bounded by
   PRICE_END_DATE the panel is 12611 trading days, 1973-01-02 to 2022-12-30, matching the
   archived extract exactly.

   Parameters
   ----------
   conn : wrds.Connection
      Open WRDS connection.
   permno_list : list
      Permnos to restrict the download to, taken from the shipped link table.

   Returns
   -------
   prices : pd.DataFrame
      The panel that was written to disk.
   """
   path = os.path.join(OUT_DIR, 'assetprices.csv')
   if os.path.exists(path):
      print('assetprices.csv already present, skipping download')
      return pd.read_csv(path, index_col='date')

   calendar = trading_calendar(conn, permno_list)
   print(f'trading calendar: {len(calendar)} days, '
         f'{calendar.min().date()} to {calendar.max().date()}')

   # Each exchange is queried against the full permno_list (batches aren't pre-split by
   # exchange), so the permno count printed below is smaller: it's the count after the
   # SQL WHERE clause narrows each batch down to permnos actually listed on this exchange.
   per_exchange = {}
   for name, exchcd in EXCHANGE_CODES.items():
      print(f'downloading daily prices: {name} (exchcd={exchcd})')
      per_exchange[name] = daily_prices_one_exchange(conn, exchcd, permno_list, calendar)
      print(f'   {per_exchange[name].shape[1]} permnos, '
            f'{per_exchange[name].shape[0]} trading days')

   frames = []
   seen = pd.Index([])
   for name in ('NASDAQ', 'AMEX', 'NYSE'):
      frame = per_exchange[name].drop(columns=seen.intersection(per_exchange[name].columns))
      seen = seen.union(frame.columns)
      if frame.shape[1]:
         frames.append(frame)

   # Each frame is  float32
   prices = pd.concat(frames, axis=1)

   os.makedirs(OUT_DIR, exist_ok=True)
   pa_csv.write_csv(pa.Table.from_pandas(prices.reset_index()), path)
   print(f'wrote {path}: {prices.shape[1]} permnos, {prices.shape[0]} trading days')

   return prices


def download_annual_controls(conn, gvkey_list):
   """
   Build controls_yr.csv, the annual Compustat fundamentals.

   The column names are those the preprocessing expects, which are the readable labels
   the WRDS web interface applies rather than the raw Compustat mnemonics; the mapping
   is applied here so that the API extract and a web-interface extract are
   interchangeable.
   """
   path = os.path.join(OUT_DIR, 'controls_yr.csv')
   if os.path.exists(path):
      print('controls_yr.csv already present, skipping download')
      return pd.read_csv(path)

   print('downloading the annual controls')
   quoted = gvkey_in_clause(gvkey_list)
   controls_yr = conn.raw_sql(f"""
      SELECT gvkey, datadate, fyear, capx, at, ppent, sale,
             indfmt, popsrc, consol, curcd, datafmt, costat
      FROM comp.funda
      WHERE gvkey IN ({quoted})
         AND fyear BETWEEN {START_YEAR} AND {END_YEAR}
         AND indfmt = 'INDL' AND datafmt = 'STD'
         AND popsrc = 'D' AND consol = 'C'
   """)

   controls_yr = controls_yr.rename(columns={
      'at': 'total_assets_at',
      'ppent': 'property_plant_equip_ppent',
      'sale': 'sales_turnover',
   })

   os.makedirs(OUT_DIR, exist_ok=True)
   pa_csv.write_csv(pa.Table.from_pandas(controls_yr, preserve_index=False), path)
   print(f'wrote {path}: {len(controls_yr)} firm-years')

   return controls_yr


def download_monthly_ratios(conn, permno_list):
   """
   Build controls_mon.csv, the monthly WRDS Financial Ratios by firm.

   Of the ratios in the table only three enter the regressions -- book-to-market, the
   debt-to-equity ratio and return on assets -- but the accounting and quarter dates
   are downloaded alongside them so that the extract matches the original file.
   `permno` is written as an integer, to match the key type of permno_to_gvkey.

   The table can return several rows for one permno-month, usually identical and
   occasionally differing only in the accounting or quarter date behind the ratio. The
   panel is keyed on permno and public_date, so duplicates would multiply rows in the
   merge in merge_all_data() before clean_panel_data() pruned them again. One row per
   permno-month is kept here instead, the earliest by accounting date.
   """
   path = os.path.join(OUT_DIR, 'controls_mon.csv')
   if os.path.exists(path):
      print('controls_mon.csv already present, skipping download')
      return pd.read_csv(path)

   print('downloading the monthly financial ratios')
   permnos = ', '.join(str(int(float(p))) for p in permno_list)
   controls_mon = conn.raw_sql(f"""
      SELECT permno, adate, qdate, public_date, bm, roa, de_ratio
      FROM wrdsapps.firm_ratio
      WHERE permno IN ({permnos})
         AND public_date BETWEEN '{START_YEAR}-01-01' AND '{END_YEAR}-12-31'
   """)

   controls_mon['permno'] = controls_mon['permno'].astype(int)
   before = len(controls_mon)
   controls_mon = (controls_mon
      .sort_values(['permno', 'public_date', 'adate', 'qdate'])
      .drop_duplicates(subset=['permno', 'public_date'], keep='first')
   )
   if before != len(controls_mon):
      print(f'   dropped {before - len(controls_mon)} duplicate permno-months')

   os.makedirs(OUT_DIR, exist_ok=True)
   pa_csv.write_csv(pa.Table.from_pandas(controls_mon, preserve_index=False), path)
   print(f'wrote {path}: {len(controls_mon)} firm-months')

   return controls_mon


def download_emission_data(conn, gvkey_list):
   """
   Build scope_emission.csv, the Trucost greenhouse gas extract.

   The emission values live in trucost_environ.wrds_environment, which is keyed on
   `institutionid`, the S&P entity identifier, and carries no gvkey. The link to
   Compustat comes from trucost_common.wrds_companies, joined on institutionid; the
   join is a left join, so an institution that Trucost covers but that never linked to
   Compustat still appears, with a null gvkey. import_and_preprocess_emission_data()
   drops those rows.

   Parameters
   ----------
   conn : wrds.Connection
      Open WRDS connection.
   gvkey_list : list
      Gvkeys to restrict the download to, taken from the shipped link table.

   Returns
   -------
   emission : pd.DataFrame
      The extract that was written to disk.
   """
   path = os.path.join(OUT_DIR, 'scope_emission.csv')
   if os.path.exists(path):
      print('scope_emission.csv already present, skipping download')
      return pd.read_csv(path, index_col=0)

   print('downloading the Trucost emission data')
   items = ', '.join(f'e.{c}' for c in EMISSION_DATA_ITEMS)
   emission = conn.raw_sql(f"""
      SELECT e.institutionid, e.fiscalyear, e.periodenddate, {items},
             c.gvkey, c.companyname
      FROM trucost_environ.wrds_environment AS e
      LEFT JOIN trucost_common.wrds_companies AS c
         ON e.institutionid = c.institutionid
      WHERE c.gvkey IN ({gvkey_in_clause(gvkey_list)})
         AND e.fiscalyear BETWEEN {START_YEAR} AND {END_YEAR}
   """)

   os.makedirs(OUT_DIR, exist_ok=True)
   pa_csv.write_csv(pa.Table.from_pandas(emission, preserve_index=False), path)
   print(f'wrote {path}: {len(emission)} institution-years, '
         f'{emission["gvkey"].nunique()} gvkeys')

   return emission


def download_annual_cash(conn, gvkey_list):
   """
   Build cash_annual_fyear.csv, the annual cash holdings used for Table 2,
   columns (2) and (3), where the sample is split at the median.

   The notebook reads `ch` only; `che` and the Compustat header columns are downloaded
   alongside it so that the extract matches the original file.

   """
   path = os.path.join(OUT_DIR, 'cash_annual_fyear.csv')
   if os.path.exists(path):
      print('cash_annual_fyear.csv already present, skipping download')
      return pd.read_csv(path)

   print('downloading the annual cash holdings')
   quoted = gvkey_in_clause(gvkey_list)
   cash = conn.raw_sql(f"""
      SELECT costat, curcd, datafmt, indfmt, consol, gvkey, fyear, ch, che
      FROM comp.funda
      WHERE gvkey IN ({quoted})
         AND fyear BETWEEN {START_YEAR} AND {END_YEAR}
         AND datafmt = 'STD'
         AND popsrc = 'D' AND consol = 'C'
      ORDER BY gvkey, fyear, indfmt
   """)

   os.makedirs(OUT_DIR, exist_ok=True)
   pa_csv.write_csv(pa.Table.from_pandas(cash, preserve_index=False), path)
   print(f'wrote {path}: {len(cash)} firm-years')

   return cash


def main():
   os.makedirs(OUT_DIR, exist_ok=True)

   # 1. The universes are the identifier lists shipped with the package. Every extract
   # below is pulled for exactly those ids
   indexing = pd.read_csv(SHIPPED_INDEXING, index_col=0)
   permno_list = sorted(indexing['permno'].dropna().astype(int).unique().tolist())
   gvkey_list = sorted(indexing['gvkey'].dropna().astype(int).unique().tolist())

   # The price panel uses the wider list, which also feeds RegStringencyHL.
   price_permnos = sorted(
      pd.read_csv(SHIPPED_PERMNO_UNIVERSE)['permno'].dropna().astype(int).unique().tolist()
   )
   print(f'{os.path.relpath(SHIPPED_INDEXING)}: '
         f'{len(permno_list)} permnos, {len(gvkey_list)} gvkeys')
   print(f'{os.path.relpath(SHIPPED_PERMNO_UNIVERSE)}: '
         f'{len(price_permnos)} permnos (daily prices only)')

   conn = wrds.Connection()
   try:
      # 2. Everything keyed on those ids.
      download_daily_prices(conn, price_permnos)
      download_annual_controls(conn, gvkey_list)
      download_monthly_ratios(conn, permno_list)
      download_emission_data(conn, gvkey_list)
      download_annual_cash(conn, gvkey_list)
   finally:
      conn.close()

   print(f'\nDownload complete. All WRDS extracts are in {os.path.relpath(OUT_DIR)}.')
   print('The RegData US extracts already ship in epa_data/ and need no download.')


if __name__ == '__main__':
   main()
