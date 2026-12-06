"""Load the source CSV and create a strictly chronological holdout."""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np

SOURCE_BLOB = 'c7db4696092a3adcdbd8a61a25599de10f0b0b1c'
SOURCE_ROWS = 92629
COLUMNS = ['Time', 'BS', 'Energy', 'load', 'ESMODE', 'TXpower']
FEATURES = ['BS', 'load', 'ESMODE', 'TXpower', 'hour', 'weekday', 'month']


def git_blob_sha(path):
    raw = Path(path).read_bytes()
    return hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()


def load_data(path, verify_source=True):
    sha = git_blob_sha(path)
    if verify_source and sha != SOURCE_BLOB:
        raise ValueError(f'Unexpected source blob: {sha}')
    df = pd.read_csv(path, dtype={'BS': 'string'})
    if set(df.columns) != set(COLUMNS):
        raise ValueError(f'Expected columns: {COLUMNS}; got {list(df.columns)}')
    if verify_source and len(df) != SOURCE_ROWS:
        raise ValueError(f'Unexpected row count: {len(df)}')
    audit = {'input_rows': len(df), 'git_blob_sha': sha,
             'source_verified': sha == SOURCE_BLOB and len(df) == SOURCE_ROWS,
             'duplicate_rows': int(df.duplicated().sum())}
    df = df.drop_duplicates().copy()
    df['Time'] = pd.to_datetime(df['Time'], format='%Y%m%d %H%M%S', errors='raise')
    for col in ['Energy', 'load', 'ESMODE', 'TXpower']:
        df[col] = pd.to_numeric(df[col], errors='raise')
    if df['Time'].isna().any() or df['BS'].isna().any() or not np.isfinite(df['Energy']).all():
        raise ValueError('Missing station, timestamp or non-finite target')
    if (df['Energy'] < 0).any():
        raise ValueError('Negative energy target')
    df[['load', 'ESMODE', 'TXpower']] = df[['load', 'ESMODE', 'TXpower']].replace([np.inf, -np.inf], np.nan)
    audit['missing_features'] = {c: int(df[c].isna().sum()) for c in ['load','ESMODE','TXpower']}
    df['hour'] = df['Time'].dt.hour
    df['weekday'] = df['Time'].dt.dayofweek
    df['month'] = df['Time'].dt.month
    audit['usable_rows'] = len(df)
    audit['stations'] = int(df.BS.nunique())
    return df.sort_values('Time', kind='stable').reset_index(drop=True), audit


def split_data(df, test_fraction=0.2):
    times = df.Time.drop_duplicates().sort_values()
    if not 0 < test_fraction < 1 or len(times) < 2:
        raise ValueError('Need at least two timestamps and a valid test fraction')
    index = min(len(times)-1, max(1, int(len(times)*(1-test_fraction))))
    cutoff = times.iloc[index]
    train = df.loc[df.Time < cutoff].copy()
    test = df.loc[df.Time >= cutoff].copy()
    return train, test, cutoff


def split_three(df):
    """Divide complete timestamps into training, validation and test periods."""
    times = df.Time.drop_duplicates().sort_values()
    if len(times) < 5:
        raise ValueError("Need at least five distinct timestamps")
    validation_start = times.iloc[int(len(times)*.6)]
    test_start = times.iloc[int(len(times)*.8)]
    return (df.loc[df.Time < validation_start].copy(),
            df.loc[(df.Time >= validation_start) & (df.Time < test_start)].copy(),
            df.loc[df.Time >= test_start].copy())


def lagged_data(df):
    """Match each record to the same station exactly one hour earlier."""
    if df.duplicated(["BS", "Time"]).any():
        raise ValueError("Ambiguous station and timestamp keys")
    history = df[["BS", "Time", "Energy", "load", "ESMODE", "TXpower"]].copy()
    history["Time"] += pd.Timedelta(hours=1)
    history = history.rename(columns={c: "previous_"+c for c in ["Energy", "load", "ESMODE", "TXpower"]})
    return df.merge(history, on=["BS", "Time"], how="inner", validate="one_to_one").sort_values("Time")
