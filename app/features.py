import numpy as np
import pandas as pd

FEATURES = ["close_vs_ma7", "close_vs_ma21", "ma7_vs_ma21", "rsi", "volume_change"]

def build_features(df):
    df = df.copy()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    df['ma7'] = df["Close"].rolling(window=7).mean()
    df['ma21'] = df["Close"].rolling(window=21).mean()

    df['close_vs_ma7'] = df['Close'] / (df['ma7'])
    df['close_vs_ma21'] = df['Close'] / (df['ma21'])

    df['ma7_vs_ma21'] = df['ma7'] / (df['ma21'])

    delta = df['Close'].diff()
    gain = delta.clip(lower= 0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False).mean()
    rs = avg_gain / avg_loss
    df["rsi"] = 100 - (100 / (1 + rs))

    df["volume_change"] = df["Volume"].pct_change()

    return df

def get_latest_features(df):
    if df.empty or len(df) < 30:
        raise ValueError("Not enough data for this ticker")

    df = build_features(df)
    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)

    latest = df[FEATURES].iloc[[-1]]

    if latest.isna().any().any():
        raise ValueError("Latest data has missing values, can't make a signal")

    return latest


