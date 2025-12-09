import numpy as np
import pandas as pd

def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['r1'] = df['close'].pct_change().fillna(0.0)
    df['r5'] = df['close'].pct_change(5).fillna(0.0)
    df['vol20'] = df['r1'].rolling(20).std().bfill().fillna(0.0)
    df['vol60'] = df['r1'].rolling(60).std().bfill().fillna(0.0)
    df['mom20'] = (df['close']/df['close'].rolling(20).mean()-1).fillna(0.0)
    df['z_close_60'] = (df['close'] - df['close'].rolling(60).mean()) / (df['close'].rolling(60).std()+1e-12)
    df['log_volume'] = np.log1p(df['volume']).fillna(0.0)
    return df

def window_stack(X: np.ndarray, idxs: np.ndarray, lookback: int) -> np.ndarray:
    out = []
    for i in idxs:
        out.append(X[i-lookback+1:i+1])
    return np.stack(out, axis=0)
