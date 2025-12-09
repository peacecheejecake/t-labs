import numpy as np
import pandas as pd

def build_entries(df: pd.DataFrame, d_pct: float, lookback: int, min_spacing: int) -> np.ndarray:
    d = d_pct / 100.0
    prev_close = df['close'].shift(1)
    drop = (df['close'] - prev_close) / prev_close
    trigger = (drop <= -d)
    idxs = np.where(trigger.values)[0]
    filtered = []
    last = -10**9
    for i in idxs:
        if i < lookback: continue
        if i - last < min_spacing: continue
        filtered.append(i); last = i
    return np.array(filtered, dtype=int)

def label_tp_sl(df: pd.DataFrame, entries: np.ndarray, u: float, v: float, hmax: int):
    close = df['close'].values
    out_y, out_ret, out_h = [], [], []
    for i in entries:
        p0 = close[i]
        tp = p0 * (1.0 + u)
        sl = p0 * (1.0 - v)
        y = 0; ret = -v; hold = hmax
        for h in range(1, hmax+1):
            j = i + h
            if j >= len(close): 
                break
            p = close[j]
            if p >= tp:
                y, ret, hold = 1, u, h
                break
            if p <= sl:
                y, ret, hold = 0, -v, h
                break
        out_y.append(y); out_ret.append(ret); out_h.append(hold)
    return np.array(out_y), np.array(out_ret), np.array(out_h)
