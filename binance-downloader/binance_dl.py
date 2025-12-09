#!/usr/bin/env python3
import os, sys, time, math, argparse, json, requests
from datetime import datetime, timezone
from dateutil import parser as du
import pandas as pd
from tqdm import tqdm

SPOT = "https://api.binance.com"
USD_FUT = "https://fapi.binance.com"
COIN_FUT = "https://dapi.binance.com"

INTERVALS = {
    "1m","3m","5m","15m","30m","1h","2h","4h","6h","8h","12h","1d","3d","1w","1M"
}

def ts_to_ms(dt):
    if isinstance(dt, (int, float)):
        return int(dt if dt > 1e12 else dt*1000)
    if isinstance(dt, str):
        dt = du.parse(dt)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)

def choose_base(market):
    if market == "spot": return SPOT
    if market == "usd_futures": return USD_FUT
    if market == "coin_futures": return COIN_FUT
    raise ValueError("market must be one of: spot | usd_futures | coin_futures")

def backoff_sleep(attempt, retry_after=None):
    try:
        if retry_after is not None:
            s = float(retry_after)
            time.sleep(min(60.0, max(1.0, s)))
            return
    except: pass
    time.sleep(min(60.0, (2 ** min(attempt, 6)) * 0.5))

def http_get(url, params, session, max_retries=6):
    attempt = 0
    while True:
        r = session.get(url, params=params, timeout=30)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (418, 429, 500, 503):
            attempt += 1
            if attempt > max_retries:
                r.raise_for_status()
            backoff_sleep(attempt, r.headers.get("Retry-After"))
            continue
        r.raise_for_status()

def fetch_klines(market, symbol, interval, start_ms, end_ms, limit=1000, session=None):
    assert interval in INTERVALS, f"Unsupported interval: {interval}"
    base = choose_base(market)
    url = f"{base}/api/v3/klines" if market == "spot" else f"{base}/fapi/v1/klines"
    if market == "coin_futures":
        url = f"{base}/dapi/v1/klines"
    ses = session or requests.Session()

    out = []
    cur = start_ms
    pbar = tqdm(disable=False, desc=f"{symbol} {interval} klines")
    while cur < end_ms:
        params = {
            "symbol": symbol.upper(),
            "interval": interval,
            "startTime": cur,
            "endTime": end_ms,
            "limit": min(1000, limit)
        }
        data = http_get(url, params, ses)
        if not data:
            break
        out.extend(data)
        last_open = data[-1][0]
        nxt = int(last_open) + 1
        if nxt <= cur: break
        cur = nxt
        pbar.update(1)
        time.sleep(0.05)
    pbar.close()

    cols = ["open_time","open","high","low","close","volume","close_time",
            "quote_volume","n_trades","taker_base","taker_quote","ignore"]
    df = pd.DataFrame(out, columns=cols)
    for c in ["open","high","low","close","volume","quote_volume","taker_base","taker_quote"]:
        if c in df: df[c] = pd.to_numeric(df[c], errors="coerce")
    if not df.empty:
        df.insert(0, "open_time_iso", pd.to_datetime(df["open_time"], unit="ms", utc=True))
        df.insert(1, "close_time_iso", pd.to_datetime(df["close_time"], unit="ms", utc=True))
    return df

def fetch_funding(symbol, start_ms, end_ms, session=None):
    ses = session or requests.Session()
    base = USD_FUT
    url = f"{base}/fapi/v1/fundingRate"
    out = []
    cur = start_ms
    pbar = tqdm(disable=False, desc=f"{symbol} funding")
    while cur < end_ms:
        params = {
            "symbol": symbol.upper(),
            "startTime": cur,
            "endTime": end_ms,
            "limit": 1000
        }
        data = http_get(url, params, ses)
        if not data:
            break
        out.extend(data)
        last = int(data[-1]["fundingTime"])
        nxt = last + 1
        if nxt <= cur: break
        cur = nxt
        pbar.update(1)
        time.sleep(0.05)
    pbar.close()
    df = pd.DataFrame(out)
    if not df.empty:
        df["fundingTime"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)
        df["fundingRate"] = pd.to_numeric(df["fundingRate"], errors="coerce")
    return df

def save_df(df, path, fmt):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if fmt == "csv":
        df.to_csv(path, index=False)
    elif fmt == "parquet":
        df.to_parquet(path, index=False)
    else:
        raise ValueError("--format must be csv or parquet")

def main():
    ap = argparse.ArgumentParser(description="Binance data downloader (public REST)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_k = sub.add_parser("klines", help="Download klines (candles)")
    ap_k.add_argument("--market", required=True, choices=["spot","usd_futures","coin_futures"])
    ap_k.add_argument("--symbol", required=True)
    ap_k.add_argument("--interval", required=True, choices=sorted(INTERVALS))
    ap_k.add_argument("--start", required=True)
    ap_k.add_argument("--end", required=True)
    ap_k.add_argument("--out", required=True)
    ap_k.add_argument("--format", default=None, choices=["csv","parquet"])
    ap_k.add_argument("--limit", type=int, default=1000)

    ap_f = sub.add_parser("funding", help="Download funding rates (USD-M futures)")
    ap_f.add_argument("--symbol", required=True)
    ap_f.add_argument("--start", required=True)
    ap_f.add_argument("--end", required=True)
    ap_f.add_argument("--out", required=True)
    ap_f.add_argument("--format", default=None, choices=["csv","parquet"])

    args = ap.parse_args()
    fmt = args.format or ("parquet" if args.out.lower().endswith(".parquet") else "csv")

    def parse_time(x): 
        try:
            v = float(x); 
            return int(v if v > 1e12 else v*1000)
        except:
            dt = du.parse(x)
            if dt.tzinfo is None: 
                from datetime import timezone; dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp()*1000)

    start_ms = parse_time(args.start)
    end_ms = parse_time(args.end)
    if end_ms <= start_ms:
        ap.error("--end must be after --start")

    if args.cmd == "klines":
        df = fetch_klines(args.market, args.symbol, args.interval, start_ms, end_ms, limit=args.limit)
        save_df(df, args.out, fmt)
        print(f"Saved {len(df)} klines to {args.out}")
    elif args.cmd == "funding":
        df = fetch_funding(args.symbol, start_ms, end_ms)
        save_df(df, args.out, fmt)
        print(f"Saved {len(df)} funding rows to {args.out}")

if __name__ == '__main__':
    main()
