# Binance Data Downloader (Spot & Futures)

Fetch **klines (candles)** and **funding rates** from Binance public REST APIs with pagination, retry/backoff, and CSV/Parquet output.

## Quick Start
```bash
python -m venv .venv && source .venv/bin/activate   # or use conda
pip install -r requirements.txt

# 1) Spot klines (BTCUSDT, 1m) for one week
python binance_dl.py klines --market spot --symbol BTCUSDT --interval 1m   --start 2024-01-01 --end 2024-01-07 --out data/BTCUSDT_1m.csv

# 2) USD-M Futures klines (ETHUSDT, 5m)
python binance_dl.py klines --market usd_futures --symbol ETHUSDT --interval 5m   --start 2024-01-01 --end 2024-02-01 --out data/ETHUSDT_5m.parquet --format parquet

# 3) Funding rates (BTCUSDT perpetual)
python binance_dl.py funding --symbol BTCUSDT --start 2024-01-01 --end 2024-02-01   --out data/BTCUSDT_funding.csv
```

> **Note:** Public endpoints require **no API keys**. The script handles **rate-limits (HTTP 429)** with exponential backoff and resumes pagination safely.

## Supported
- Markets: `spot`, `usd_futures` (USDⓈ-M / fapi), `coin_futures` (coin-M / dapi)
- Endpoints: `klines`, `funding`
- Intervals: Binance standard (1m,3m,5m,15m,30m,1h,2h,4h,6h,8h,12h,1d,3d,1w,1M)
- Output: CSV or Parquet (`--format csv|parquet`)
- Time: `--start`/`--end` as `YYYY-MM-DD` or ISO8601; internally converted to **ms**

## CLI Help
```
python binance_dl.py -h
python binance_dl.py klines -h
python binance_dl.py funding -h
```
