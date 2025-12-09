# Barrier EV Bake-off: LightGBM Gate vs Transformer

This template runs a **like-for-like** comparison under the **same features** and **purged walk-forward splits**:
- **Model A (gate):** LightGBM classifier → predicts TP-before-SL probability `p_win`.
- **Model B (minimal Transformer):** predicts `(mu, sigma)` for forward return → converts to barrier `p_win` with first-passage formula.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate  # or use conda
pip install -r requirements.txt
python run_bakeoff.py --data data/sample_prices.csv --config config.yaml
```

### Inputs
- CSV with columns: `timestamp, open, high, low, close, volume` (UTC ISO8601 or epoch). Add more cols if you want.
- Edit **config.yaml** to set the drop trigger `d`, barriers grid `(u,v)`, costs `c`, lookback, horizon `tau`, and CV splits.

### Outputs
- `results/summary.csv` – EV/log-growth, AUC/Brier, calibration per split & model
- `results/predictions_*.parquet` – per-event predictions
- Prints a small leaderboard (after-cost EV per trade)

### Notes
- Code is intentionally compact. Replace the minimal Transformer with your PatchTST/TFT/iTransformer implementation.
- All evaluation is **after** applying costs (fees+slippage) and the **breakeven gate** for Model A.
