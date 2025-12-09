## Expected columns in data CSV
- timestamp (ISO8601 or unix seconds)
- open, high, low, close (float)
- volume (float)

The scripts will compute:
- returns `r1 = close.pct_change()` and rolling statistics as features.
