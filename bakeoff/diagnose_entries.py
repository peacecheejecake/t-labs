import yaml, pandas as pd
from labeling import build_entries
from run_bakeoff import load_data

def diagnose():
    cfg = yaml.safe_load(open('config_1m.yaml'))
    df = load_data('data/BTCUSDT_1m.csv')
    print(f"Data length: {len(df)}")
    
    trig = cfg['trigger']
    trade = cfg['trade']
    entries = build_entries(df, trig['d_pct'], trade['lookback_bars'], trade['min_spacing_bars'])
    print(f"Number of entries with d_pct={trig['d_pct']}: {len(entries)}")

    # Try smaller d_pct
    for d in [0.5, 0.1, 0.05]:
        entries = build_entries(df, d, trade['lookback_bars'], trade['min_spacing_bars'])
        print(f"Number of entries with d_pct={d}: {len(entries)}")

if __name__ == "__main__":
    diagnose()
