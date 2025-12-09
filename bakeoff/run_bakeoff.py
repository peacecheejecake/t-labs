import argparse, os, yaml, numpy as np, pandas as pd
from features import add_basic_features
from labeling import build_entries, label_tp_sl
from utils import purged_walk_forward_splits
from models_lgbm import train_lgbm, evaluate_lgbm
from models_transformer import train_transformer, predict_mu_sig
from evaluate import eval_classifier_ev, eval_transformer_ev
from sklearn.preprocessing import StandardScaler

def load_data(path):
    df = pd.read_csv(path)
    if 'open_time_iso' in df.columns and 'timestamp' not in df.columns:
        df = df.rename(columns={'open_time_iso': 'timestamp'})
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce')
        df = df.sort_values('timestamp').reset_index(drop=True)
    return df

def build_targets_for_transformer(df, entries, horizon):
    close = df['close'].values
    r1 = df['close'].pct_change().fillna(0.0).values
    mu = []
    sig = []
    for i in entries:
        j = min(i + horizon, len(close)-1)
        mu.append( (close[j] - close[i]) / close[i] )
        sig.append( float(np.std(r1[i+1:j+1])) )
    mu = np.array(mu)
    sig = np.maximum(np.array(sig), 1e-6)
    return mu, sig

def main(args):
    cfg = yaml.safe_load(open(args.config))
    df = add_basic_features(load_data(args.data))
    
    trig = cfg['trigger']
    trade = cfg['trade']
    entries = build_entries(df, trig['d_pct'], trade['lookback_bars'], trade['min_spacing_bars'])

    # Select only numeric columns for features, excluding specific raw data columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    feat_cols = [c for c in numeric_cols if c not in ['timestamp','open','high','low','close','volume']]
    X_all = df[feat_cols].values
    X_gate = X_all[entries]

    lookback = trade['lookback_bars']
    X_seq = np.stack([X_all[i-lookback+1:i+1] for i in entries], axis=0)

    mu_all, sig_all = build_targets_for_transformer(df, entries, trade['horizon_bars'])

    n = len(entries)
    splits = list(purged_walk_forward_splits(n, cfg['cv']['n_splits'], cfg['cv']['embargo_bars']))
    if not splits:
        raise RuntimeError("Not enough data for CV.")

    cost = cfg['trade']['cost_bps'] / 10000.0
    pairs = cfg['barriers']['pairs']
    results = []

    for (u_pct, v_pct) in pairs:
        u = u_pct / 100.0
        v = v_pct / 100.0
        print(f"Processing Pair: u={u_pct}, v={v_pct}")
        y_all, y_ret, y_hold = label_tp_sl(df, entries, u, v, trade['horizon_bars'])

        fold_rows = []
        for fold_id, (tr_idx, te_idx) in enumerate(splits):
            if len(tr_idx) < 20 or len(te_idx) < 5: 
                continue
            k = int(0.85*len(tr_idx))
            tr_sub, va_sub = tr_idx[:k], tr_idx[k:]

            scaler = StandardScaler().fit(X_gate[tr_sub])
            Xtr_g, Xva_g, Xte_g = scaler.transform(X_gate[tr_sub]), scaler.transform(X_gate[va_sub]), scaler.transform(X_gate[te_idx])
            ytr, yva, yte = y_all[tr_sub], y_all[va_sub], y_all[te_idx]
            print(f"  Fold {fold_id}: Training LGBM...")
            clf = train_lgbm(Xtr_g, ytr, Xva_g, yva, cfg['model']['lgbm'])
            p_hat, auc, brier = evaluate_lgbm(clf, Xte_g, yte)
            ev_gate = eval_classifier_ev(p_hat, yte, u, v, cost)

            Xtr_t, Xva_t, Xte_t = X_seq[tr_sub], X_seq[va_sub], X_seq[te_idx]
            mu_tr, mu_va, mu_te = mu_all[tr_sub], mu_all[va_sub], mu_all[te_idx]
            sg_tr, sg_va, sg_te = sig_all[tr_sub], sig_all[va_sub], sig_all[te_idx]
            print(f"  Fold {fold_id}: Training Transformer...")
            model = train_transformer(Xtr_t, mu_tr, sg_tr, Xva_t, mu_va, sg_va, cfg['model']['transformer'])
            mu_hat, sig_hat = predict_mu_sig(model, Xte_t)
            ev_tf = eval_transformer_ev(mu_hat, sig_hat, yte, u, v, cost)

            fold_rows.append(dict(
                fold=fold_id, u=u_pct, v=v_pct, auc=auc, brier=brier,
                gate_n_trades=ev_gate['n_trades'], gate_ev_event=ev_gate['ev_per_event'], gate_ev_trade=ev_gate['ev_per_trade'], gate_trade_rate=ev_gate['trade_rate'],
                tf_n_trades=ev_tf['n_trades'], tf_ev_event=ev_tf['ev_per_event'], tf_ev_trade=ev_tf['ev_per_trade'], tf_trade_rate=ev_tf['trade_rate'],
            ))

        if fold_rows:
            out = pd.DataFrame(fold_rows)
            os.makedirs('results', exist_ok=True)
            out.to_parquet(f'results/predictions_u{u_pct}_v{v_pct}.parquet', index=False)
            results.append(out)

    if results:
        summary = pd.concat(results, axis=0).groupby(['u','v']).mean(numeric_only=True).reset_index()
        summary.to_csv('results/summary.csv', index=False)
        print("\n=== Leaderboard (mean across folds) ===")
        print(summary[['u','v','gate_n_trades','tf_n_trades','gate_ev_event','tf_ev_event','gate_ev_trade','tf_ev_trade','auc','brier']].to_string(index=False))
    else:
        print("No results written. Check lengths and config.")

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--config', required=True)
    main(ap.parse_args())
