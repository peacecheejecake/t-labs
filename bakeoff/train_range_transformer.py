import argparse, os, yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

from features import add_basic_features
from labeling import build_entries
from device import torch_device
from utils import purged_walk_forward_splits


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if 'open_time_iso' in df.columns and 'timestamp' not in df.columns:
        df = df.rename(columns={'open_time_iso': 'timestamp'})
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce')
        df = df.sort_values('timestamp').reset_index(drop=True)
    return df


def save_scaler(path, mean, scale, feat_cols, lookback):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, mean=np.asarray(mean), scale=np.asarray(scale), feat_cols=np.array(feat_cols), lookback=int(lookback))


def load_scaler(path):
    data = np.load(path, allow_pickle=True)
    return data['mean'], data['scale'], data['feat_cols'].tolist(), int(data['lookback'])


def build_best_worst(df: pd.DataFrame, entries, horizon):
    close = df['close'].values
    best, worst = [], []
    for i in entries:
        j = min(i + horizon, len(close) - 1)
        window = close[i + 1 : j + 1]
        if window.size == 0:
            best.append(0.0); worst.append(0.0); continue
        p0 = close[i]
        best.append(window.max() / p0 - 1.0)
        worst.append(window.min() / p0 - 1.0)
    return np.asarray(best, dtype=np.float32), np.asarray(worst, dtype=np.float32)


class RangeDataset(Dataset):
    def __init__(self, X, best, worst):
        self.X = np.asarray(X, dtype=np.float32)
        self.best = np.asarray(best, dtype=np.float32).reshape(-1, 1)
        self.worst = np.asarray(worst, dtype=np.float32).reshape(-1, 1)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X[idx]),
            torch.from_numpy(self.best[idx]),
            torch.from_numpy(self.worst[idx]),
        )


class RangeTransformer(nn.Module):
    def __init__(self, d_in, d_model=64, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(d_in, d_model)

        layer_kwargs = dict(d_model=d_model, nhead=nhead, dropout=dropout)
        self._batch_first = True
        try:
            nn.TransformerEncoderLayer(**layer_kwargs, batch_first=True)
            layer_kwargs['batch_first'] = True
        except TypeError:
            self._batch_first = False

        self.enc_layers = nn.ModuleList(
            [nn.TransformerEncoderLayer(**layer_kwargs) for _ in range(num_layers)]
        )
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 2),
        )

    def forward(self, x):
        h = self.proj(x)
        if not self._batch_first:
            h = h.transpose(0, 1)
        for layer in self.enc_layers:
            h = layer(h)
        if not self._batch_first:
            h = h.transpose(0, 1)
        h = h[:, -1, :]
        out = self.head(h)
        best = out[:, 0:1]
        worst = out[:, 1:2]
        return best, worst


# def eval_performance(pred_best, pred_worst, true_best, true_worst, cost_bps):
#     cost = cost_bps / 10000.0
#     pred_best = np.asarray(pred_best)
#     pred_worst = np.asarray(pred_worst)
#     true_best = np.asarray(true_best)
#     true_worst = np.asarray(true_worst)

#     # directional accuracy
#     sign_acc_best = (np.sign(pred_best) == np.sign(true_best)).mean()
#     sign_acc_worst = (np.sign(pred_worst) == np.sign(true_worst)).mean()

#     # simple long-taking heuristic: go long when predicted upside beats cost
#     take = pred_best > cost
#     realized = np.where(take, pred_best - cost, 0.0)
#     hit_rate = np.mean((pred_best > 0) & (true_best > 0)) if len(true_best) else 0.0

#     trades = take.sum()
#     turnover = trades / len(take) if len(take) else 0.0
#     pnl = realized.sum()
#     ev = realized.mean() if len(realized) else 0.0
#     vol = realized.std(ddof=1) if len(realized) > 1 else 0.0
#     sharpe = ev / (vol + 1e-8) * np.sqrt(252) if vol > 0 else 0.0

#     # max drawdown on cumulative PnL
#     equity = np.cumsum(realized)
#     if len(equity):
#         peaks = np.maximum.accumulate(equity)
#         drawdowns = equity - peaks
#         max_dd = drawdowns.min()
#     else:
#         max_dd = 0.0

#     return dict(
#         sign_acc_best=sign_acc_best,
#         sign_acc_worst=sign_acc_worst,
#         hit_rate=hit_rate,
#         pnl=pnl,
#         sharpe=sharpe,
#         max_drawdown=max_dd,
#         turnover=turnover,
#         ev=ev,
#         n_trades=int(trades),
#     )


def eval_prediction_metrics(pred_best, pred_worst, true_best, true_worst):
    pred_best = np.asarray(pred_best)
    pred_worst = np.asarray(pred_worst)
    true_best = np.asarray(true_best)
    true_worst = np.asarray(true_worst)

    mae_best = np.mean(np.abs(pred_best - true_best))
    mae_worst = np.mean(np.abs(pred_worst - true_worst))
    sign_acc_best = (np.sign(pred_best) == np.sign(true_best)).mean()
    sign_acc_worst = (np.sign(pred_worst) == np.sign(true_worst)).mean()

    return dict(
        mae_best=mae_best,
        mae_worst=mae_worst,
        sign_acc_best=sign_acc_best,
        sign_acc_worst=sign_acc_worst,
    )
    
    
def backtest_long_short(
    df: pd.DataFrame,
    entries_te,
    horizon: int,
    b_pred: np.ndarray,
    w_pred: np.ndarray,
    cost_bp: float = 5.0,    # 왕복 5bp = 0.05%
    thr: float = 0.001,      # 0.1% 이상 skew일 때만 진입
    trades_per_year: int = 252,  # 하루 1트레이드 가정 (알아서 바꿔도 됨)
):
    close = df["close"].values
    cost = cost_bp * 1e-4

    rets = []
    sides = []   # +1 long, -1 short, 0 flat
    raw_rets = []
    base_rets = []  # underlying horizon return (롱 기준)

    for k, i in enumerate(entries_te):
        j = min(i + horizon, len(close) - 1)
        p0 = close[i]
        ph = close[j]
        if j <= i:
            rets.append(0.0)
            raw_rets.append(0.0)
            base_rets.append(0.0)
            sides.append(0)
            continue

        base_ret = ph / p0 - 1.0
        base_rets.append(base_ret)

        dir_score = (b_pred[k] + w_pred[k]) / 2.0

        if dir_score > 0.02:
            side = 1
        elif dir_score < -0.01:
            side = -1
        else:
            side = 0

        if side == 0:
            rets.append(0.0)
            raw_rets.append(0.0)
            sides.append(0)
            continue

        raw_ret = side * base_ret
        net_ret = raw_ret - cost
        rets.append(net_ret)
        raw_rets.append(raw_ret)
        sides.append(side)

    rets = np.asarray(rets)
    raw_rets = np.asarray(raw_rets)
    sides = np.asarray(sides)
    base_rets = np.asarray(base_rets)

    trade_mask = sides != 0
    n_trades = trade_mask.sum()

    if n_trades == 0:
        print("No trades generated in backtest.")
        return

    # === PnL & Sharpe ===
    mean_trade_ret = rets[trade_mask].mean()
    std_trade_ret = rets[trade_mask].std(ddof=1) + 1e-12
    sharpe_per_trade = mean_trade_ret / std_trade_ret

    # 연 Sharpe (대충) - trades_per_year는 네가 의미에 맞게 조정
    annual_sharpe = sharpe_per_trade * np.sqrt(trades_per_year)

    # equity curve (엔트리 기준 시퀀스로 누적)
    equity = np.cumprod(1.0 + rets)
    final_ret = equity[-1] - 1.0

    # CAGR 근사: trades_per_year 기준
    years = len(rets) / float(trades_per_year)
    cagr = equity[-1] ** (1.0 / max(years, 1e-6)) - 1.0

    # max drawdown
    peak = np.maximum.accumulate(equity)
    dd = equity / peak - 1.0
    max_dd = dd.min()

    # turnover: 엔트리 수 대비 실제 진입 비율
    turnover = n_trades / len(rets)

    # hit rate
    hit_rate = (rets[trade_mask] > 0).mean()
    long_mask = sides == 1
    short_mask = sides == -1
    long_hit = (rets[long_mask] > 0).mean() if long_mask.any() else np.nan
    short_hit = (rets[short_mask] > 0).mean() if short_mask.any() else np.nan

    # tail loss (5% worst trades)
    if (rets[trade_mask] < 0).any():
        tail_5 = np.quantile(rets[trade_mask], 0.05)
    else:
        tail_5 = 0.0

    # 업/다운 사이클별 성능 (horizon 기준)
    up_mask = base_rets > 0
    down_mask = base_rets < 0

    mean_ret_up = rets[up_mask].mean() if up_mask.any() else np.nan
    mean_ret_down = rets[down_mask].mean() if down_mask.any() else np.nan

    print("=== Backtest summary ===")
    print(f"#entries test = {len(rets)}, #trades = {n_trades}, turnover={turnover:.3f}")
    print(f"Hit rate(all trades) = {hit_rate:.3f}")
    print(f"Hit rate(long) = {long_hit:.3f}, Hit rate(short) = {short_hit:.3f}")
    print(f"Mean trade ret = {mean_trade_ret:.4f}, std = {std_trade_ret:.4f}")
    print(f"Sharpe per trade = {sharpe_per_trade:.3f}, annual Sharpe ≈ {annual_sharpe:.3f}")
    print(f"Final equity = {equity[-1]:.3f}, Total return = {final_ret:.3%}, CAGR ≈ {cagr:.3%}")
    print(f"Max drawdown = {max_dd:.3%}")
    print(f"5% worst trade (tail loss) ≈ {tail_5:.3%}")
    print(f"Mean ret when underlying up   = {mean_ret_up:.4%}")
    print(f"Mean ret when underlying down = {mean_ret_down:.4%}")


def main(args):
    cfg = yaml.safe_load(open(args.config))
    df = add_basic_features(load_data(args.data))
    
    print(f"Data loaded: {len(df)} rows.")

    trig = cfg['trigger']; trade = cfg['trade']
    lookback = trade['lookback_bars']; horizon = trade['horizon_bars']
    entries = build_entries(df, trig['d_pct'], lookback, trade['min_spacing_bars'])
    if len(entries) == 0:
        raise RuntimeError("No entries found with current config.")

    # features (unscaled; scaling will be per split)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    feat_cols = [c for c in numeric_cols if c not in ['timestamp','open','high','low','close','volume']]
    X_all = df[feat_cols].values

    best, worst = build_best_worst(df, entries, horizon)

    device = torch_device()
    tf_cfg = cfg['model']['transformer']

    def build_scaled_sequences(train_idx, idx_list, return_scaler=False):
        # fit scaler only on rows touched by train windows
        train_rows = []
        for i in entries[train_idx]:
            start = max(0, i - lookback + 1)
            train_rows.extend(range(start, i + 1))
        train_rows = np.unique(train_rows)
        if len(train_rows) == 0:
            raise RuntimeError("No training rows available for scaling.")
        scaler = StandardScaler().fit(X_all[train_rows])
        X_scaled = scaler.transform(X_all)
        seqs = []
        for idxs in idx_list:
            seqs.append(np.stack([X_scaled[i - lookback + 1 : i + 1] for i in entries[idxs]], axis=0) if len(idxs) else np.empty((0, lookback, X_all.shape[1]), dtype=np.float32))
        if return_scaler:
            return (seqs, scaler)
        return seqs

    def apply_saved_scaler(mean, scale, X):
        return (X - mean) / scale

    def train_one(X_tr, b_tr, w_tr, X_va, b_va, w_va):
        model = RangeTransformer(
            d_in=X_tr.shape[-1],
            d_model=tf_cfg['d_model'],
            nhead=tf_cfg['nhead'],
            num_layers=tf_cfg['num_layers'],
            dropout=tf_cfg['dropout'],
        ).to(device)

        ds_tr = RangeDataset(X_tr, b_tr, w_tr)
        ds_va = RangeDataset(X_va, b_va, w_va) if len(X_va) else None
        batch_size = tf_cfg['batch_size']
        dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0)
        dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0) if ds_va else None

        opt = torch.optim.Adam(model.parameters(), lr=float(tf_cfg['lr']), weight_decay=float(tf_cfg.get('weight_decay', 0.0)))
        loss_fn = nn.L1Loss()

        patience = int(tf_cfg.get('patience', 5))
        best_loss = float('inf')
        best_state = None
        no_improve = 0

        for epoch in range(tf_cfg['epochs']):
            model.train()
            tot = 0.0; steps = 0
            for xb, yb, yw in dl_tr:
                xb, yb, yw = xb.to(device), yb.to(device), yw.to(device)
                opt.zero_grad()
                bhat, what = model(xb)
                loss = loss_fn(bhat, yb) + loss_fn(what, yw)
                loss.backward(); opt.step()
                tot += loss.item(); steps += 1
            train_loss = tot / max(steps, 1)

            val_loss = None
            if dl_va:
                model.eval()
                v_tot = 0.0; v_steps = 0
                with torch.no_grad():
                    for xb, yb, yw in dl_va:
                        xb, yb, yw = xb.to(device), yb.to(device), yw.to(device)
                        bhat, what = model(xb)
                        v_tot += (loss_fn(bhat, yb) + loss_fn(what, yw)).item()
                        v_steps += 1
                val_loss = v_tot / max(v_steps, 1)

            print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}" + (f", val_loss={val_loss:.4f}" if val_loss is not None else ""))

            metric_to_track = val_loss if val_loss is not None else train_loss
            if metric_to_track < best_loss - 1e-6:
                best_loss = metric_to_track
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"Early stopping at epoch {epoch+1} (no improvement for {patience} epochs).")
                    break

        if best_state:
            model.load_state_dict(best_state)
        return model

    n_splits = int(cfg.get('cv', {}).get('n_splits', 1))
    embargo = int(cfg.get('cv', {}).get('embargo_bars', 0))
    use_cv = n_splits > 1

    fold_metrics = []
    last_model = None
    last_scaler = None

    mode = getattr(args, "mode", "train")
    test_only = mode == "test"

    if use_cv and not test_only:
        splits = list(purged_walk_forward_splits(len(entries), n_splits, embargo))
        for fold_id, (tr_idx, te_idx) in enumerate(splits):
            if len(tr_idx) < 2 or len(te_idx) == 0:
                continue
            (X_tr, X_te), scaler = build_scaled_sequences(tr_idx, [tr_idx, te_idx], return_scaler=True)
            b_tr, b_te = best[tr_idx], best[te_idx]
            w_tr, w_te = worst[tr_idx], worst[te_idx]

            # internal train/val split inside train_one
            cut = int(0.85 * len(X_tr))
            model = train_one(X_tr[:cut], b_tr[:cut], w_tr[:cut], X_tr[cut:], b_tr[cut:], w_tr[cut:])
            last_model = model
            last_scaler = scaler

            model.eval()
            dl_te = DataLoader(RangeDataset(X_te, b_te, w_te), batch_size=tf_cfg['batch_size'], shuffle=False, drop_last=False, num_workers=0)
            bhats, whats, ys_b, ys_w = [], [], [], []
            with torch.no_grad():
                for xb, yb, yw in dl_te:
                    xb = xb.to(device)
                    bh, wh = model(xb)
                    bhats.append(bh.cpu()); whats.append(wh.cpu())
                    ys_b.append(yb); ys_w.append(yw)
            if bhats:
                b_pred = torch.cat(bhats, 0).squeeze(1).numpy()
                w_pred = torch.cat(whats, 0).squeeze(1).numpy()
                b_true = torch.cat(ys_b, 0).squeeze(1).numpy()
                w_true = torch.cat(ys_w, 0).squeeze(1).numpy()
                # mae_best = np.mean(np.abs(b_pred - b_true))
                # mae_worst = np.mean(np.abs(w_pred - w_true))
                # metrics = eval_performance(b_pred, w_pred, b_true, w_true, trade.get('cost_bps', 0.0))
                
                pred_metrics = eval_prediction_metrics(b_pred, w_pred, b_true, w_true)

                entries_te = entries[te_idx]
                backtest_long_short(
                    df=df,
                    entries_te=entries_te,
                    horizon=horizon,
                    b_pred=b_pred,
                    w_pred=w_pred,
                    cost_bp=trade.get('cost_bps', 0.0),
                    thr=cfg['strategy'].get('thr', 0.0),
                    trades_per_year=cfg['strategy'].get('trades_per_year', 252),
                )
                fold_metrics.append(dict(fold=fold_id, **pred_metrics))
                print(f"Fold {fold_id}: MAE best={pred_metrics['mae_best']:.4f}, worst={pred_metrics['mae_worst']:.4f}, n_trades={metrics['n_trades']}")
    else:
        # fixed chronological split: 70% train, 15% val, 15% test
        n = len(entries)
        train_end = int(0.7 * n)
        val_end = int(0.85 * n)
        tr_idx = np.arange(0, train_end, dtype=int)
        va_idx = np.arange(train_end, val_end, dtype=int)
        te_idx = np.arange(val_end, n, dtype=int)

        if len(tr_idx) == 0 or len(va_idx) == 0 or len(te_idx) == 0:
            raise RuntimeError("Not enough entries to form train/val/test splits with 70/15/15.")

        if test_only:
            mean, scale, feat_saved, lb_saved = load_scaler(args.scaler_path)
            if feat_saved != feat_cols:
                raise RuntimeError("Feature columns in scaler do not match current data.")
            if lb_saved != lookback:
                raise RuntimeError(f"Lookback mismatch: scaler saved with {lb_saved}, current {lookback}")
            X_scaled = apply_saved_scaler(mean, scale, X_all)
            X_tr = np.stack([X_scaled[i - lookback + 1 : i + 1] for i in entries[tr_idx]], axis=0)
            X_va = np.stack([X_scaled[i - lookback + 1 : i + 1] for i in entries[va_idx]], axis=0)
            X_te = np.stack([X_scaled[i - lookback + 1 : i + 1] for i in entries[te_idx]], axis=0)
            best_tr, best_va, best_te = best[tr_idx], best[va_idx], best[te_idx]
            worst_tr, worst_va, worst_te = worst[tr_idx], worst[va_idx], worst[te_idx]

            model = RangeTransformer(
                d_in=X_tr.shape[-1],
                d_model=tf_cfg['d_model'],
                nhead=tf_cfg['nhead'],
                num_layers=tf_cfg['num_layers'],
                dropout=tf_cfg['dropout'],
            ).to(device)
            state = torch.load(args.model_path, map_location=device)
            model.load_state_dict(state)
            last_model = model
        else:
            (X_tr, X_va, X_te), scaler = build_scaled_sequences(tr_idx, [tr_idx, va_idx, te_idx], return_scaler=True)
            best_tr, best_va, best_te = best[tr_idx], best[va_idx], best[te_idx]
            worst_tr, worst_va, worst_te = worst[tr_idx], worst[va_idx], worst[te_idx]

            model = train_one(X_tr, best_tr, worst_tr, X_va, best_va, worst_va)
            last_model = model
            last_scaler = scaler

        model.eval()
        dl_te = DataLoader(RangeDataset(X_te, best_te, worst_te), batch_size=tf_cfg['batch_size'], shuffle=False, drop_last=False, num_workers=0)
        bhats, whats, ys_b, ys_w = [], [], [], []
        with torch.no_grad():
            for xb, yb, yw in dl_te:
                xb = xb.to(device)
                bh, wh = model(xb)
                bhats.append(bh.cpu()); whats.append(wh.cpu())
                ys_b.append(yb); ys_w.append(yw)
        if bhats:
            b_pred = torch.cat(bhats, 0).squeeze(1).numpy()
            w_pred = torch.cat(whats, 0).squeeze(1).numpy()
            b_true = torch.cat(ys_b, 0).squeeze(1).numpy()
            w_true = torch.cat(ys_w, 0).squeeze(1).numpy()
            # mae_best = np.mean(np.abs(b_pred - b_true))
            # mae_worst = np.mean(np.abs(w_pred - w_true))
            # metrics = eval_performance(b_pred, w_pred, b_true, w_true, trade.get('cost_bps', 0.0))
            pred_metrics = eval_prediction_metrics(b_pred, w_pred, b_true, w_true)
            # print(f"Test MAE best={pred_metrics['mae_best']:.4f}, worst={pred_metrics['mae_worst']:.4f}, n_trades={pred_metrics['n_trades']}")
            for k, v in pred_metrics.items():
                print(f"  {k}: {v:.4f}")
            
            entries_te = entries[te_idx]
            backtest_long_short(
                df=df,
                entries_te=entries_te,
                horizon=horizon,
                b_pred=b_pred,
                w_pred=w_pred,
                cost_bp=trade.get('cost_bps', 0.0),
                thr=cfg['strategy'].get('thr', 0.0),
                trades_per_year=cfg['strategy'].get('trades_per_year', 252),
            )

    if fold_metrics:
        df_metrics = pd.DataFrame(fold_metrics)
        print("\n=== Metrics (per split) ===")
        print(df_metrics.to_string(index=False))
        summary = df_metrics.mean(numeric_only=True)
        print("\n=== Mean across splits ===")
        for k, v in summary.items():
            print(f"{k}: {v:.4f}")
        os.makedirs('results', exist_ok=True)
        df_metrics.to_csv('results/range_transformer_metrics.csv', index=False)
        print("Saved metrics to results/range_transformer_metrics.csv")

    if not test_only and last_scaler is not None:
        save_scaler(args.scaler_path, last_scaler.mean_, last_scaler.scale_, feat_cols, lookback)
        print(f"Saved scaler to {args.scaler_path}")

    if last_model is not None and not test_only:
        os.makedirs('results', exist_ok=True)
        torch.save(last_model.state_dict(), args.model_path)
        print(f"Saved model to {args.model_path}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--mode', choices=['train','test'], default='train', help='train: fit and eval; test: load model and eval only')
    ap.add_argument('--model-path', default='results/range_transformer.pt')
    ap.add_argument('--scaler-path', default='results/range_transformer_scaler.npz')
    args = ap.parse_args()
    main(args)
