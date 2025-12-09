import numpy as np
from utils import p_hit, breakeven_p

def eval_classifier_ev(p_hat, y_true, u, v, cost):
    p_be = breakeven_p(u, v, cost)
    take = p_hat >= p_be
    ret = (np.where(y_true==1, u, -v) - cost) * take.astype(float)
    return dict(
        p = p_be,
        n_trades = int(take.sum()),
        ev_per_event = float(ret.mean()),
        ev_per_trade = float(ret[take].mean()) if take.any() else float('nan'),
        trade_rate = float(take.mean())
    )

def eval_transformer_ev(mu_hat, sig_hat, y_true, u, v, cost):
    p = np.array([p_hit(u, v, mu, sig) for mu, sig in zip(mu_hat, sig_hat)])
    ev = p*u - (1-p)*v - cost
    take = ev > 0
    ret = (np.where(y_true==1, u, -v) - cost) * take.astype(float)
    return dict(
        p = p,
        n_trades = int(take.sum()),
        ev_per_event = float(ret.mean()),
        ev_per_trade = float(ret[take].mean()) if take.any() else float('nan'),
        trade_rate = float(take.mean())
    )
