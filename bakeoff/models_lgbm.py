import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.dummy import DummyClassifier

def _as_np(X):
    return np.asarray(X)

def _ensure_frame(X):
    arr = _as_np(X)
    cols = [f"f{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=cols)

def _default_lgbm_params(user_params):
    defaults = dict(
        force_col_wise=True,      # safer on small datasets
        min_data_in_leaf=2,       # allow growth with very small folds
        min_split_gain=0.0,
        verbose=-1,               # quiet repeated gain warnings
    )
    out = defaults.copy()
    out.update(user_params or {})
    return out

def train_lgbm(X_tr, y_tr, X_va, y_va, params):
    X_tr = _ensure_frame(X_tr) 
    X_va = _ensure_frame(X_va)
    
    y_tr = _as_np(y_tr)
    y_va = _as_np(y_va)

    # If the training fold has a single class, fall back to a dummy model to avoid LGBM split warnings.
    if len(np.unique(y_tr)) < 2:
        clf = DummyClassifier(strategy='prior')
        clf.fit(X_tr, y_tr)
        return clf

    p = _default_lgbm_params(params)
    clf = lgb.LGBMClassifier(**p)
    clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric='auc')
    return clf

def evaluate_lgbm(clf, X_te, y_te):
    X_te = _ensure_frame(X_te)
    p = clf.predict_proba(X_te)[:,1]
    auc = roc_auc_score(y_te, p) if len(np.unique(y_te))>1 else float('nan')
    brier = brier_score_loss(y_te, p)
    return p, auc, brier
