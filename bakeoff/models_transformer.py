import math, numpy as np, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
from device import torch_device

class SeqDataset(Dataset):
    def __init__(self, X, y_mu, y_sig):
        self.X = np.asarray(X, dtype=np.float32)
        self.y_mu = np.asarray(y_mu, dtype=np.float32).reshape(-1, 1)
        self.y_sig = np.asarray(y_sig, dtype=np.float32).reshape(-1, 1)
    def __len__(self): 
        return self.X.shape[0]
    def __getitem__(self, i): 
        return (
            torch.from_numpy(self.X[i]),
            torch.from_numpy(self.y_mu[i]),
            torch.from_numpy(self.y_sig[i]),
        )

class TinyTransformer(nn.Module):
    def __init__(self, d_in, d_model=64, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(d_in, d_model)

        # Older torch versions don't support batch_first on TransformerEncoderLayer.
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
        self.head_mu = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
        self.head_logsig = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
    def forward(self, x):
        h = self.proj(x)
        if not self._batch_first:
            h = h.transpose(0, 1)
        for layer in self.enc_layers:
            h = layer(h)
        if not self._batch_first:
            h = h.transpose(0, 1)
        h = h[:, -1, :]
        mu = self.head_mu(h)
        logsig = self.head_logsig(h)
        sig = torch.nn.functional.softplus(logsig) + 1e-5
        return mu, sig

def gaussian_nll(mu, sig, y):
    return 0.5*torch.log(sig**2) + 0.5*((y-mu)**2)/(sig**2 + 1e-12)

def train_transformer(X_tr, mu_tr, sig_tr, X_va, mu_va, sig_va, cfg):
    device = torch_device()
    model = TinyTransformer(d_in=X_tr.shape[-1], d_model=cfg['d_model'], nhead=cfg['nhead'], num_layers=cfg['num_layers'], dropout=cfg['dropout']).to(device)
    
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg['lr']), weight_decay=float(cfg.get('weight_decay', 0.0)))
    ds_tr = SeqDataset(X_tr, mu_tr, sig_tr)
    ds_va = SeqDataset(X_va, mu_va, sig_va)
    dl_tr = DataLoader(ds_tr, batch_size=cfg['batch_size'], shuffle=True, drop_last=True, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=cfg['batch_size'], shuffle=False, num_workers=0)
    best = math.inf; best_state=None
    
    for epoch in range(cfg['epochs']):
        model.train()
        for xb, ymu, ysig in dl_tr:
            xb, ymu, ysig = xb.to(device), ymu.to(device), ysig.to(device)
            opt.zero_grad()
            mu_hat, sig_hat = model(xb)
            loss = gaussian_nll(mu_hat, sig_hat, ymu).mean() + 0.1*torch.nn.functional.l1_loss(sig_hat, ysig)
            loss.backward(); opt.step()
        # val
        model.eval()    
        with torch.no_grad():
            val_losses = []
            for xb, ymu, ysig in dl_va:
                xb, ymu, ysig = xb.to(device), ymu.to(device), ysig.to(device)
                mu_hat, sig_hat = model(xb)
                vloss = gaussian_nll(mu_hat, sig_hat, ymu).mean().item()
                val_losses.append(vloss)
            v = float(np.mean(val_losses)) if val_losses else float('inf')
            # if epoch % 1 == 0:
                # print(f"      Epoch {epoch + 1}: train_loss={loss.item():.4f}, val_loss={v:.4f}")
            if v < best:
                best = v
                best_state = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k,v in model.state_dict().items()}
    
    if best_state:
        model.load_state_dict(best_state)
        
    return model

def predict_mu_sig(model, X_te):
    model.eval()
    device = next(model.parameters()).device
    X_te = np.asarray(X_te, dtype=np.float32)
    if len(X_te) == 0:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    ds = TensorDataset(torch.from_numpy(X_te))
    dl = DataLoader(ds, batch_size=1024, shuffle=False, num_workers=0)

    mu_out, sig_out = [], []
    with torch.no_grad():
        for (xb,) in dl:
            xb = xb.to(device)
            mu, sig = model(xb)
            mu_out.append(mu.cpu())
            sig_out.append(sig.cpu())
    mu_all = torch.cat(mu_out, dim=0).numpy().ravel()
    sig_all = torch.cat(sig_out, dim=0).numpy().ravel()
    return mu_all, sig_all
