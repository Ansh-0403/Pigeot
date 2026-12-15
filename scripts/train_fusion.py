"""Train geocell classifiers that combine StreetCLIP image features with text features.

Modes (all use the same geocells, split, haversine-smoothed loss and schedule):
  vision   image features only (same model as train_geocell.py)
  text     text features only, trained and tested on images that have scene text
  concat   one linear layer on [image, text * mask]
  late     image logits + mask * text logits
  gated    image logits + mask * g * text logits, where g in (0, 1) is predicted per
           image from both branches, so the model can ignore unreliable text

Images without scene text have mask 0, so in late and gated mode they get exactly
the image branch's prediction. Test metrics are reported overall and separately
for images with and without scene text.

    python scripts/train_fusion.py --mode gated --name gated
    python scripts/train_fusion.py --mode gated --text-variant raw --name gated_raw   # overlays left in
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pigeot import OUTPUTS  # noqa: E402
from pigeot.geo import geo_metrics  # noqa: E402
from pigeot.geocells import Geocells  # noqa: E402
from train_geocell import load_split, torch_haversine  # noqa: E402

TEXT_PARTS = ("emb", "script", "readers", "lang", "stats")


def load_text(variant: str, split: str, ids: np.ndarray, parts) -> tuple:
    z = np.load(OUTPUTS / "text" / variant / f"{split}.npz", allow_pickle=True)
    assert (z["ids"] == ids).all(), f"text features for {split} are not in embedding order"
    return np.concatenate([z[p] for p in parts], axis=1).astype(np.float32), z["mask"].astype(np.float32)


class FusionHead(nn.Module):
    def __init__(self, mode: str, d_img: int, d_txt: int, k: int, hidden: int = 512, dropout: float = 0.2,
                 img_hidden: int = 0):
        super().__init__()
        self.mode = mode
        if mode == "concat":
            self.joint = nn.Linear(d_img + d_txt, k)
            return
        if mode != "text":  # PIGEON's linear head, or a one-hidden-layer MLP with --img-hidden
            self.img = nn.Linear(d_img, k) if not img_hidden else nn.Sequential(
                nn.Linear(d_img, img_hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(img_hidden, k))
        if mode != "vision":
            self.txt = nn.Sequential(nn.Linear(d_txt, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, k))
        if mode == "gated":
            self.gate_img = nn.Linear(d_img, 64)
            self.gate_txt = nn.Linear(d_txt, 64)
            self.gate = nn.Sequential(nn.GELU(), nn.Linear(128, 1))

    def forward(self, v, t, m):
        m = m[:, None]
        if self.mode == "vision":
            return self.img(v), None
        if self.mode == "text":
            return self.txt(t), None
        if self.mode == "concat":
            return self.joint(torch.cat([v, t * m], 1)), None
        if self.mode == "late":
            return self.img(v) + m * self.txt(t), None
        g = torch.sigmoid(self.gate(torch.cat([self.gate_img(v), self.gate_txt(t)], 1)))
        return self.img(v) + m * g * self.txt(t), g[:, 0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--mode", choices=["vision", "text", "concat", "late", "gated"], required=True)
    ap.add_argument("--text-variant", default="clean", help="clean (overlays removed) or raw")
    ap.add_argument("--text-parts", nargs="+", default=list(TEXT_PARTS), choices=TEXT_PARTS)
    ap.add_argument("--feature", default="pooled")
    ap.add_argument("--cells", default="geocells_50_500.npz")
    ap.add_argument("--tau", type=float, default=75.0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--img-hidden", type=int, default=0, help="hidden units of an MLP image head (0 = linear)")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = OUTPUTS / "runs" / args.name
    run.mkdir(parents=True, exist_ok=True)

    x_tr, m_tr = load_split("train", args.feature)
    x_te, m_te = load_split("test", args.feature)
    t_tr, mask_tr = load_text(args.text_variant, "train", m_tr["id"].to_numpy(), args.text_parts)
    t_te, mask_te = load_text(args.text_variant, "test", m_te["id"].to_numpy(), args.text_parts)
    cells = Geocells.load(OUTPUTS / args.cells)
    assert len(cells.labels) == len(m_tr), "geocells were built for a different training set"

    rng = np.random.default_rng(args.seed)
    seqs = m_tr["sequence"].fillna(m_tr["id"]).unique()
    val_seqs = set(rng.choice(seqs, int(len(seqs) * args.val_frac), replace=False))
    val = m_tr["sequence"].fillna(m_tr["id"]).isin(val_seqs).to_numpy().copy()  # pandas may return a read-only view
    fit = ~val
    if args.mode == "text":  # text-only model: images with scene text only
        fit &= mask_tr > 0
        val &= mask_tr > 0

    # standardise image features on the fit set, text features on fit images that have text
    mean, std = x_tr[fit].mean(0), x_tr[fit].std(0) + 1e-6
    has = fit & (mask_tr > 0)
    if has.any():
        t_mean, t_std = t_tr[has].mean(0), t_tr[has].std(0) + 1e-6
    else:  # no training image has text (e.g. OCR not run yet): text features stay zero
        t_mean, t_std = np.zeros(t_tr.shape[1], np.float32), np.ones(t_tr.shape[1], np.float32)

    def to_dev(x, mu, sd, msk=None):
        z = (x - mu) / sd
        if msk is not None:
            z = z * msk[:, None]  # images without text get an all-zero text vector
        return torch.from_numpy(z.astype(np.float32)).to(device)

    V, T, M = to_dev(x_tr, mean, std), to_dev(t_tr, t_mean, t_std, mask_tr), torch.from_numpy(mask_tr).to(device)
    Vt, Tt, Mt = to_dev(x_te, mean, std), to_dev(t_te, t_mean, t_std, mask_te), torch.from_numpy(mask_te).to(device)
    y = torch.from_numpy(cells.labels).to(device)
    lat = torch.tensor(m_tr.latitude.values, dtype=torch.float32, device=device)
    lon = torch.tensor(m_tr.longitude.values, dtype=torch.float32, device=device)
    c_lat = torch.tensor(cells.lat, dtype=torch.float32, device=device)
    c_lon = torch.tensor(cells.lon, dtype=torch.float32, device=device)
    fit_idx = torch.from_numpy(np.flatnonzero(fit)).to(device)
    val_idx = np.flatnonzero(val)

    head = FusionHead(args.mode, V.shape[1], T.shape[1], cells.k, dropout=args.dropout,
                      img_hidden=args.img_hidden).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * int(np.ceil(len(fit_idx) / args.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)

    def predict(Vx, Tx, Mx, idx):
        head.eval()
        ks, gs = [], []
        with torch.no_grad():
            for i in range(0, len(idx), 4096):
                b = torch.as_tensor(idx[i:i + 4096], device=device)
                logits, g = head(Vx[b], Tx[b], Mx[b])
                ks.append(logits.argmax(1))
                if g is not None:
                    gs.append(g)
        k = torch.cat(ks).cpu().numpy()
        g = torch.cat(gs).cpu().numpy() if gs else None
        return cells.lat[k], cells.lon[k], cells.country[k], g

    history = []
    for epoch in range(args.epochs):
        head.train()
        perm = fit_idx[torch.randperm(len(fit_idx), device=device)]
        total = 0.0
        for i in range(0, len(perm), args.batch_size):
            b = perm[i:i + args.batch_size]
            logits, _ = head(V[b], T[b], M[b])
            if args.tau > 0:
                d = torch_haversine(lat[b], lon[b], c_lat, c_lon)
                target = torch.softmax(-(d - d.gather(1, y[b][:, None])) / args.tau, dim=1)
                loss = -(target * F.log_softmax(logits, 1)).sum(1).mean()
            else:
                loss = F.cross_entropy(logits, y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        plat, plon, _, _ = predict(V, T, M, val_idx)
        vm = geo_metrics(plat, plon, m_tr.latitude.values[val_idx], m_tr.longitude.values[val_idx])
        history.append({"epoch": epoch + 1, "train_loss": total / len(perm), **vm})
        print(f"epoch {epoch + 1}: loss {total / len(perm):.3f}  val median {vm['median_km']:.0f} km  "
              f"acc@25km {vm['acc@25km']:.1f}%  acc@750km {vm['acc@750km']:.1f}%", flush=True)

    te_idx = np.flatnonzero(mask_te > 0) if args.mode == "text" else np.arange(len(m_te))
    plat, plon, pcountry, gate = predict(Vt, Tt, Mt, te_idx)
    sub = m_te.iloc[te_idx]
    results = {}
    with_text = mask_te[te_idx] > 0
    for name, sel in (("all", np.ones(len(te_idx), bool)), ("with_text", with_text), ("without_text", ~with_text)):
        if sel.any():
            results[name] = geo_metrics(plat[sel], plon[sel], sub.latitude.values[sel], sub.longitude.values[sel],
                                        pcountry[sel], sub.country.values[sel])
    if gate is not None:
        results["gate_mean_with_text"] = float(gate[with_text].mean())
    print("test:", json.dumps(results, indent=2))
    torch.save(head.state_dict(), run / "head.pt")
    (run / "metrics.json").write_text(json.dumps({"args": vars(args), "n_cells": cells.k, "test": results,
                                                  "history": history}, indent=2), encoding="utf-8")
    out = pd.DataFrame({"id": sub["id"].values, "pred_lat": plat, "pred_lon": plon, "pred_country": pcountry,
                        "has_text": with_text})
    if gate is not None:
        out["gate"] = gate
    out.to_parquet(run / "test_predictions.parquet", index=False)


if __name__ == "__main__":
    main()
