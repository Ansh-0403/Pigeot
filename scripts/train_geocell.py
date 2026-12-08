"""Train and evaluate a geocell classifier on precomputed embeddings.

This reproduces PIGEON's fine-tuning stage at small scale: a linear layer on
frozen StreetCLIP features, predicting semantic geocells, trained against
haversine-smoothed soft labels. Each run writes metrics to
outputs/runs/<name>/metrics.json.

    python scripts/train_geocell.py --name vision_baseline
    python scripts/train_geocell.py --name no_smoothing --tau 0          # ablation: hard labels
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pigeot import DATA, OUTPUTS  # noqa: E402
from pigeot.geo import geo_metrics  # noqa: E402
from pigeot.geocells import Geocells, build_geocells  # noqa: E402


def load_split(split: str, feature: str):
    emb_dir = OUTPUTS / "embeddings" / split
    x = np.load(emb_dir / f"{feature}.npy").astype(np.float32)
    ids = np.load(emb_dir / "ids.npy", allow_pickle=True)
    meta = pd.read_parquet(DATA / "osv5m" / f"{split}.parquet").set_index("id").loc[ids].reset_index()
    return x, meta


def torch_haversine(lat1, lon1, lat2, lon2):
    """(B,) x (K,) -> (B, K) distances in km, all inputs in degrees."""
    lat1, lon1 = torch.deg2rad(lat1)[:, None], torch.deg2rad(lon1)[:, None]
    lat2, lon2 = torch.deg2rad(lat2)[None, :], torch.deg2rad(lon2)[None, :]
    a = torch.sin((lat2 - lat1) / 2) ** 2 + torch.cos(lat1) * torch.cos(lat2) * torch.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * torch.asin(torch.sqrt(a.clamp(0, 1)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--feature", default="pooled", help="embedding file to use: pooled or proj")
    ap.add_argument("--min-cell", type=int, default=50)
    ap.add_argument("--max-cell", type=int, default=500)
    ap.add_argument("--tau", type=float, default=75.0, help="haversine smoothing in km; 0 = hard labels")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = OUTPUTS / "runs" / args.name
    run.mkdir(parents=True, exist_ok=True)

    x_tr, m_tr = load_split("train", args.feature)
    x_te, m_te = load_split("test", args.feature)

    cell_file = OUTPUTS / f"geocells_{args.min_cell}_{args.max_cell}.npz"
    if cell_file.exists():
        cells = Geocells.load(cell_file)
    else:
        cells = build_geocells(m_tr, args.min_cell, args.max_cell, args.seed)
        cells.save(cell_file)
    print(f"{cells.k} geocells for {len(m_tr)} training images")

    # Hold out whole sequences so near-duplicate frames don't leak into validation.
    rng = np.random.default_rng(args.seed)
    seqs = m_tr["sequence"].fillna(m_tr["id"]).unique()
    val_seqs = set(rng.choice(seqs, int(len(seqs) * args.val_frac), replace=False))
    val = m_tr["sequence"].fillna(m_tr["id"]).isin(val_seqs).to_numpy()

    mean, std = x_tr[~val].mean(0), x_tr[~val].std(0) + 1e-6
    norm = lambda x: torch.from_numpy((x - mean) / std).to(device)  # noqa: E731
    X, Xv, Xt = norm(x_tr[~val]), norm(x_tr[val]), norm(x_te)
    y = torch.from_numpy(cells.labels[~val]).to(device)
    lat = torch.tensor(m_tr.latitude.values[~val], dtype=torch.float32, device=device)
    lon = torch.tensor(m_tr.longitude.values[~val], dtype=torch.float32, device=device)
    c_lat = torch.tensor(cells.lat, dtype=torch.float32, device=device)
    c_lon = torch.tensor(cells.lon, dtype=torch.float32, device=device)

    head = torch.nn.Linear(X.shape[1], cells.k).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(X) / args.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)

    def predict(feats):
        with torch.no_grad():
            k = torch.cat([head(feats[i:i + 4096]).argmax(1) for i in range(0, len(feats), 4096)]).cpu().numpy()
        return cells.lat[k], cells.lon[k], cells.country[k]

    history = []
    for epoch in range(args.epochs):
        head.train()
        perm = torch.randperm(len(X), device=device)
        total = 0.0
        for i in range(0, len(X), args.batch_size):
            b = perm[i:i + args.batch_size]
            logits = head(X[b])
            if args.tau > 0:
                d = torch_haversine(lat[b], lon[b], c_lat, c_lon)
                d_true = d.gather(1, y[b][:, None])
                target = torch.softmax(-(d - d_true) / args.tau, dim=1)
                loss = -(target * F.log_softmax(logits, 1)).sum(1).mean()
            else:
                loss = F.cross_entropy(logits, y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        head.eval()
        plat, plon, _ = predict(Xv)
        vm = geo_metrics(plat, plon, m_tr.latitude.values[val], m_tr.longitude.values[val])
        history.append({"epoch": epoch + 1, "train_loss": total / len(X), **vm})
        print(f"epoch {epoch + 1}: loss {total / len(X):.3f}  val median {vm['median_km']:.0f} km  "
              f"val acc@25km {vm['acc@25km']:.1f}%  acc@750km {vm['acc@750km']:.1f}%", flush=True)

    plat, plon, pcountry = predict(Xt)
    test = geo_metrics(plat, plon, m_te.latitude.values, m_te.longitude.values, pcountry, m_te.country.values)
    print("test:", json.dumps(test, indent=2))
    torch.save(head.state_dict(), run / "head.pt")
    (run / "metrics.json").write_text(json.dumps({"args": vars(args), "n_cells": cells.k, "test": test,
                                                  "history": history}, indent=2), encoding="utf-8")
    pd.DataFrame({"id": m_te["id"], "pred_lat": plat, "pred_lon": plon, "pred_country": pcountry}) \
        .to_parquet(run / "test_predictions.parquet", index=False)


if __name__ == "__main__":
    main()
