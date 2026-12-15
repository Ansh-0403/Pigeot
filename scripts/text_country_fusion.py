"""Fuse a text-to-country classifier into the frozen vision geocell model.

The jointly trained fusion heads (train_fusion.py) did worse than vision alone on
images with scene text. Two reasons: only ~9k training images have scene text, too
few to learn 960 geocells from text, and the gate was fitted on training images the
text head had memorised, so it trusted the text too much. This script avoids both:

  1. the vision head from train_fusion.py --mode vision is kept fixed, so images
     without text get exactly the vision prediction;
  2. a small MLP predicts the *country* from the text features (a much easier
     target), trained on the fit split's images with text, early-stopped on the
     validation split;
  3. on images with text, each geocell's score becomes
         image logit + w * (log p(country | text) - b * log prior(country)),
     applied only when the text classifier's top probability is at least t.
     w, b and t are chosen by grid search on the validation split's images with
     text, which neither model was trained on. The test split is used once.

    python scripts/text_country_fusion.py
    python scripts/text_country_fusion.py --text-variant raw --name tcf_raw
    python scripts/text_country_fusion.py --gazetteer --name tcf_gaz

With --gazetteer, place names matched in the text (pigeot/gazetteer.py) add a third
term g * log p(cell | names), with g, the kernel width and a population cutoff for
candidate places also chosen on validation.
"""
import argparse
import itertools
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
from train_fusion import TEXT_PARTS, FusionHead, load_text  # noqa: E402
from train_geocell import load_split  # noqa: E402
from pigeot import DATA  # noqa: E402
from pigeot.gazetteer import Gazetteer, cell_log_density, learn_stop_names  # noqa: E402

W_GRID = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
B_GRID = [0.0, 0.5, 1.0]
T_GRID = [0.0, 0.3, 0.5, 0.7, 0.9]
G_GRID = [0.0, 0.1, 0.25, 0.5, 1.0]
SIGMA_GRID = [50.0, 200.0]
MINPOP_GRID = [0, 15000]
REF_K = [5, 10, 20, 40]          # retrieval refinement: cells searched,
REF_T = [0.01, 0.02, 0.05]       # similarity temperature,
REF_M = [1, 3]                   # and number of neighbours averaged


def score(m: dict) -> float:
    """Mean accuracy over the 25-2500 km thresholds: steadier than the median on a few hundred images."""
    return float(np.mean([m[f"acc@{t}km"] for t in (25, 200, 750, 2500)]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="tcf")
    ap.add_argument("--vision-run", default="f_vision", help="train_fusion.py --mode vision run to keep fixed")
    ap.add_argument("--text-variant", default="clean")
    ap.add_argument("--cells", default="geocells_50_500.npz")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gazetteer", action="store_true", help="add GeoNames place-name matches as a third term")
    ap.add_argument("--refine", action="store_true",
                    help="refine every prediction by retrieving similar training images (pigeot/refine.py)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = OUTPUTS / "runs" / args.name
    run.mkdir(parents=True, exist_ok=True)

    x_tr, m_tr = load_split("train", "pooled")
    x_te, m_te = load_split("test", "pooled")
    t_tr, mask_tr = load_text(args.text_variant, "train", m_tr["id"].to_numpy(), TEXT_PARTS)
    t_te, mask_te = load_text(args.text_variant, "test", m_te["id"].to_numpy(), TEXT_PARTS)
    cells = Geocells.load(OUTPUTS / args.cells)

    # the same sequence-level validation split as train_fusion.py, so the vision head never saw it
    rng = np.random.default_rng(args.seed)
    seq = m_tr["sequence"].fillna(m_tr["id"])
    val_seqs = set(rng.choice(seq.unique(), int(seq.nunique() * args.val_frac), replace=False))
    val = seq.isin(val_seqs).to_numpy().copy()
    fit = ~val
    fit_t, val_t, te_t = fit & (mask_tr > 0), val & (mask_tr > 0), mask_te > 0
    print(f"images with text: fit {fit_t.sum()}, val {val_t.sum()}, test {te_t.sum()}", flush=True)

    # --- frozen vision head --------------------------------------------------------
    mean, std = x_tr[fit].mean(0), x_tr[fit].std(0) + 1e-6
    v_args = json.loads((OUTPUTS / "runs" / args.vision_run / "metrics.json").read_text(encoding="utf-8"))["args"]
    head = FusionHead("vision", x_tr.shape[1], t_tr.shape[1], cells.k, dropout=v_args.get("dropout", 0.2),
                      img_hidden=v_args.get("img_hidden", 0)).to(device)
    head.load_state_dict(torch.load(OUTPUTS / "runs" / args.vision_run / "head.pt", map_location=device))
    head.eval()

    def img_logits(x):
        with torch.no_grad():
            return head.img(torch.from_numpy((x - mean) / std).float().to(device)).cpu().numpy()

    L_val, L_te = img_logits(x_tr[val_t]), img_logits(x_te[te_t])

    # --- text -> country classifier --------------------------------------------------
    countries = sorted(set(m_tr["country"].dropna()) | set(cells.country))
    cidx = {c: i for i, c in enumerate(countries)}
    cell_c = np.array([cidx[c] for c in cells.country])
    y_tr = np.array([cidx.get(c, -1) for c in m_tr["country"]])
    t_mean, t_std = t_tr[fit_t].mean(0), t_tr[fit_t].std(0) + 1e-6
    T = lambda a: torch.from_numpy(((a - t_mean) / t_std).astype(np.float32)).to(device)  # noqa: E731
    Xf, yf = T(t_tr[fit_t & (y_tr >= 0)]), torch.from_numpy(y_tr[fit_t & (y_tr >= 0)]).to(device)
    Xv, yv = T(t_tr[val_t]), y_tr[val_t]

    clf = nn.Sequential(nn.Dropout(0.1), nn.Linear(Xf.shape[1], args.hidden), nn.GELU(), nn.Dropout(args.dropout),
                        nn.Linear(args.hidden, len(countries))).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=0.05)
    best, best_state, history = -1.0, None, []
    for epoch in range(args.epochs):
        clf.train()
        perm = torch.randperm(len(Xf), device=device)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            loss = F.cross_entropy(clf(Xf[b]), yf[b], label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        clf.eval()
        with torch.no_grad():
            acc = float((clf(Xv).argmax(1).cpu().numpy() == yv).mean() * 100)
        history.append({"epoch": epoch + 1, "val_country_acc": acc})
        if acc > best:
            best, best_state = acc, {k: v.clone() for k, v in clf.state_dict().items()}
    clf.load_state_dict(best_state)
    clf.eval()
    print(f"text -> country: best val accuracy {best:.1f}% on {val_t.sum()} images", flush=True)

    with torch.no_grad():
        P_val = F.log_softmax(clf(Xv), 1).cpu().numpy()
        P_te = F.log_softmax(clf(T(t_te[te_t])), 1).cpu().numpy()
    counts = np.bincount(yf.cpu().numpy(), minlength=len(countries)) + 1.0
    log_prior = np.log(counts / counts.sum())

    # --- optional gazetteer term ------------------------------------------------------
    G_val = G_te = {(0.0, 0): None}
    n_names = {}
    if args.gazetteer:
        gaz = Gazetteer(DATA / "geonames" / "cities500.txt")
        tx = {s: pd.read_parquet(OUTPUTS / "text" / args.text_variant / f"{s}.parquet").set_index("id").text
              for s in ("train", "test")}
        mf = m_tr[fit_t]
        stop = learn_stop_names(gaz, tx["train"].loc[mf.id], mf.latitude.values, mf.longitude.values)
        c_val = [gaz.candidates(t) for t in tx["train"].loc[m_tr[val_t].id]]
        c_te = [gaz.candidates(t) for t in tx["test"].loc[m_te[te_t].id]]

        def dens(cands, sigma, minpop):
            out = np.zeros((len(cands), cells.k), np.float32)
            for i, c in enumerate(cands):
                c = {n: r[gaz.pop[r] >= minpop] for n, r in c.items() if n not in stop}
                c = {n: r for n, r in c.items() if len(r)}
                if c:  # images without a match get no gazetteer term
                    out[i] = cell_log_density(gaz, c, cells.lat, cells.lon, sigma)
            return out

        G_val = {(sg, mp): dens(c_val, sg, mp) for sg in SIGMA_GRID for mp in MINPOP_GRID}
        G_te = {(sg, mp): dens(c_te, sg, mp) for sg in SIGMA_GRID for mp in MINPOP_GRID}
        n_names = {"stop_names": len(stop),
                   "val_images_with_match": int(sum(any(n not in stop for n in c) for c in c_val)),
                   "test_images_with_match": int(sum(any(n not in stop for n in c) for c in c_te))}
        print(f"gazetteer: {n_names}", flush=True)

    def fused_scores(L, P, w, b, t, G=None, g=0.0):
        bonus = (P - b * log_prior)[:, cell_c]
        on = np.exp(P.max(1)) >= t
        s = L + w * bonus * on[:, None]
        if G is not None and g > 0:
            s = s + g * G
        return s

    def fuse(*a, **kw):
        return fused_scores(*a, **kw).argmax(1)

    def metrics(k, meta):
        return geo_metrics(cells.lat[k], cells.lon[k], meta.latitude.values, meta.longitude.values,
                           cells.country[k], meta.country.values)

    # --- choose w, b, t on validation -------------------------------------------------
    mv = m_tr[val_t]
    grid = []
    g_grid = G_GRID if args.gazetteer else [0.0]
    for (w, b, t), (sg, mp), g in itertools.product(itertools.product(W_GRID, B_GRID, T_GRID), G_val, g_grid):
        if (w == 0 and (b, t) != (0.0, 0.0)) or (g == 0 and (sg, mp) != next(iter(G_val))):
            continue
        m = metrics(fuse(L_val, P_val, w, b, t, G_val[(sg, mp)], g), mv)
        grid.append({"w": w, "b": b, "t": t, "g": g, "sigma": sg, "minpop": mp, "score": score(m),
                     "median_km": m["median_km"], "country_acc": m["country_acc"]})
    grid.sort(key=lambda r: (-r["score"], r["w"] + r["g"]))
    best_row = grid[0]
    w, b, t, g, sg, mp = (best_row[k] for k in ("w", "b", "t", "g", "sigma", "minpop"))
    base_val = next(r for r in grid if r["w"] == 0 and r["g"] == 0)
    print(f"val: vision score {base_val['score']:.2f} -> fused {best_row['score']:.2f} with "
          f"w={w} b={b} t={t} g={g} sigma={sg} minpop={mp}", flush=True)

    # --- test, once ---------------------------------------------------------------------
    mt = m_te[te_t]
    k_vis, k_fus = fuse(L_te, P_te, 0, 0, 0), fuse(L_te, P_te, w, b, t, G_te[(sg, mp)], g)
    text_country = np.array(countries)[P_te.argmax(1)]
    results = {
        "with_text": {"vision": metrics(k_vis, mt), "fused": metrics(k_fus, mt),
                      "text_country_acc": float((text_country == mt.country.values).mean() * 100),
                      "pct_fusion_applied": float((np.exp(P_te.max(1)) >= t).mean() * 100) if w > 0 else 0.0},
    }
    vis = pd.read_parquet(OUTPUTS / "runs" / args.vision_run / "test_predictions.parquet")
    assert (vis["id"].values == m_te["id"].values).all()
    plat, plon, pc = vis.pred_lat.values.copy(), vis.pred_lon.values.copy(), vis.pred_country.values.copy()
    plat[te_t], plon[te_t], pc[te_t] = cells.lat[k_fus], cells.lon[k_fus], cells.country[k_fus]
    results["all"] = {"vision": geo_metrics(vis.pred_lat, vis.pred_lon, m_te.latitude, m_te.longitude,
                                            vis.pred_country, m_te.country),
                      "fused": geo_metrics(plat, plon, m_te.latitude, m_te.longitude, pc, m_te.country)}
    print("test:", json.dumps(results, indent=2), flush=True)

    # --- optional retrieval refinement, applied to every image ------------------------------
    refine = {}
    if args.refine:
        from pigeot.refine import Retriever
        S_val = img_logits(x_tr[val])
        S_val[val_t[val]] = fused_scores(L_val, P_val, w, b, t, G_val[(sg, mp)], g)
        S_te = img_logits(x_te)
        S_te[te_t] = fused_scores(L_te, P_te, w, b, t, G_te[(sg, mp)], g)
        mva = m_tr[val]
        ret = Retriever(x_tr[fit], cells.labels[fit], m_tr.latitude.values[fit], m_tr.longitude.values[fit], device)
        rgrid = []
        for K, temp, mm in itertools.product(REF_K, REF_T, REF_M):
            la, lo, _ = ret.refine(S_val, x_tr[val], K, temp, mm)
            gm = geo_metrics(la, lo, mva.latitude.values, mva.longitude.values)
            rgrid.append({"K": K, "T": temp, "m": mm, "score": score(gm), "median_km": gm["median_km"],
                          "acc@25km": gm["acc@25km"]})
        rgrid.sort(key=lambda r: -r["score"])
        K, temp, mm = rgrid[0]["K"], rgrid[0]["T"], rgrid[0]["m"]
        centre_val = score(metrics(S_val.argmax(1), mva))
        print(f"val (all images): cell centre score {centre_val:.2f} -> refined {rgrid[0]['score']:.2f} "
              f"with K={K} T={temp} m={mm}", flush=True)
        del ret
        torch.cuda.empty_cache()
        # test: the database is the whole training split
        ret = Retriever(x_tr, cells.labels, m_tr.latitude.values, m_tr.longitude.values, device)
        rlat, rlon, bi = ret.refine(S_te, x_te, K, temp, mm)
        rcountry = m_tr.country.values[bi]
        k_te = S_te.argmax(1)
        final = {}
        for part, sel in (("all", np.ones(len(m_te), bool)), ("with_text", te_t), ("without_text", ~te_t)):
            ms = m_te[sel]
            final[part] = {"cell_centre": metrics(k_te[sel], ms),
                           "refined": geo_metrics(rlat[sel], rlon[sel], ms.latitude.values, ms.longitude.values,
                                                  rcountry[sel], ms.country.values)}
        results["final"] = final
        refine = {"K": K, "T": temp, "m": mm, "val_cell_centre_score": centre_val, "val_grid_top10": rgrid[:10]}
        print("final:", json.dumps(final, indent=2), flush=True)
        plat, plon, pc = rlat, rlon, rcountry

    torch.save(clf.state_dict(), run / "text_country.pt")
    # everything pigeot/predict.py needs to score a new image without reloading the training data
    np.savez(run / "predict_bundle.npz", img_mean=mean, img_std=std, txt_mean=t_mean, txt_std=t_std,
             countries=np.array(countries), log_prior=log_prior, hidden=args.hidden)
    (run / "stop_names.json").write_text(json.dumps(sorted(stop) if args.gazetteer else [], ensure_ascii=False),
                                         encoding="utf-8")
    (run / "metrics.json").write_text(json.dumps({
        "args": vars(args), "chosen": {"w": w, "b": b, "t": t, "g": g, "sigma": sg, "minpop": mp},
        "refine": refine,
        "gazetteer": n_names, "val_text_country_acc": best,
        "test": results, "val_grid_top10": grid[:10], "val_vision": base_val, "history": history,
    }, indent=2), encoding="utf-8")
    pd.DataFrame({"id": m_te["id"].values, "pred_lat": plat, "pred_lon": plon, "pred_country": pc,
                  "has_text": te_t}).to_parquet(run / "test_predictions.parquet", index=False)


if __name__ == "__main__":
    main()
