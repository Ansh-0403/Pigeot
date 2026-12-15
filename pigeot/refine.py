"""Refine a geocell prediction by retrieving similar training images, as PIGEON does.

The classifier only says which cell an image is in, and predicting the cell centre
costs up to a few hundred km inside large cells. PIGEON refines the guess within the
predicted cells using its training images. Here, for each query:

  1. keep the classifier's top-K cells;
  2. score every training image in those cells by
         log p(cell) + cosine similarity(query, training image) / T
     (StreetCLIP features, L2-normalised);
  3. predict the weighted mean position (on the sphere) of the m best-scoring images,
     weighted by softmax(score).

K = 1 and m = 1 is "nearest neighbour inside the predicted cell"; large T falls back to
the classifier's choice of cell. K, T and m are chosen on the validation split.
"""
import numpy as np
import torch


def normalise(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


class Retriever:
    def __init__(self, db_emb: np.ndarray, db_cell: np.ndarray, db_lat: np.ndarray, db_lon: np.ndarray,
                 device: str = "cuda"):
        self.device = device
        self.emb = torch.from_numpy(normalise(db_emb)).half().to(device)
        self.cell = torch.from_numpy(db_cell.astype(np.int64)).to(device)
        lat, lon = np.radians(db_lat.astype(np.float64)), np.radians(db_lon.astype(np.float64))
        xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)
        self.xyz = torch.from_numpy(xyz).float().to(device)

    @torch.no_grad()
    def refine(self, logits: np.ndarray, q_emb: np.ndarray, k_cells: int = 3, temp: float = 0.05, m: int = 5,
               batch: int = 256) -> tuple:
        """Refined (lat, lon) in degrees for each query, and the index of its best-matching database image."""
        lat_out, lon_out = np.empty(len(logits)), np.empty(len(logits))
        best = np.empty(len(logits), np.int64)
        q_all = torch.from_numpy(normalise(q_emb)).half().to(self.device)
        lp_all = torch.log_softmax(torch.from_numpy(logits).float().to(self.device), 1)
        for i in range(0, len(logits), batch):
            lp, q = lp_all[i:i + batch], q_all[i:i + batch]
            thr = lp.topk(k_cells, 1).values[:, -1:]           # log p of the K-th best cell
            cell_lp = lp[:, self.cell]                            # (B, N): log p of each db image's cell
            score = cell_lp + (q @ self.emb.T).float() / temp
            score = score.masked_fill(cell_lp < thr, float("-inf"))
            top, idx = score.topk(m, 1)
            w = torch.softmax(top, 1)
            v = (w[:, :, None] * self.xyz[idx]).sum(1)
            v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-8)
            lat_out[i:i + batch] = torch.rad2deg(torch.asin(v[:, 2].clamp(-1, 1))).cpu().numpy()
            lon_out[i:i + batch] = torch.rad2deg(torch.atan2(v[:, 1], v[:, 0])).cpu().numpy()
            best[i:i + batch] = idx[:, 0].cpu().numpy()
        return lat_out, lon_out, best
