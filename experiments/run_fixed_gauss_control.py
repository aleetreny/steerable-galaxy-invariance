"""
Matched Fixed-Centre Gaussian Radial Control (D4_FixedGaussRad_K6) for NeurIPS ML4PS.

Isolates dynamic centring from smooth Gaussian ring weighting:
  - Uses the EXACT same ring centres, Gaussian width sigma, protected Euclidean distance
    sqrt(r^2 + 1e-8), and 1e-8 denominator clamp as CentroidRadialPool2d.
  - The ONLY difference is clamping (cy, cx) to the fixed grid centre c0 = (S - 1) / 2.0.
  - Runs under the exact W1 (120 ep, bs=64, 1,080 steps) and W3 (Delta in {0,2,4,8,12} px)
    protocols with low CPU/RAM footprint (fold-wise PIL32 eval, 1 CPU thread).
"""
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from MiraBest import MBFRConfident
from run_baselines import DEVICE, apply_d4_exact, to_raw_01, to_norm_tensor, precompute_d16_orbits_pil
from run_readout_controls import evaluate_per_galaxy_full
from run_workshop_experiments import DNSteerableLeNetWorkshop, train_workshop, evaluate_offcenter_shifts

RES_DIR = os.path.join(ROOT, "results")
DATA_DIR = os.path.join(ROOT, "data", "mirabest")
if not os.path.exists(os.path.join(DATA_DIR, "batches")):
    DATA_DIR = os.path.join(PARENT, "data", "mirabest")


class FixedGaussRadialPool2d(nn.Module):
    """
    Exact parameter- and kernel-matched fixed-centre counterpart to CentroidRadialPool2d.
    Identical K=6 Gaussian ring centres, sigma, sqrt(r^2 + 1e-8), and 1e-8 normaliser floor,
    but anchored at the fixed grid centre c0 = (S - 1) / 2.0 instead of the dynamic centroid.
    """
    def __init__(self, spatial_size=36, n_rings=6):
        super().__init__()
        self.spatial_size = spatial_size
        self.n_rings = n_rings
        coords = torch.arange(spatial_size, dtype=torch.float32)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        c0 = (spatial_size - 1) / 2.0
        r = torch.sqrt((yy - c0) ** 2 + (xx - c0) ** 2 + 1e-8).reshape(1, -1)  # (1, S*S)
        max_r = c0
        centers = torch.linspace(0.0, max_r * 1.15, n_rings).view(n_rings, 1)  # (K, 1)
        sigma = float((centers[1, 0] - centers[0, 0]).item()) * 0.85
        inv_two_sigma2 = 1.0 / (2.0 * sigma * sigma)
        psi = torch.exp(-((r - centers) ** 2) * inv_two_sigma2)                # (K, S*S)
        psi = psi / psi.sum(dim=-1, keepdim=True).clamp(min=1e-8)              # (K, S*S)
        # Assert exact D4 invariance of the fixed Gaussian mask
        psi_2d = psi.view(n_rings, spatial_size, spatial_size)
        for g in range(8):
            pg = apply_d4_exact(psi_2d.unsqueeze(0), g).squeeze(0)
            assert (psi_2d - pg).abs().max().item() < 1e-6, f"FixedGaussRadial broke D4 at g={g}"
        self.register_buffer("ring_weights", psi)

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.matmul(x.reshape(B, C, H * W), self.ring_weights.T)
        return out.reshape(B, C * self.n_rings)


class DNSteerableLeNetFixedGauss(DNSteerableLeNetWorkshop):
    def __init__(self, N=4, imsize=150, n_rings=6, pool_stride=2):
        super().__init__(N=N, imsize=imsize, head_type="radial", n_rings=n_rings, pool_stride=pool_stride)
        self.head_type = "fixed_gauss_radial"
        del self.radial_pool
        self.fixed_gauss_pool = FixedGaussRadialPool2d(self.feat_spatial, n_rings=n_rings)

    def forward_head(self, feat):
        h = self.fixed_gauss_pool(feat)
        h = F.relu(self.fc1(h))
        h = F.relu(self.fc2(h))
        return self.fc3(self.drop(h))


def main():
    t0 = time.time()
    print("=" * 92, flush=True)
    print("FIXED-CENTRE GAUSSIAN RADIAL CONTROL (W1: 120 ep, bs=64 + W3: Delta=0..12 px)", flush=True)
    print("=" * 92, flush=True)

    tr_ds = MBFRConfident(DATA_DIR, train=True, download=False)
    te_ds = MBFRConfident(DATA_DIR, train=False, download=False)
    all_imgs = np.concatenate([tr_ds.data[:, :, :, 0], te_ds.data[:, :, :, 0]], axis=0)
    all_lbls = np.concatenate([np.array(tr_ds.targets, dtype=np.int64), np.array(te_ds.targets, dtype=np.int64)], axis=0)
    all_ids = np.arange(len(all_imgs), dtype=np.int64)

    all_01 = to_raw_01(all_imgs)
    all_norm150 = to_norm_tensor(all_01, pad_to_151=False)

    # Sanity-check exact D4 invariance on untrained trunk (N=8)
    with torch.no_grad():
        torch.manual_seed(42)
        m0 = DNSteerableLeNetFixedGauss(N=4, imsize=150, n_rings=6).to(DEVICE).eval()
        X8 = all_norm150[:8].to(DEVICE)
        ms = np.stack([(m0(apply_d4_exact(X8, g)).cpu()[:, 1] - m0(apply_d4_exact(X8, g)).cpu()[:, 0]).numpy() for g in range(8)], axis=1)
        max_std = float(ms.std(axis=1).max())
        flips = int(((ms > 0).min(axis=1) != (ms > 0).max(axis=1)).sum())
        assert max_std < 1e-4 and flips == 0
        print(f"  [ASSERT PASS] FixedGaussRadialPool2d exact D4 invariance: max_std={max_std:.2e}, flips={flips}/8", flush=True)
        del m0, X8

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pred_csv = os.path.join(RES_DIR, "w1_fixed_gauss_predictions.csv")
    shift_csv = os.path.join(RES_DIR, "w3_fixed_gauss_shift_predictions.csv")

    all_preds, all_shifts = [], []
    for fold, (tr_val_idx, te_idx) in enumerate(skf.split(all_imgs, all_lbls)):
        ft0 = time.time()
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=100 + fold)
        sub_tr, sub_va = next(sss.split(all_imgs[tr_val_idx], all_lbls[tr_val_idx]))
        tr_idx = tr_val_idx[sub_tr]
        va_idx = tr_val_idx[sub_va]
        seed = fold * 10 + 1

        torch.manual_seed(seed)
        m = DNSteerableLeNetFixedGauss(N=4, imsize=150, n_rings=6).to(DEVICE)
        m, bep, _, steps, _ = train_workshop(
            m, all_01[tr_idx], all_lbls[tr_idx], all_norm150[va_idx], all_lbls[va_idx],
            epochs=120, bs=64, lr=1e-3, wd=1e-5, seed=seed, pad_to_151=False,
        )

        # Low-RAM fold-only PIL32 computation (~480 MB, freed immediately after fold)
        fold_d16 = precompute_d16_orbits_pil(all_imgs[te_idx], pad_to_151=False)
        recs = evaluate_per_galaxy_full(
            m, all_ids[te_idx], fold, "D4_FixedGaussRad_K6", "e2e_long_120ep",
            all_norm150[te_idx], fold_d16, all_lbls[te_idx], save_d16_margins=True,
        )
        del fold_d16
        for r in recs:
            r["best_epoch"] = bep
            r["total_steps"] = steps
        all_preds.extend(recs)

        sh_recs = evaluate_offcenter_shifts(
            m, all_ids[te_idx], fold, "D4_FixedGaussRad_K6", all_01[te_idx], all_lbls[te_idx],
            deltas=(0, 2, 4, 8, 12),
        )
        all_shifts.extend(sh_recs)

        pd.DataFrame(all_preds).to_csv(pred_csv, index=False)
        pd.DataFrame(all_shifts).to_csv(shift_csv, index=False)

        acc = np.mean([r["correct"] for r in recs]) * 100.0
        d4f = int(np.sum([r["d4_flipped"] for r in recs]))
        p32 = int(np.sum([r["d16_flipped"] for r in recs]))
        s12 = np.mean([r["correct"] for r in sh_recs if r["delta_px"] == 12]) * 100.0
        print(f"  Fold {fold+1}/5 ({time.time()-ft0:.1f}s): Acc={acc:.1f}% (ep{bep}, D4={d4f}, PIL32={p32}) | Shift@12px={s12:.1f}%", flush=True)

    df = pd.DataFrame(all_preds)
    m_val = df["can_margin"].values
    y_val = df["label"].values
    nll = float(np.mean(np.logaddexp(0.0, m_val) - y_val * m_val))
    print(f"\n=== FIXED-CENTRE GAUSSIAN RADIAL SUMMARY (N=833) ===", flush=True)
    print(f"  D4_FixedGaussRad_K6: Acc={df['correct'].mean()*100:.2f}% ({int(df['correct'].sum())}/833) "
          f"NLL={nll:.3f} D4={int(df['d4_flipped'].sum())} PIL32={int(df['d16_flipped'].sum())} ({df['d16_flipped'].mean()*100:.1f}%)", flush=True)
    dfs = pd.DataFrame(all_shifts)
    vals = [f"{dfs[dfs['delta_px'] == d]['correct'].mean()*100:5.2f}%" for d in [0, 2, 4, 8, 12]]
    print("  Shift Acc [0,2,4,8,12]: " + "  ".join(vals), flush=True)
    print(f"COMPLETED IN {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
