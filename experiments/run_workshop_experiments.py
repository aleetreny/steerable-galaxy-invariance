"""
NeurIPS ML4PS Workshop Experiment Suite for MiraBest E(2)-Steerable CNN Invariance Audit.

Closes all remaining empirical questions for a standalone workshop submission:
  Stage W1 (Long-Budget End-to-End 5-Fold CV + Off-Center Shift Stress Test):
    - Tests whether giving end-to-end training a larger update budget (150 epochs, bs=64,
      ~1,350 updates — 4.5x longer than the 60-epoch / ~300-step 2B baseline) closes the
      2.88 pp end-to-end accuracy gap between D4 Flatten and D4 Radial K=6 without freezing
      the trunk.
    - Evaluates 5 D4 models on native 150x150 across all 5 stratified folds (N=833):
        1. D4_Flatten         (20,736 -> MLP, 2,498,774 head params)
        2. D4_GAP             (    16 -> MLP,    12,374 head params)
        3. D4_OrbitPerm_K6    (    96 -> MLP,    21,974 head params; exact D4, non-radial)
        4. D4_Radial_K6       (    96 -> MLP,    21,974 head params; exact D4, fixed center)
        5. D4_CentroidRad_K6  (    96 -> MLP,    21,974 head params; exact D4, dynamic centroid)
    - Saves full per-galaxy predictions (canonical margin, all 8 exact D4 margins, all 32 PIL
      margins — enabling zero-cost exact D4 Test-Time Augmentation (TTA) comparison on Flatten!).
    - Immediately evaluates each trained fold model under off-center translation shifts
      Delta in {0, 2, 4, 8, 12} pixels (4 cardinal directions averaged per galaxy) to quantify
      sensitivity of fixed-center Radial vs. CentroidRadial vs. GAP / OrbitPerm / Flatten.

  Stage W2 (Unified Multi-Seed D16 Protocol on Original 729/104 Split):
    - Replaces legacy mixed-LR / aggregate-CSV 2D rows with a 100% unified protocol
      (lr=1e-3, wd=1e-5, bs=64, cosine schedule, continuous O(2) aug) across 3 independent
      seeds (42, 43, 44) saving full per-galaxy predictions (all 8 D4 + 32 PIL margins).

Outputs saved cleanly to experiments/workshop_ml4ps/ without touching experiments/final_option2/.
"""
import os
import sys
import json
import time
import math
import argparse
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from MiraBest import MBFRConfident, MBFRUncertain
from run_baselines import (
    DEVICE, DATAMEAN, DATATSTD,
    DNSteerableLeNetFinal, apply_d4_exact, to_raw_01, to_norm_tensor,
    gpu_rotate_batch, precompute_d16_orbits_pil,
)
from run_readout_controls import DNSteerableLeNetExtended, OrbitPermPool2d, evaluate_per_galaxy_full

WORKSHOP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workshop_ml4ps")


class CentroidRadialPool2d(nn.Module):
    """
    Strictly D4-invariant, translation-adaptive Centroid-Anchored Radial Pooling (K=6 rings -> 96 dims).

    Computes the D4-equivariant spatial center of mass c(F) = sum_u w(u) u of the non-negative
    post-GroupPooling activation energy bar_F(u) = mean_c ReLU(F_c(u)), then evaluates smooth
    Gaussian radial ring weights around c(F). Because any g in D4 acts as an isometry on the
    grid and satisfies c(g . F) = g . c(F), distances ||g.u - c(g.F)||_2 = ||u - c(F)||_2 are
    strictly D4-invariant in real arithmetic, while tracking off-center radio sources.
    """
    def __init__(self, spatial_size=36, n_rings=6):
        super().__init__()
        self.spatial_size = spatial_size
        self.n_rings = n_rings
        coords = torch.arange(spatial_size, dtype=torch.float32)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("yy", yy.reshape(1, 1, -1))  # (1, 1, S*S)
        self.register_buffer("xx", xx.reshape(1, 1, -1))  # (1, 1, S*S)
        max_r = (spatial_size - 1) / 2.0
        centers = torch.linspace(0.0, max_r * 1.15, n_rings)
        sigma = float((centers[1] - centers[0]).item()) * 0.85
        self.register_buffer("centers", centers.view(1, n_rings, 1))  # (1, K, 1)
        self.inv_two_sigma2 = 1.0 / (2.0 * sigma * sigma)

    def forward(self, x):
        # x: (B, C, H, W), non-negative after ReLU + GroupPooling
        B, C, H, W = x.shape
        xf = x.reshape(B, C, H * W)
        energy = F.relu(xf).mean(dim=1, keepdim=True) + 1e-6  # (B, 1, S*S)
        w = energy / energy.sum(dim=-1, keepdim=True)         # (B, 1, S*S)
        cy = (w * self.yy).sum(dim=-1, keepdim=True)          # (B, 1, 1)
        cx = (w * self.xx).sum(dim=-1, keepdim=True)          # (B, 1, 1)
        r = torch.sqrt((self.yy - cy) ** 2 + (self.xx - cx) ** 2 + 1e-8)  # (B, 1, S*S)
        psi = torch.exp(-((r - self.centers) ** 2) * self.inv_two_sigma2) # (B, K, S*S)
        psi = psi / psi.sum(dim=-1, keepdim=True).clamp(min=1e-8)         # (B, K, S*S)
        out = torch.bmm(xf, psi.transpose(1, 2))              # (B, C, K)
        return out.reshape(B, C * self.n_rings)


class DNSteerableLeNetWorkshop(DNSteerableLeNetExtended):
    """Supports all heads: flatten, gap, global6stat, orbitperm, radial, centroid_radial."""
    def __init__(self, N=4, imsize=150, head_type="radial", n_rings=6, pool_stride=2):
        base_head = "radial" if head_type == "centroid_radial" else head_type
        super().__init__(N=N, imsize=imsize, head_type=base_head, n_rings=n_rings, pool_stride=pool_stride)
        self.head_type = head_type
        if head_type == "centroid_radial":
            del self.radial_pool
            self.centroid_radial_pool = CentroidRadialPool2d(self.feat_spatial, n_rings=n_rings)

    def forward_head(self, feat):
        if self.head_type == "centroid_radial":
            h = self.centroid_radial_pool(feat)
            h = F.relu(self.fc1(h))
            h = F.relu(self.fc2(h))
            return self.fc3(self.drop(h))
        return super().forward_head(feat)


@torch.no_grad()
def verify_centroid_radial_invariance(sample_norm_150):
    """Sanity-check exact D4 invariance of CentroidRadialPool2d on untrained D4 trunk."""
    torch.manual_seed(42)
    m = DNSteerableLeNetWorkshop(N=4, imsize=150, head_type="centroid_radial").to(DEVICE).eval()
    X = sample_norm_150[:8].to(DEVICE)
    margins = []
    for g in range(8):
        lg = m(apply_d4_exact(X, g)).cpu()
        margins.append((lg[:, 1] - lg[:, 0]).numpy())
    margins = np.stack(margins, axis=1)
    max_std = float(margins.std(axis=1).max())
    flips = int(((margins > 0).min(axis=1) != (margins > 0).max(axis=1)).sum())
    assert max_std < 1e-4 and flips == 0, f"CentroidRadial broke D4 invariance: max_std={max_std}, flips={flips}"
    print(f"  [ASSERT PASS] CentroidRadialPool2d exact D4 invariance: max_std={max_std:.2e}, flips={flips}/8", flush=True)


def train_workshop(model, X_tr_01, y_tr, X_val_norm, y_val, epochs=150, bs=64, lr=1e-3, wd=1e-5, seed=1, pad_to_151=False):
    torch.manual_seed(seed)
    gen = torch.Generator(device=DEVICE).manual_seed(seed + 100)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_tr_dev = X_tr_01.to(DEVICE)
    y_tr_dev = torch.tensor(y_tr, dtype=torch.long, device=DEVICE)
    X_va_dev = X_val_norm.to(DEVICE)
    y_va_dev = torch.tensor(y_val, dtype=torch.long, device=DEVICE)

    best_loss = float("inf")
    best_ep = 0
    best_sd = None
    curves = []
    N = len(y_tr)
    steps = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N, device=DEVICE, generator=gen)
        tr_loss_sum = 0.0
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            xb = gpu_rotate_batch(X_tr_dev[idx], full_o2=True, pad_to_151=pad_to_151, gen=gen)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), y_tr_dev[idx])
            loss.backward()
            opt.step()
            tr_loss_sum += float(loss) * len(idx)
            steps += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            vlogits = model(X_va_dev)
            vloss = float(F.cross_entropy(vlogits, y_va_dev))
            vacc = float(((vlogits[:, 1] > vlogits[:, 0]).long() == y_va_dev).float().mean())
        curves.append(dict(epoch=ep, train_loss=tr_loss_sum / N, val_loss=vloss, val_acc=vacc))
        if vloss < best_loss:
            best_loss = vloss
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_sd)
    return model, best_ep, best_loss, steps, curves


def shift_tensor_zero_pad(x_raw_01, dy, dx):
    """Zero-padded pixel shift of raw [0,1] cutouts (preserves background=0 before normalization)."""
    if dy == 0 and dx == 0:
        return x_raw_01
    B, C, H, W = x_raw_01.shape
    out = torch.zeros_like(x_raw_01)
    y_src_s = max(0, -dy)
    y_src_e = H - max(0, dy)
    y_dst_s = max(0, dy)
    y_dst_e = H - max(0, -dy)
    x_src_s = max(0, -dx)
    x_src_e = W - max(0, dx)
    x_dst_s = max(0, dx)
    x_dst_e = W - max(0, -dx)
    out[:, :, y_dst_s:y_dst_e, x_dst_s:x_dst_e] = x_raw_01[:, :, y_src_s:y_src_e, x_src_s:x_src_e]
    return out


@torch.no_grad()
def evaluate_offcenter_shifts(model, gal_ids, fold, model_name, X_te_01, labels, deltas=(0, 2, 4, 8, 12), batch_sz=64):
    """Evaluates accuracy, NLL, and exact D4 flips under zero-padded off-center shifts Delta."""
    model.eval()
    recs = []
    for delta in deltas:
        dirs = [(0, 0)] if delta == 0 else [(delta, 0), (-delta, 0), (0, delta), (0, -delta)]
        for dir_idx, (dy, dx) in enumerate(dirs):
            X_sh = to_norm_tensor(shift_tensor_zero_pad(X_te_01, dy, dx), pad_to_151=False)
            N = len(labels)
            logits = torch.cat([model(X_sh[i:i + batch_sz].to(DEVICE)).cpu() for i in range(0, N, batch_sz)], dim=0)
            margins = (logits[:, 1] - logits[:, 0]).numpy()
            preds = (margins > 0.0).astype(np.int64)
            # Also check exact D4 flips at this shifted position (4 cardinal shifts)
            d4_m = np.empty((N, 8), dtype=np.float32)
            for g in range(8):
                Xg = apply_d4_exact(X_sh, g)
                lg = torch.cat([model(Xg[i:i + batch_sz].to(DEVICE)).cpu() for i in range(0, N, batch_sz)], dim=0)
                d4_m[:, g] = (lg[:, 1] - lg[:, 0]).numpy()
            d4_p = (d4_m > 0.0).astype(np.int64)
            d4_flip = (d4_p.min(axis=1) != d4_p.max(axis=1)).astype(np.int64)
            for i in range(N):
                recs.append(dict(
                    galaxy_id=int(gal_ids[i]), fold=int(fold), model=model_name,
                    delta_px=int(delta), dy=int(dy), dx=int(dx), label=int(labels[i]),
                    margin=float(margins[i]), pred=int(preds[i]), correct=int(preds[i] == labels[i]),
                    d4_flipped=int(d4_flip[i]), d4_logit_std=float(d4_m[i].std()),
                ))
    return recs


def run_stage_w1(epochs=150, bs=64):
    print("\n" + "=" * 96, flush=True)
    print(f"STAGE W1: LONG-BUDGET END-TO-END 5-FOLD CV (epochs={epochs}, bs={bs}) + OFF-CENTER SHIFT STRESS", flush=True)
    print("=" * 96, flush=True)
    t0 = time.time()
    os.makedirs(WORKSHOP_DIR, exist_ok=True)

    tr_ds = MBFRConfident("data/mirabest", train=True, download=False)
    te_ds = MBFRConfident("data/mirabest", train=False, download=False)
    all_imgs = np.concatenate([tr_ds.data[:, :, :, 0], te_ds.data[:, :, :, 0]], axis=0)
    all_lbls = np.concatenate([np.array(tr_ds.targets, dtype=np.int64), np.array(te_ds.targets, dtype=np.int64)], axis=0)
    all_ids = np.arange(len(all_imgs), dtype=np.int64)

    all_01 = to_raw_01(all_imgs)
    all_norm150 = to_norm_tensor(all_01, pad_to_151=False)
    verify_centroid_radial_invariance(all_norm150)

    print("  Precomputing 32-view PIL orbits for N=833...", flush=True)
    all_d16_150 = precompute_d16_orbits_pil(all_imgs, pad_to_151=False)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    specs = [
        ("D4_Flatten",         lambda: DNSteerableLeNetWorkshop(4, 150, "flatten")),
        ("D4_GAP",             lambda: DNSteerableLeNetWorkshop(4, 150, "gap")),
        ("D4_OrbitPerm_K6",    lambda: DNSteerableLeNetWorkshop(4, 150, "orbitperm", n_rings=6)),
        ("D4_Radial_K6",       lambda: DNSteerableLeNetWorkshop(4, 150, "radial", n_rings=6)),
        ("D4_CentroidRad_K6",  lambda: DNSteerableLeNetWorkshop(4, 150, "centroid_radial", n_rings=6)),
    ]

    pred_csv = os.path.join(WORKSHOP_DIR, "w1_long_e2e_predictions.csv")
    shift_csv = os.path.join(WORKSHOP_DIR, "w3_offcenter_shift_predictions.csv")
    curve_csv = os.path.join(WORKSHOP_DIR, "w1_long_e2e_curves.csv")

    all_preds, all_shifts, all_curves = [], [], []
    for fold, (tr_val_idx, te_idx) in enumerate(skf.split(all_imgs, all_lbls)):
        ft0 = time.time()
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=100 + fold)
        sub_tr, sub_va = next(sss.split(all_imgs[tr_val_idx], all_lbls[tr_val_idx]))
        tr_idx = tr_val_idx[sub_tr]
        va_idx = tr_val_idx[sub_va]
        seed = fold * 10 + 1

        summary_parts = []
        for mname, ctor in specs:
            torch.manual_seed(seed)
            m = ctor().to(DEVICE)
            m, bep, bloss, steps, curves = train_workshop(
                m, all_01[tr_idx], all_lbls[tr_idx], all_norm150[va_idx], all_lbls[va_idx],
                epochs=epochs, bs=bs, lr=1e-3, wd=1e-5, seed=seed, pad_to_151=False,
            )
            for c in curves:
                c["fold"] = fold
                c["model"] = mname
                c["best_epoch"] = bep
                c["total_steps"] = steps
            all_curves.extend(curves)

            recs = evaluate_per_galaxy_full(
                m, all_ids[te_idx], fold, mname, f"e2e_long_{epochs}ep",
                all_norm150[te_idx], all_d16_150[te_idx], all_lbls[te_idx], save_d16_margins=True,
            )
            for r in recs:
                r["best_epoch"] = bep
                r["total_steps"] = steps
            all_preds.extend(recs)

            sh_recs = evaluate_offcenter_shifts(
                m, all_ids[te_idx], fold, mname, all_01[te_idx], all_lbls[te_idx],
                deltas=(0, 2, 4, 8, 12),
            )
            all_shifts.extend(sh_recs)

            acc = np.mean([r["correct"] for r in recs]) * 100
            d4f = int(np.sum([r["d4_flipped"] for r in recs]))
            summary_parts.append(f"{mname}={acc:.1f}%(ep{bep},D4={d4f})")

        pd.DataFrame(all_preds).to_csv(pred_csv, index=False)
        pd.DataFrame(all_shifts).to_csv(shift_csv, index=False)
        pd.DataFrame(all_curves).to_csv(curve_csv, index=False)
        print(f"  Fold {fold+1}/5 ({time.time()-ft0:.1f}s): " + " | ".join(summary_parts), flush=True)

    df = pd.DataFrame(all_preds)
    print("\n=== W1 LONG-BUDGET END-TO-END SUMMARY (N=833) ===", flush=True)
    for mname, _ in specs:
        g = df[df["model"] == mname]
        # Exact unclipped logit NLL
        m_val = g["can_margin"].values
        y_val = g["label"].values
        nll = float(np.mean(np.logaddexp(0.0, m_val) - y_val * m_val))
        # Also D4 TTA (mean of 8 exact D4 margins)
        d4_cols = [f"d4_m{k}" for k in range(8)]
        tta_m = g[d4_cols].values.mean(axis=1)
        tta_acc = float(((tta_m > 0.0).astype(int) == y_val).mean() * 100)
        tta_nll = float(np.mean(np.logaddexp(0.0, tta_m) - y_val * tta_m))
        print(
            f"  {mname:18s}: Acc={g['correct'].mean()*100:5.2f}% ({int(g['correct'].sum())}/833) "
            f"NLL={nll:.3f} D4={int(g['d4_flipped'].sum()):3d} PIL32={int(g['d16_flipped'].sum()):3d} "
            f"| D4-TTA: Acc={tta_acc:5.2f}% NLL={tta_nll:.3f}",
            flush=True,
        )

    dfs = pd.DataFrame(all_shifts)
    print("\n=== W3 OFF-CENTER SHIFT SUMMARY (Mean Acc % across 4 cardinal shifts, N=833) ===", flush=True)
    piv = dfs.groupby(["model", "delta_px"])["correct"].mean().unstack() * 100.0
    print(piv.round(2).to_string(), flush=True)
    print(f"\nSTAGE W1+W3 COMPLETED IN {(time.time()-t0)/60:.1f} min!", flush=True)


def run_stage_w2(epochs=60, bs=64, seeds=(42, 43, 44)):
    print("\n" + "=" * 96, flush=True)
    print(f"STAGE W2: UNIFIED 3-SEED D16 PROTOCOL (orig 729/104 split, epochs={epochs}, bs={bs})", flush=True)
    print("=" * 96, flush=True)
    t0 = time.time()
    os.makedirs(WORKSHOP_DIR, exist_ok=True)

    tr_ds = MBFRConfident("data/mirabest", train=True, download=False)
    te_ds = MBFRConfident("data/mirabest", train=False, download=False)
    tr_imgs = tr_ds.data[:, :, :, 0]
    tr_lbls = np.array(tr_ds.targets, dtype=np.int64)
    te_imgs = te_ds.data[:, :, :, 0]
    te_lbls = np.array(te_ds.targets, dtype=np.int64)
    te_ids = np.arange(len(te_imgs), dtype=np.int64)

    tr_01 = to_raw_01(tr_imgs)
    te_01 = to_raw_01(te_imgs)
    tr_norm150 = to_norm_tensor(tr_01, pad_to_151=False)
    te_norm150 = to_norm_tensor(te_01, pad_to_151=False)
    tr_norm151 = to_norm_tensor(tr_01, pad_to_151=True)
    te_norm151 = to_norm_tensor(te_01, pad_to_151=True)

    d16_150 = precompute_d16_orbits_pil(te_imgs, pad_to_151=False)
    d16_151 = precompute_d16_orbits_pil(te_imgs, pad_to_151=True)

    specs = [
        ("D16_Flatten_151",     True,  lambda: DNSteerableLeNetWorkshop(16, 151, "flatten")),
        ("D16_Flatten_150",     False, lambda: DNSteerableLeNetWorkshop(16, 150, "flatten")),
        ("D16_GAP_150",         False, lambda: DNSteerableLeNetWorkshop(16, 150, "gap")),
        ("D16_Global6Stat_150", False, lambda: DNSteerableLeNetWorkshop(16, 150, "global6stat")),
        ("D16_OrbitPerm_150",   False, lambda: DNSteerableLeNetWorkshop(16, 150, "orbitperm", n_rings=6)),
        ("D16_Radial_150",      False, lambda: DNSteerableLeNetWorkshop(16, 150, "radial", n_rings=6)),
    ]

    out_csv = os.path.join(WORKSHOP_DIR, "w2_d16_unified_3seed_predictions.csv")
    all_recs = []
    for seed in seeds:
        st0 = time.time()
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
        sub_tr, sub_va = next(sss.split(tr_imgs, tr_lbls))
        parts = []
        for mname, pad151, ctor in specs:
            torch.manual_seed(seed)
            m = ctor().to(DEVICE)
            X_va = tr_norm151[sub_va] if pad151 else tr_norm150[sub_va]
            X_te = te_norm151 if pad151 else te_norm150
            d16_te = d16_151 if pad151 else d16_150
            m, bep, _, steps, _ = train_workshop(
                m, tr_01[sub_tr], tr_lbls[sub_tr], X_va, tr_lbls[sub_va],
                epochs=epochs, bs=bs, lr=1e-3, wd=1e-5, seed=seed, pad_to_151=pad151,
            )
            recs = evaluate_per_galaxy_full(
                m, te_ids, seed, mname, f"d16_orig_s{seed}",
                X_te, d16_te, te_lbls, batch_sz=32, save_d16_margins=True,
            )
            for r in recs:
                r["seed"] = seed
                r["best_epoch"] = bep
            all_recs.extend(recs)
            acc = np.mean([r["correct"] for r in recs]) * 100
            d4f = int(np.sum([r["d4_flipped"] for r in recs]))
            p32 = int(np.sum([r["d16_flipped"] for r in recs]))
            parts.append(f"{mname}={acc:.1f}%(D4={d4f},P={p32})")
        pd.DataFrame(all_recs).to_csv(out_csv, index=False)
        print(f"  Seed {seed} ({(time.time()-st0)/60:.1f}m): " + " | ".join(parts), flush=True)

    df = pd.DataFrame(all_recs)
    print("\n=== W2 UNIFIED 3-SEED D16 SUMMARY (N=104 x 3 seeds = 312 evals/model) ===", flush=True)
    for mname, _, _ in specs:
        g = df[df["model"] == mname]
        seed_accs = g.groupby("seed")["correct"].mean() * 100.0
        seed_d4 = g.groupby("seed")["d4_flipped"].mean() * 100.0
        seed_p32 = g.groupby("seed")["d16_flipped"].mean() * 100.0
        m_val = g["can_margin"].values
        y_val = g["label"].values
        nll = float(np.mean(np.logaddexp(0.0, m_val) - y_val * m_val))
        print(
            f"  {mname:20s}: Acc={seed_accs.mean():5.2f}+/-{seed_accs.std(ddof=1):4.2f}% "
            f"NLL={nll:.3f} D4={seed_d4.mean():5.2f}% PIL32={seed_p32.mean():5.2f}%",
            flush=True,
        )
    print(f"\nSTAGE W2 COMPLETED IN {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["w1", "w2", "all"], default="w1")
    parser.add_argument("--epochs", "--w1-epochs", dest="w1_epochs", type=int, default=150)
    parser.add_argument("--w2-epochs", type=int, default=60)
    parser.add_argument("--bs", type=int, default=64)
    args = parser.parse_args()

    if args.stage in ("long-cv", "w1", "all"):
        run_stage_w1(epochs=args.w1_epochs, bs=args.bs)
    if args.stage in ("w2", "all"):
        run_stage_w2(epochs=args.w2_epochs, bs=args.bs)
