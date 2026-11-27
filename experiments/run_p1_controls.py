"""
Mechanistic and Protocol-Matched Controls on MiraBest:
  - Equal-batch (N=4) stage-wise parity control for D4 and D16 trunks (stride-2 vs stride-1).
  - Non-radial exact D4-invariant OrbitPerm control (K=6 orbit unions, 21,974 head params).
  - Protocol-matched frozen-trunk controls (300-step vs 3.4k-step 8-view schedules).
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from MiraBest import MBFRConfident, MBFRUncertain
from run_option2_final import (
    DEVICE, OUT_DIR, DATAMEAN, DATATSTD,
    DNSteerableLeNetFinal, RadialRingPool2d, Global6StatPool2d,
    apply_d4_exact, to_raw_01, to_norm_tensor, gpu_rotate_batch,
    precompute_d16_orbits_pil, train_with_curves,
)
from e2cnn import gspaces, nn as e2nn


class OrbitPermPool2d(nn.Module):
    """
    Strictly D4-invariant NON-RADIAL spatial pooling control (K=6 bins -> 16*6=96 dims, 21,974 head params).
    Partitions the exact 171 D4-orbits of the 36x36 grid into 6 disjoint orbit unions whose areas match
    RadialRingPool2d ([36, 124, 176, 284, 336, 340] vs [32, 124, 176, 284, 336, 344]) while sampling
    uniformly across all radii (mean_r ~ 13.6 +/- 5.1 in every bin — ZERO radial gradient!).
    Guarantees M @ P_g == M identically (max error 0.00e+00) for all g in D4.
    """
    def __init__(self, spatial_size=36, n_bins=6):
        super().__init__()
        c = (spatial_size - 1) / 2.0
        orbits = {}
        for i in range(spatial_size):
            for j in range(spatial_size):
                dy = round(abs(i - c), 3)
                dx = round(abs(j - c), 3)
                key = (min(dy, dx), max(dy, dx))
                orbits.setdefault(key, []).append((i, j))
        orb_list = sorted(orbits.items(), key=lambda kv: (kv[0][0] ** 2 + kv[0][1] ** 2, kv[0]))

        # Match RadialRingPool2d areas as closely as orbit granularity allows
        target_areas = [32, 124, 176, 284, 336, 344] if (spatial_size == 36 and n_bins == 6) else [
            (spatial_size * spatial_size) // n_bins
        ] * n_bins
        bins = [[] for _ in range(n_bins)]
        bin_areas = [0] * n_bins
        for idx, (_, pix) in enumerate(orb_list):
            cands = [b for b in range(n_bins) if bin_areas[b] < target_areas[b]] or list(range(n_bins))
            cands.sort(key=lambda b: (bin_areas[b] / max(target_areas[b], 1), (b + idx) % n_bins))
            chosen = cands[0]
            bins[chosen].extend(pix)
            bin_areas[chosen] += len(pix)

        M = torch.zeros(n_bins, spatial_size, spatial_size, dtype=torch.float32)
        for b in range(n_bins):
            for (i, j) in bins[b]:
                M[b, i, j] = 1.0
            M[b] = M[b] / M[b].sum().clamp(min=1.0)

        # Assert exact D4 invariance of the pooling mask at construction time
        for g in range(8):
            Mg = apply_d4_exact(M.unsqueeze(0), g).squeeze(0)
            assert (M - Mg).abs().max().item() == 0.0, f"OrbitPermPool2d broke D4 invariance for g={g}!"

        self.register_buffer("orbit_weights", M.view(n_bins, -1))
        self.n_bins = n_bins

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.matmul(x.reshape(B, C, H * W), self.orbit_weights.T)
        return out.reshape(B, C * self.n_bins)


class DNSteerableLeNetExtended(DNSteerableLeNetFinal):
    """Extends DNSteerableLeNetFinal cleanly with head_type='orbitperm' (identical trunk & MLP size)."""
    def __init__(self, N=4, imsize=150, head_type="orbitperm", n_rings=6, pool_stride=2):
        base_head = "radial" if head_type == "orbitperm" else head_type
        super().__init__(N=N, imsize=imsize, head_type=base_head, n_rings=n_rings, pool_stride=pool_stride)
        self.head_type = head_type
        if head_type == "orbitperm":
            del self.radial_pool
            self.orbit_pool = OrbitPermPool2d(self.feat_spatial, n_bins=n_rings)

    def forward_head(self, feat):
        if self.head_type == "orbitperm":
            h = self.orbit_pool(feat)
            h = F.relu(self.fc1(h))
            h = F.relu(self.fc2(h))
            return self.fc3(self.drop(h))
        return super().forward_head(feat)


@torch.no_grad()
def evaluate_per_galaxy_full(model, gal_ids, fold, model_name, trunk_source,
                             X_can_norm, d16_orbits_np, labels, batch_sz=64, save_d16_margins=True):
    """Evaluates canonical + 8 exact D4 + 32 PIL views, saving ALL 8 D4 margins and (optionally) all 32 PIL margins."""
    model.eval()
    N = len(labels)

    logits_can = torch.cat([
        model(X_can_norm[i:i + batch_sz].to(DEVICE)).cpu()
        for i in range(0, N, batch_sz)
    ], dim=0)
    margins_can = (logits_can[:, 1] - logits_can[:, 0]).numpy()
    probs_can = torch.sigmoid(logits_can[:, 1] - logits_can[:, 0]).numpy()
    preds_can = (margins_can > 0.0).astype(np.int64)

    d4_margins = np.empty((N, 8), dtype=np.float32)
    for g_idx in range(8):
        Xg = apply_d4_exact(X_can_norm, g_idx)
        lg = torch.cat([
            model(Xg[i:i + batch_sz].to(DEVICE)).cpu()
            for i in range(0, N, batch_sz)
        ], dim=0)
        d4_margins[:, g_idx] = (lg[:, 1] - lg[:, 0]).numpy()
    d4_preds = (d4_margins > 0.0).astype(np.int64)
    d4_std = d4_margins.std(axis=1)
    d4_flip = (d4_preds.min(axis=1) != d4_preds.max(axis=1)).astype(np.int64)

    flat_orb = d16_orbits_np.reshape(N * 32, 1, d16_orbits_np.shape[-2], d16_orbits_np.shape[-1])
    lg_all = torch.cat([
        model(torch.tensor(flat_orb[i:i + batch_sz], dtype=torch.float32, device=DEVICE)).cpu()
        for i in range(0, len(flat_orb), batch_sz)
    ], dim=0).reshape(N, 32, 2)
    d16_margins = (lg_all[:, :, 1] - lg_all[:, :, 0]).numpy()
    d16_preds = (d16_margins > 0.0).astype(np.int64)
    d16_std = d16_margins.std(axis=1)
    d16_flip = (d16_preds.min(axis=1) != d16_preds.max(axis=1)).astype(np.int64)

    records = []
    for i in range(N):
        rec = dict(
            galaxy_id=int(gal_ids[i]), fold=int(fold), model=model_name, trunk_source=trunk_source,
            label=int(labels[i]), can_margin=float(margins_can[i]), can_prob=float(probs_can[i]),
            can_pred=int(preds_can[i]), correct=int(preds_can[i] == labels[i]),
            d4_logit_std=float(d4_std[i]), d4_flipped=int(d4_flip[i]),
            d16_logit_std=float(d16_std[i]), d16_flipped=int(d16_flip[i]),
        )
        for g_idx in range(8):
            rec[f"d4_m{g_idx}"] = float(d4_margins[i, g_idx])
        if save_d16_margins:
            for k_idx in range(32):
                rec[f"d16_m{k_idx}"] = float(d16_margins[i, k_idx])
        records.append(rec)
    return records


@torch.no_grad()
def run_p1_equal_n4_audit(te_imgs):
    """P1-0: Equal-batch N=4 stage-wise audit for D4 & D16 architectures (s=2 vs s=1) + OrbitPerm head check."""
    print("\n" + "=" * 96, flush=True)
    print("P1-0: EQUAL-BATCH (N=4) 2A AUDIT + ORBITPERM UNTRAINED HEAD CHECK", flush=True)
    print("=" * 96, flush=True)
    sub = te_imgs[:4]
    X150 = to_norm_tensor(to_raw_01(sub), pad_to_151=False)
    X151 = to_norm_tensor(to_raw_01(sub), pad_to_151=True)

    rows = []
    for N_grp in [4, 16]:
        torch.manual_seed(42)
        base_m = DNSteerableLeNetExtended(N=N_grp, imsize=150, head_type="orbitperm", pool_stride=2).to(DEVICE)
        base_m.eval()
        conv_sd = {k: v.detach().cpu().clone() for k, v in base_m.state_dict().items() if k.startswith("conv")}

        cfgs = [
            ("150x150_s2", 150, 2, X150),
            ("151x151_s2_SP", 151, 2, X151),
            ("151x151_s1_parity_ctrl", 151, 1, X151),
        ]
        for cfg_name, imsz, stride, X_in in cfgs:
            torch.manual_seed(42)
            m = DNSteerableLeNetExtended(N=N_grp, imsize=imsz, head_type="orbitperm", pool_stride=stride).to(DEVICE)
            m.load_state_dict(conv_sd, strict=False)
            m.eval()

            step = N_grp // 4
            d4_elems = [g for g in m.r2_act.fibergroup.elements if (g[1] % step == 0)]
            assert len(d4_elems) == 8

            gx_in = e2nn.GeometricTensor(X_in, m.input_type)
            base_stages = {k: e2nn.GeometricTensor(v.tensor.cpu(), v.type)
                           for k, v in m.forward_stages(X_in.to(DEVICE)).items()}
            stage_errs = {k: [] for k in base_stages}
            for g in d4_elems:
                if g == m.r2_act.fibergroup.identity:
                    continue
                gx_rot = gx_in.transform(g)
                rot_stages = {k: e2nn.GeometricTensor(v.tensor.cpu(), v.type)
                              for k, v in m.forward_stages(gx_rot.tensor.to(DEVICE)).items()}
                for k in base_stages:
                    exp = base_stages[k].transform(g).tensor
                    obs = rot_stages[k].tensor
                    stage_errs[k].append(float(torch.norm(obs - exp) / torch.norm(exp).clamp(min=1e-12)))

            row = dict(arch_group=f"D{N_grp}", eval_group="D4", config=cfg_name, imsize=imsz, stride=stride, n_batch=4)
            for k in ["after_conv1", "after_pool1", "after_conv2", "after_pool2", "after_gpool"]:
                row[f"{k}_mean"] = float(np.mean(stage_errs[k]))
                row[f"{k}_max"] = float(np.max(stage_errs[k]))
            # Also record OrbitPerm untrained head logit std on 150 & 151 (stride 2)
            if stride == 2:
                d4_m = np.stack([
                    (m(apply_d4_exact(X_in, g_idx).to(DEVICE)).cpu()[:, 1]
                     - m(apply_d4_exact(X_in, g_idx).to(DEVICE)).cpu()[:, 0]).numpy()
                    for g_idx in range(8)
                ], axis=1)
                row["orbitperm_logit_std"] = float(d4_m.std(axis=1).mean())
                row["orbitperm_flip"] = float(((d4_m > 0).min(axis=1) != (d4_m > 0).max(axis=1)).mean())
            else:
                row["orbitperm_logit_std"] = np.nan
                row["orbitperm_flip"] = np.nan
            rows.append(row)
            print(
                f"  Arch D{N_grp:2d} (eval D4) | {cfg_name:22s} | N=4 | "
                f"Conv1={row['after_conv1_mean']:.2e} -> Pool1={row['after_pool1_mean']:.2e} "
                f"(max={row['after_pool1_max']:.2e}) -> GPool={row['after_gpool_mean']:.2e} "
                f"(max={row['after_gpool_max']:.2e}) | OrbitPerm_std={row['orbitperm_logit_std']:.2e}",
                flush=True
            )
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "p1_2a_equal_n4_audit.csv"), index=False)
    return df


def train_all_frozen_heads_matched_2b(trained_trunk_model, X_tr_01, y_tr, X_val_norm, y_val,
                                      epochs=60, lr=1e-3, wd=1e-5, bs=110, seed=1):
    """
    Protocol-Matched Frozen-Trunk Control (5x faster, bit-for-bit identical augmented batches!):
    Trains ALL FIVE heads (flatten, gap, global6stat, orbitperm, radial) on a frozen trunk using the
    EXACT 2B training protocol (60 epochs, continuous O(2) bilinear aug via gpu_rotate_batch, bs=110,
    Adam lr=1e-3, wd=1e-5, CosineAnnealingLR, identical ~300 updates) — sharing the frozen trunk's
    no_grad forward pass once per batch across all 5 heads!
    """
    trunk_sd = {k: v.detach().cpu().clone() for k, v in trained_trunk_model.state_dict().items() if not k.startswith("fc")}
    trained_trunk_model.eval()
    htypes = ["flatten", "gap", "global6stat", "orbitperm", "radial"]

    models, opts, scheds, best_losses, best_eps, best_sds = {}, {}, {}, {}, {}, {}
    for htype in htypes:
        torch.manual_seed(seed)
        m = DNSteerableLeNetExtended(N=4, imsize=150, head_type=htype, n_rings=6).to(DEVICE)
        m.load_state_dict(trunk_sd, strict=False)
        for k, p in m.named_parameters():
            if not k.startswith("fc"):
                p.requires_grad_(False)
        opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        models[htype] = m
        opts[htype] = opt
        scheds[htype] = sched
        best_losses[htype] = float("inf")
        best_eps[htype] = 0
        best_sds[htype] = None

    gen = torch.Generator(device=DEVICE).manual_seed(seed + 100)
    X_tr_dev = X_tr_01.to(DEVICE)
    y_tr_dev = torch.tensor(y_tr, dtype=torch.long, device=DEVICE)
    X_va_dev = X_val_norm.to(DEVICE)
    y_va_dev = torch.tensor(y_val, dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        F_val = trained_trunk_model.forward_trunk(X_va_dev)

    N = len(y_tr)
    for ep in range(1, epochs + 1):
        for htype in htypes:
            models[htype].train()
        perm = torch.randperm(N, device=DEVICE, generator=gen)
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            xb = gpu_rotate_batch(X_tr_dev[idx], full_o2=True, pad_to_151=False, gen=gen)
            with torch.no_grad():
                fb = trained_trunk_model.forward_trunk(xb)
            yb = y_tr_dev[idx]
            for htype in htypes:
                opts[htype].zero_grad(set_to_none=True)
                loss = F.cross_entropy(models[htype].forward_head(fb), yb)
                loss.backward()
                opts[htype].step()
        for htype in htypes:
            scheds[htype].step()
            models[htype].eval()
            with torch.no_grad():
                vloss = float(F.cross_entropy(models[htype].forward_head(F_val), y_va_dev))
            if vloss < best_losses[htype]:
                best_losses[htype] = vloss
                best_eps[htype] = ep
                best_sds[htype] = {k: v.detach().cpu().clone() for k, v in models[htype].state_dict().items()}

    out = {}
    for htype in htypes:
        models[htype].load_state_dict(best_sds[htype])
        out[htype] = (models[htype], best_eps[htype], best_losses[htype])
    return out


def run_2c_orbitperm_on_trunk(trained_trunk_model, trunk_name, fold, gal_ids_te,
                              X_tr_norm, y_tr, X_val_norm, y_val, X_te_norm, d16_te, y_te, seed):
    """Runs exact 2C 8-view frozen protocol for OrbitPerm on a given trunk."""
    trained_trunk_model.eval()
    trunk_sd = {k: v.detach().cpu().clone() for k, v in trained_trunk_model.state_dict().items() if not k.startswith("fc")}
    X_tr_dev = X_tr_norm.to(DEVICE)
    X_va_dev = X_val_norm.to(DEVICE)
    y_va_dev = torch.tensor(y_val, dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        F_val = trained_trunk_model.forward_trunk(X_va_dev)
        tr_fs = []
        for g_idx in range(8):
            Xg = apply_d4_exact(X_tr_dev, g_idx)
            fs = [trained_trunk_model.forward_trunk(Xg[i:i + 64]) for i in range(0, len(Xg), 64)]
            tr_fs.append(torch.cat(fs, dim=0))
        F_tr = torch.cat(tr_fs, dim=0)
    y_tr_all = torch.tensor(np.tile(y_tr, 8), dtype=torch.long, device=DEVICE)

    torch.manual_seed(seed + 77)
    m = DNSteerableLeNetExtended(N=4, imsize=150, head_type="orbitperm", n_rings=6).to(DEVICE)
    m.load_state_dict(trunk_sd, strict=False)
    for k, p in m.named_parameters():
        if not k.startswith("fc"):
            p.requires_grad_(False)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
    best_loss = float("inf")
    best_sd = None
    N_tot = len(F_tr)
    for _ in range(50):
        m.train()
        perm = torch.randperm(N_tot, device=DEVICE)
        for i in range(0, N_tot, 64):
            idx = perm[i:i + 64]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m.forward_head(F_tr[idx]), y_tr_all[idx])
            loss.backward()
            opt.step()
        sched.step()
        m.eval()
        with torch.no_grad():
            vloss = float(F.cross_entropy(m.forward_head(F_val), y_va_dev))
        if vloss < best_loss:
            best_loss = vloss
            best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_sd)
    return evaluate_per_galaxy_full(
        m, gal_ids_te, fold, "Frozen_orbitperm", trunk_name, X_te_norm, d16_te, y_te, save_d16_margins=True
    )


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    tr_ds = MBFRConfident("data/mirabest", train=True, download=False)
    te_ds = MBFRConfident("data/mirabest", train=False, download=False)
    un_tr = MBFRUncertain("data/mirabest", train=True, download=False)
    un_te = MBFRUncertain("data/mirabest", train=False, download=False)

    tr_imgs, tr_lbls = tr_ds.data[:, :, :, 0], np.array(tr_ds.targets, dtype=np.int64)
    te_imgs, te_lbls = te_ds.data[:, :, :, 0], np.array(te_ds.targets, dtype=np.int64)
    all_imgs = np.concatenate([tr_imgs, te_imgs], axis=0)
    all_lbls = np.concatenate([tr_lbls, te_lbls], axis=0)
    all_ids = np.arange(len(all_imgs), dtype=np.int64)
    unc_imgs = np.concatenate([un_tr.data[:, :, :, 0], un_te.data[:, :, :, 0]], axis=0)
    unc_lbls = np.concatenate([np.array(un_tr.targets, dtype=np.int64), np.array(un_te.targets, dtype=np.int64)], axis=0)
    unc_ids = np.arange(len(unc_imgs), dtype=np.int64)

    # P1-0: Equal-batch N=4 audit (skip if already written cleanly)
    if not os.path.exists(os.path.join(OUT_DIR, "p1_2a_equal_n4_audit.csv")):
        run_p1_equal_n4_audit(te_imgs)
    else:
        print("P1-0 already saved cleanly at p1_2a_equal_n4_audit.csv, skipping.", flush=True)

    # Precompute PIL D16 orbits once
    print("\nPrecomputing PIL D16 orbits (833 Confident + 389 Uncertain)...", flush=True)
    tp = time.time()
    all_01 = to_raw_01(all_imgs)
    all_norm150 = to_norm_tensor(all_01, pad_to_151=False)
    all_d16_150 = precompute_d16_orbits_pil(all_imgs, pad_to_151=False)
    unc_norm150 = to_norm_tensor(to_raw_01(unc_imgs), pad_to_151=False)
    unc_d16_150 = precompute_d16_orbits_pil(unc_imgs, pad_to_151=False)
    print(f"Precomputation done in {time.time() - tp:.1f}s", flush=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Resume cleanly from any already-completed folds on disk!
    def load_if_exists(fname):
        p = os.path.join(OUT_DIR, fname)
        return pd.read_csv(p).to_dict("records") if os.path.exists(p) else []

    orbitperm_e2e_recs = load_if_exists("p1_2b_orbitperm_predictions.csv")
    orbitperm_unc_recs = load_if_exists("p1_uncertain_orbitperm_predictions.csv")
    orbitperm_curves = load_if_exists("p1_2b_orbitperm_curves.csv")
    orbitperm_best_ep = load_if_exists("p1_2b_orbitperm_best_epochs.csv")
    orbitperm_2c_recs = load_if_exists("p1_2c_orbitperm_predictions.csv")
    matched2b_frozen_recs = load_if_exists("p1_matched2b_frozen_predictions.csv")
    matched2b_best_ep = load_if_exists("p1_matched2b_frozen_best_epochs.csv")

    done_folds = set(r["fold"] for r in matched2b_frozen_recs) if matched2b_frozen_recs else set()
    print(f"Resuming P1-1 & P1-2 (already completed folds: {sorted(done_folds)})", flush=True)

    df_2b_ref = pd.read_csv(os.path.join(OUT_DIR, "final_2b_galaxy_predictions.csv"))

    for fold, (tr_val_idx, te_idx) in enumerate(skf.split(all_imgs, all_lbls)):
        if fold in done_folds:
            print(f"  Skipping already-completed fold {fold+1}/5", flush=True)
            continue
        ft0 = time.time()
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=100 + fold)
        sub_tr, sub_va = next(sss.split(all_imgs[tr_val_idx], all_lbls[tr_val_idx]))
        tr_idx = tr_val_idx[sub_tr]
        va_idx = tr_val_idx[sub_va]
        seed = fold * 10 + 1

        # 1. Train D4_OrbitPerm_K6 E2E (exact 2B protocol!)
        torch.manual_seed(seed)
        m_orb = DNSteerableLeNetExtended(N=4, imsize=150, head_type="orbitperm", n_rings=6).to(DEVICE)
        m_orb, bep, bvloss, curves = train_with_curves(
            m_orb, all_01[tr_idx], all_lbls[tr_idx], all_norm150[va_idx], all_lbls[va_idx],
            epochs=60, lr=1e-3, seed=seed, pad_to_151=False
        )
        for c in curves:
            c["fold"] = fold
            c["model"] = "D4_OrbitPerm_K6"
            orbitperm_curves.append(c)
        orbitperm_best_ep.append(dict(fold=fold, model="D4_OrbitPerm_K6", best_epoch=bep, best_val_loss=bvloss))
        recs_orb = evaluate_per_galaxy_full(
            m_orb, all_ids[te_idx], fold, "D4_OrbitPerm_K6", "end_to_end",
            all_norm150[te_idx], all_d16_150[te_idx], all_lbls[te_idx], save_d16_margins=True
        )
        orbitperm_e2e_recs.extend(recs_orb)
        u_recs_orb = evaluate_per_galaxy_full(
            m_orb, unc_ids, fold, "D4_OrbitPerm_K6", "end_to_end",
            unc_norm150, unc_d16_150, unc_lbls, save_d16_margins=False
        )
        orbitperm_unc_recs.extend(u_recs_orb)

        # 2. Reproduce exact seed Flatten & Radial trunks for 2C + Matched-2B Frozen Control
        torch.manual_seed(seed)
        m_flat = DNSteerableLeNetFinal(N=4, imsize=150, head_type="flatten").to(DEVICE)
        m_flat, _, _, _ = train_with_curves(
            m_flat, all_01[tr_idx], all_lbls[tr_idx], all_norm150[va_idx], all_lbls[va_idx],
            epochs=60, lr=1e-3, seed=seed, pad_to_151=False
        )
        torch.manual_seed(seed)
        m_rad = DNSteerableLeNetFinal(N=4, imsize=150, head_type="radial", n_rings=6).to(DEVICE)
        m_rad, _, _, _ = train_with_curves(
            m_rad, all_01[tr_idx], all_lbls[tr_idx], all_norm150[va_idx], all_lbls[va_idx],
            epochs=60, lr=1e-3, seed=seed, pad_to_151=False
        )

        # Verify trunk match against persisted 2B Flatten & Radial
        for mchk, mname in [(m_flat, "D4_Flatten"), (m_rad, "D4_Radial_K6")]:
            mchk.eval()
            with torch.no_grad():
                lg = mchk(all_norm150[te_idx].to(DEVICE)).cpu()
                acc_now = ((lg[:, 1] > lg[:, 0]).numpy() == all_lbls[te_idx]).mean()
            ref_acc = df_2b_ref[(df_2b_ref["model"] == mname) & (df_2b_ref["fold"] == fold)]["correct"].mean()
            print(f"    Fold {fold} {mname} trunk check: reproduced acc={acc_now*100:.2f}% vs saved 2B={ref_acc*100:.2f}%", flush=True)

        # 3. Complete 2C (8-view exact D4) for OrbitPerm on BOTH trunks
        for tname, tmod in [("flatten_trained_trunk", m_flat), ("radial_trained_trunk", m_rad)]:
            orbitperm_2c_recs.extend(
                run_2c_orbitperm_on_trunk(
                    tmod, tname, fold, all_ids[te_idx],
                    all_norm150[tr_idx], all_lbls[tr_idx],
                    all_norm150[va_idx], all_lbls[va_idx],
                    all_norm150[te_idx], all_d16_150[te_idx], all_lbls[te_idx],
                    seed=seed
                )
            )

        # 4. Protocol-Matched Frozen-Trunk Control (5x faster shared frozen trunk forward!)
        for tname, tmod in [("flatten_trained_trunk", m_flat), ("radial_trained_trunk", m_rad)]:
            res_map = train_all_frozen_heads_matched_2b(
                tmod, all_01[tr_idx], all_lbls[tr_idx],
                all_norm150[va_idx], all_lbls[va_idx],
                epochs=60, lr=1e-3, wd=1e-5, bs=110, seed=seed
            )
            for htype, (m_f, fbep, fbv) in res_map.items():
                matched2b_best_ep.append(dict(fold=fold, trunk_source=tname, model=f"Matched2B_{htype}", best_epoch=fbep, best_val_loss=fbv))
                matched2b_frozen_recs.extend(
                    evaluate_per_galaxy_full(
                        m_f, all_ids[te_idx], fold, f"Matched2B_{htype}", tname,
                        all_norm150[te_idx], all_d16_150[te_idx], all_lbls[te_idx], save_d16_margins=True
                    )
                )

        # Persist incrementally after every fold!
        pd.DataFrame(orbitperm_e2e_recs).to_csv(os.path.join(OUT_DIR, "p1_2b_orbitperm_predictions.csv"), index=False)
        pd.DataFrame(orbitperm_unc_recs).to_csv(os.path.join(OUT_DIR, "p1_uncertain_orbitperm_predictions.csv"), index=False)
        pd.DataFrame(orbitperm_curves).to_csv(os.path.join(OUT_DIR, "p1_2b_orbitperm_curves.csv"), index=False)
        pd.DataFrame(orbitperm_best_ep).to_csv(os.path.join(OUT_DIR, "p1_2b_orbitperm_best_epochs.csv"), index=False)
        pd.DataFrame(orbitperm_2c_recs).to_csv(os.path.join(OUT_DIR, "p1_2c_orbitperm_predictions.csv"), index=False)
        pd.DataFrame(matched2b_frozen_recs).to_csv(os.path.join(OUT_DIR, "p1_matched2b_frozen_predictions.csv"), index=False)
        pd.DataFrame(matched2b_best_ep).to_csv(os.path.join(OUT_DIR, "p1_matched2b_frozen_best_epochs.csv"), index=False)

        orb_acc = np.mean([r["correct"] for r in recs_orb]) * 100
        print(f"  Completed fold {fold+1}/5 (OrbitPerm E2E acc={orb_acc:.2f}% + 2C OrbitPerm + Matched-2B Frozen 2x5) in {time.time() - ft0:.1f}s", flush=True)

    # Quick summary printout
    df_orb = pd.DataFrame(orbitperm_e2e_recs)
    print(f"\n=== SUMMARY P1-1: D4_OrbitPerm_K6 E2E (N={len(df_orb)}) ===", flush=True)
    print(f"  Acc: {int(df_orb['correct'].sum())}/{len(df_orb)} ({df_orb['correct'].mean()*100:.2f}%), "
          f"D4 flips: {int(df_orb['d4_flipped'].sum())}, D16 flips: {int(df_orb['d16_flipped'].sum())}", flush=True)

    df_2co = pd.DataFrame(orbitperm_2c_recs)
    print("\n=== SUMMARY P1-2a: 2C 8-view Frozen OrbitPerm ===", flush=True)
    for ts, g in df_2co.groupby("trunk_source"):
        print(f"  {ts}: {int(g['correct'].sum())}/{len(g)} ({g['correct'].mean()*100:.2f}%), "
              f"D4={int(g['d4_flipped'].sum())}, D16={int(g['d16_flipped'].sum())}", flush=True)

    df_m2b = pd.DataFrame(matched2b_frozen_recs)
    print("\n=== SUMMARY P1-2b: PROTOCOL-MATCHED 2B FROZEN-TRUNK CONTROL (2x5) ===", flush=True)
    for (ts, m), g in df_m2b.groupby(["trunk_source", "model"]):
        p = torch.tensor(g["can_margin"].values, dtype=torch.float32)
        y = torch.tensor(g["label"].values, dtype=torch.float32)
        nll = F.binary_cross_entropy_with_logits(p, y).item()
        print(f"  {ts:22s} | {m:20s}: {int(g['correct'].sum()):3d}/{len(g)} ({g['correct'].mean()*100:5.2f}%) "
              f"NLL={nll:.4f} D4={int(g['d4_flipped'].sum()):3d} D16={int(g['d16_flipped'].sum()):3d}", flush=True)

    print(f"\nALL P1 STAGE-A CONTROLS COMPLETED IN {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
