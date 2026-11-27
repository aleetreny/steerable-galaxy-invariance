"""
Core Experiment Suite on MiraBest for E(2)-Steerable CNN Invariance Audit:
  1. Stage-wise layer-by-layer parity audit + stride-1 parity control (150^2 vs 151^2).
  2. Short-budget 5-fold CV (60 epochs, bs=110) with Global-6Stat capacity-matched control.
  3. Crossed frozen-trunk ablations (Flatten- and Radial-trained trunks) with full per-galaxy CSVs.
"""
import os
import sys
import json
import time
import math
import hashlib
import platform
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import f1_score
from scipy.stats import binomtest

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from MiraBest import MBFRConfident, MBFRUncertain
import e2cnn
from e2cnn import gspaces, nn as e2nn

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
DATAMEAN = 0.0031
DATATSTD = 0.0350
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "final_option2")


class BlurPool2d(nn.Module):
    def __init__(self, channels, sigma=0.6):
        super().__init__()
        k = 3
        ax = torch.arange(k, dtype=torch.float32) - (k - 1) / 2.0
        g = torch.exp(-0.5 * (ax / sigma) ** 2)
        kern = torch.outer(g, g)
        kern = kern / kern.sum()
        self.register_buffer("weight", kern.view(1, 1, k, k).repeat(channels, 1, 1, 1))
        self.channels = channels

    def forward(self, x):
        x = F.max_pool2d(x, kernel_size=2, stride=1, padding=0)
        return F.conv2d(x, self.weight, stride=2, padding=1, groups=self.channels)


class RadialRingPool2d(nn.Module):
    """Strictly D4-invariant concentric radial-ring spatial pooling (K=6 rings -> 16*6=96 dims)."""
    def __init__(self, spatial_size, n_rings=6):
        super().__init__()
        c = (spatial_size - 1) / 2.0
        yy, xx = torch.meshgrid(
            torch.arange(spatial_size, dtype=torch.float32),
            torch.arange(spatial_size, dtype=torch.float32),
            indexing="ij",
        )
        rr = torch.sqrt((yy - c) ** 2 + (xx - c) ** 2)
        edges = torch.linspace(0.0, c + 1e-4, n_rings)
        masks = []
        for i in range(n_rings - 1):
            m = (rr >= edges[i]) & (rr <= edges[i + 1]) if i == 0 else (rr > edges[i]) & (rr <= edges[i + 1])
            masks.append(m.float())
        masks.append((rr > edges[-1]).float())
        M = torch.stack(masks, dim=0)
        M = M / M.sum(dim=(1, 2), keepdim=True).clamp(min=1.0)
        self.register_buffer("ring_weights", M.view(n_rings, -1))
        self.n_rings = n_rings

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.matmul(x.reshape(B, C, H * W), self.ring_weights.T)
        return out.reshape(B, C * self.n_rings)


class Global6StatPool2d(nn.Module):
    """
    Capacity-matched strictly permutation/D4-invariant global readout (6 order-invariant stats per
    channel -> 16*6 = 96 dims, IDENTICAL head size 21,974 params to RadialRingPool2d(K=6),
    ZERO radial/spatial location information!).
    Stats: mean, std, max, 75th percentile, 90th percentile, RMS.
    """
    def forward(self, x):
        B, C, H, W = x.shape
        xf = x.reshape(B, C, H * W)
        mean = xf.mean(dim=-1)
        std = xf.std(dim=-1, unbiased=False)
        mx = xf.max(dim=-1).values
        rms = torch.sqrt((xf * xf).mean(dim=-1) + 1e-12)
        # Exact sorted order stats (strictly permutation-invariant & MPS-safe via sort!)
        xs, _ = torch.sort(xf, dim=-1)
        n = H * W
        q75 = xs[:, :, int(0.75 * (n - 1))]
        q90 = xs[:, :, int(0.90 * (n - 1))]
        return torch.stack([mean, std, mx, q75, q90, rms], dim=-1).reshape(B, C * 6)


class VanillaLeNetCtrl(nn.Module):
    def __init__(self, imsize=150):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=1)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5, padding=1)
        self.pool1 = BlurPool2d(6)
        self.pool2 = BlurPool2d(16)
        z = ((imsize - 2) // 2 - 2) // 2
        self.fc1 = nn.Linear(16 * z * z, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 2)
        self.drop = nn.Dropout(p=0.5)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = x.reshape(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(self.drop(x))


class DNSteerableLeNetFinal(nn.Module):
    """
    Exact Scaife & Porter (commit 90d104b3) DNSteerableLeNet trunk with selectable readout:
      - 'flatten':     20,736 -> 120 -> 84 -> 2 (2,498,774 head params)
      - 'gap':             16 -> 120 -> 84 -> 2 (   12,374 head params)
      - 'global6stat':     96 -> 120 -> 84 -> 2 (   21,974 head params; exact D4-inv, NO spatial info)
      - 'radial':          96 -> 120 -> 84 -> 2 (   21,974 head params; exact D4-inv, radial rings K=6)
    Optional pool_stride=1 for Fix 1 parity-decimation causal control!
    """
    def __init__(self, N=4, imsize=150, head_type="flatten", n_rings=6, pool_stride=2):
        super().__init__()
        self.N = N
        self.head_type = head_type
        self.pool_stride = pool_stride
        self.r2_act = gspaces.FlipRot2dOnR2(N=N)
        in_type = e2nn.FieldType(self.r2_act, [self.r2_act.trivial_repr])
        self.input_type = in_type

        out1 = e2nn.FieldType(self.r2_act, 6 * [self.r2_act.regular_repr])
        self.conv1 = e2nn.R2Conv(in_type, out1, kernel_size=5, padding=1, bias=False)
        self.relu1 = e2nn.ReLU(out1, inplace=True)
        self.pool1 = e2nn.PointwiseMaxPoolAntialiased(out1, kernel_size=2, stride=pool_stride)

        out2 = e2nn.FieldType(self.r2_act, 16 * [self.r2_act.regular_repr])
        self.conv2 = e2nn.R2Conv(self.pool1.out_type, out2, kernel_size=5, padding=1, bias=False)
        self.relu2 = e2nn.ReLU(out2, inplace=True)
        self.pool2 = e2nn.PointwiseMaxPoolAntialiased(out2, kernel_size=2, stride=pool_stride)
        self.gpool = e2nn.GroupPooling(out2)

        if pool_stride == 2:
            z1 = (imsize - 2) // 2
            self.feat_spatial = (z1 - 2) // 2
        else:
            self.feat_spatial = imsize - 6  # conv(-2), max(-1), conv(-2), max(-1)

        if head_type == "flatten":
            in_dim = 16 * self.feat_spatial * self.feat_spatial
        elif head_type == "gap":
            in_dim = 16
        elif head_type == "global6stat":
            self.g6_pool = Global6StatPool2d()
            in_dim = 16 * 6
        elif head_type == "radial":
            self.radial_pool = RadialRingPool2d(self.feat_spatial, n_rings=n_rings)
            in_dim = 16 * n_rings
        else:
            raise ValueError(head_type)

        self.fc1 = nn.Linear(in_dim, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 2)
        self.drop = nn.Dropout(p=0.5)

    def forward_stages(self, x):
        gx = e2nn.GeometricTensor(x, self.input_type)
        s1 = self.relu1(self.conv1(gx))
        s2 = self.pool1(s1)
        s3 = self.relu2(self.conv2(s2))
        s4 = self.pool2(s3)
        s5 = self.gpool(s4)
        return dict(
            after_conv1=s1, after_pool1=s2, after_conv2=s3, after_pool2=s4, after_gpool=s5
        )

    def forward_trunk(self, x):
        gx = e2nn.GeometricTensor(x, self.input_type)
        gx = self.pool1(self.relu1(self.conv1(gx)))
        gx = self.pool2(self.relu2(self.conv2(gx)))
        return self.gpool(gx).tensor

    def forward_head(self, feat):
        if self.head_type == "flatten":
            h = feat.reshape(feat.size(0), -1)
        elif self.head_type == "gap":
            h = feat.mean(dim=(-2, -1))
        elif self.head_type == "global6stat":
            h = self.g6_pool(feat)
        elif self.head_type == "radial":
            h = self.radial_pool(feat)
        h = F.relu(self.fc1(h))
        h = F.relu(self.fc2(h))
        return self.fc3(self.drop(h))

    def forward(self, x):
        return self.forward_head(self.forward_trunk(x))


def apply_d4_exact(x, idx):
    out = torch.rot90(x, k=idx % 4, dims=(-2, -1))
    if idx >= 4:
        out = torch.flip(out, dims=(-1,))
    return out


def to_raw_01(imgs_uint8):
    return torch.tensor(imgs_uint8.astype(np.float32) / 255.0, dtype=torch.float32)[:, None, :, :]


def to_norm_tensor(x_raw_01, pad_to_151=False):
    x = F.pad(x_raw_01, (0, 1, 0, 1), mode="constant", value=0.0) if pad_to_151 else x_raw_01
    return (x - DATAMEAN) / DATATSTD


def gpu_rotate_batch(x_raw_01, full_o2=True, pad_to_151=False, gen=None):
    B = x_raw_01.shape[0]
    x = x_raw_01
    if full_o2:
        fh = torch.rand(B, device=x.device, generator=gen) < 0.5
        fv = torch.rand(B, device=x.device, generator=gen) < 0.5
        if fh.any():
            x = torch.where(fh[:, None, None, None], torch.flip(x, dims=(-1,)), x)
        if fv.any():
            x = torch.where(fv[:, None, None, None], torch.flip(x, dims=(-2,)), x)
    angles = torch.rand(B, device=x.device, generator=gen) * (2.0 * math.pi)
    c = torch.cos(angles)
    s = torch.sin(angles)
    zeros = torch.zeros_like(c)
    theta = torch.stack([torch.stack([c, -s, zeros], dim=1), torch.stack([s, c, zeros], dim=1)], dim=1)
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    if pad_to_151:
        x = F.pad(x, (0, 1, 0, 1), mode="constant", value=0.0)
    return (x - DATAMEAN) / DATATSTD


def precompute_d16_orbits_pil(imgs_uint8, pad_to_151=False):
    H = 151 if pad_to_151 else 150
    out = np.empty((len(imgs_uint8), 32, 1, H, H), dtype=np.float32)
    for i, im in enumerate(imgs_uint8):
        pil = Image.fromarray(im, mode="L")
        k_idx = 0
        for flip in [False, True]:
            base = pil.transpose(Image.FLIP_LEFT_RIGHT) if flip else pil
            for k in range(16):
                rot = base.rotate(k * 22.5, resample=Image.BILINEAR, expand=False, fillcolor=0)
                arr = np.asarray(rot, dtype=np.float32) / 255.0
                if pad_to_151:
                    arr = np.pad(arr, ((0, 1), (0, 1)), mode="constant", constant_values=0.0)
                out[i, k_idx, 0] = (arr - DATAMEAN) / DATATSTD
                k_idx += 1
    return out


def compute_ece(probs, labels, n_bins=10):
    confs = np.maximum(probs, 1.0 - probs)
    preds = (probs >= 0.5).astype(np.int64)
    accs = (preds == labels).astype(np.float64)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confs >= edges[i]) & (confs <= edges[i + 1] if i == n_bins - 1 else confs < edges[i + 1])
        if mask.any():
            ece += mask.mean() * abs(accs[mask].mean() - confs[mask].mean())
    return float(ece)


@torch.no_grad()
def run_fix1_layer_audit(te_imgs, te_lbls):
    """
    FIX 1: Reproducible layer-by-layer equivariance audit with identical conv weights across:
      - 150x150 (D4 & D16, stride=2)
      - 151x151 (D4 & D16, stride=2 — Scaife & Porter Pad(0,0,1,1))
      - 151x151 stride-1 parity-preserving control (D4)
    Uses exact group-space transform g.transform() on every intermediate GeometricTensor!
    """
    print("\n" + "=" * 96, flush=True)
    print("FIX 1 (2A): LAYER-BY-LAYER EQUIVARIANCE AUDIT + STRIDE-1 PARITY CONTROL (Real MiraBest N=16)", flush=True)
    print("=" * 96, flush=True)
    sub = te_imgs[:16]
    X150 = to_norm_tensor(to_raw_01(sub), pad_to_151=False)
    X151 = to_norm_tensor(to_raw_01(sub), pad_to_151=True)

    # Assertion: PIL angle=0 matches canonical image identically!
    orb0 = precompute_d16_orbits_pil(sub[:4], pad_to_151=False)[:, 0]
    max_pil0_diff = float(np.max(np.abs(orb0 - X150[:4].numpy())))
    assert max_pil0_diff < 1e-6, f"PIL 0-deg mismatch: {max_pil0_diff}"
    print(f"  [ASSERT PASS] PIL 0-deg == canonical exact match (max abs diff = {max_pil0_diff:.2e})", flush=True)

    layer_rows = []
    head_rows = []

    for N in [4, 16]:
        torch.manual_seed(42)
        base_m = DNSteerableLeNetFinal(N=N, imsize=150, head_type="flatten", pool_stride=2).to(DEVICE).eval()
        conv_sd = {k: v.detach().cpu().clone() for k, v in base_m.state_dict().items() if k.startswith("conv")}

        configs = [(150, 2, X150, "150x150_s2"), (151, 2, X151, "151x151_s2_SP")]
        if N == 4:
            configs.append((151, 1, X151[:4], "151x151_s1_parity_ctrl"))

        for imsize, stride, X_in_cpu, tag in configs:
            t_c = time.time()
            m = DNSteerableLeNetFinal(N=N, imsize=imsize, head_type="flatten", pool_stride=stride).to(DEVICE).eval()
            m.load_state_dict(conv_sd, strict=False)
            step = N // 4
            d4_elems = [g for g in m.r2_act.fibergroup.elements if (g[1] % step == 0)]
            assert len(d4_elems) == 8, f"Expected 8 D4 elements, got {len(d4_elems)}"

            # Compute stages on MPS, move to CPU for exact GeometricTensor.transform(g)
            s0_dev = m.forward_stages(X_in_cpu.to(DEVICE))
            stage_names = ["after_conv1", "after_pool1", "after_conv2", "after_pool2", "after_gpool"]
            s0_cpu = {sn: e2nn.GeometricTensor(s0_dev[sn].tensor.cpu(), s0_dev[sn].type) for sn in stage_names}
            stage_errs = {sn: [] for sn in stage_names}
            for g in d4_elems[1:]:
                Xg_cpu = e2nn.GeometricTensor(X_in_cpu, m.input_type).transform(g).tensor
                sg_dev = m.forward_stages(Xg_cpu.to(DEVICE))
                for sn in stage_names:
                    expected = s0_cpu[sn].transform(g).tensor
                    actual = sg_dev[sn].tensor.cpu()
                    err = float((actual - expected).norm() / expected.norm().clamp(min=1e-12))
                    stage_errs[sn].append(err)

            row = dict(group=f"D{N}", config=tag, imsize=imsize, stride=stride)
            for sn in stage_names:
                row[f"{sn}_mean"] = float(np.mean(stage_errs[sn]))
                row[f"{sn}_max"] = float(np.max(stage_errs[sn]))
            layer_rows.append(row)
            print(f"  [{tag:22s} D{N:2d}] conv1={row['after_conv1_mean']:.2e} pool1={row['after_pool1_mean']:.2e} gpool={row['after_gpool_mean']:.4f} ({time.time()-t_c:.1f}s)", flush=True)

            if stride == 2:
                X_in_dev = X_in_cpu.to(DEVICE)
                F_d4 = [m.forward_trunk(apply_d4_exact(X_in_dev, g_idx)) for g_idx in range(8)]
                for htype in ["flatten", "gap", "global6stat", "radial"]:
                    torch.manual_seed(99)
                    mh = DNSteerableLeNetFinal(N=N, imsize=imsize, head_type=htype, pool_stride=2).to(DEVICE).eval()
                    mh.load_state_dict(conv_sd, strict=False)
                    n_conv = sum(p.numel() for k, p in mh.named_parameters() if "conv" in k)
                    n_fc = sum(p.numel() for k, p in mh.named_parameters() if "fc" in k)
                    margins = np.stack([(mh.forward_head(Fg)[:, 1] - mh.forward_head(Fg)[:, 0]).cpu().numpy() for Fg in F_d4], axis=1)
                    preds = (margins > 0).astype(np.int64)
                    std_mean = float(margins.std(axis=1).mean())
                    flip_rate = float((preds.min(axis=1) != preds.max(axis=1)).mean())
                    if tag == "150x150_s2" and htype in ("gap", "global6stat", "radial"):
                        assert std_mean < 1e-5, f"Expected exact D4 invariance for {tag}/{htype}, got {std_mean}"
                    head_rows.append(dict(
                        group=f"D{N}", config=tag, head=htype, conv_params=n_conv, fc_params=n_fc,
                        trunk_gpool_err_mean=row["after_gpool_mean"],
                        untrained_d4_logit_std=std_mean, untrained_d4_flip=flip_rate,
                    ))

    df_layers = pd.DataFrame(layer_rows)
    df_heads = pd.DataFrame(head_rows)
    df_layers.to_csv(os.path.join(OUT_DIR, "final_2a_layer_audit.csv"), index=False)
    df_heads.to_csv(os.path.join(OUT_DIR, "final_2a_head_audit.csv"), index=False)

    print("\n--- LAYER-BY-LAYER D4 EQUIVARIANCE RELATIVE ERROR (Identical Conv Weights) ---")
    cols_show = ["group", "config", "after_conv1_mean", "after_pool1_mean", "after_conv2_mean", "after_pool2_mean", "after_gpool_mean", "after_gpool_max"]
    print(df_layers[cols_show].to_string(index=False, float_format=lambda v: f"{v:.2e}" if v < 1e-3 else f"{v:.4f}"))
    print("\n--- UNTRAINED HEAD INVARIANCE AUDIT (All assertions passed on 150x150!) ---")
    print(df_heads.to_string(index=False, float_format=lambda v: f"{v:.2e}" if v < 1e-3 else f"{v:.4f}"))
    return df_layers, df_heads


@torch.no_grad()
def evaluate_per_galaxy(model, gal_ids, fold, model_name, trunk_source, X_can_norm, d16_orbits_np, labels, batch_sz=128):
    """Returns per-galaxy auditable DataFrame + summary dict."""
    model.eval()
    X_can = X_can_norm.to(DEVICE)
    N = len(labels)

    logits_can = torch.cat([model(X_can[i:i + batch_sz]).cpu() for i in range(0, N, batch_sz)], dim=0)
    probs_can = F.softmax(logits_can, dim=1)[:, 1].numpy()
    margins_can = (logits_can[:, 1] - logits_can[:, 0]).numpy()
    preds_can = (margins_can > 0.0).astype(np.int64)

    d4_margins = np.zeros((N, 8), dtype=np.float32)
    for g_idx in range(8):
        Xg = apply_d4_exact(X_can, g_idx)
        lg = torch.cat([model(Xg[i:i + batch_sz]).cpu() for i in range(0, N, batch_sz)], dim=0)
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
        records.append(rec)

    summary = dict(
        acc=float((preds_can == labels).mean()),
        f1=float(f1_score(labels, preds_can, average="macro")),
        nll=float(F.cross_entropy(logits_can, torch.tensor(labels, dtype=torch.long))),
        ece=compute_ece(probs_can, labels),
        d4_logit_std=float(d4_std.mean()),
        d4_flip_rate=float(d4_flip.mean()),
        d16_logit_std=float(d16_std.mean()),
        d16_flip_rate=float(d16_flip.mean()),
    )
    return records, summary


def train_with_curves(model, X_tr_01, y_tr, X_val_norm, y_val, epochs, lr, seed, pad_to_151=False):
    torch.manual_seed(seed)
    gen = torch.Generator(device=DEVICE).manual_seed(seed + 100)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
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
    bs = 110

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
    return model, best_ep, best_loss, curves


def run_crossed_frozen_heads(trained_trunk_model, trunk_name, fold, gal_ids_te,
                             X_tr_norm, y_tr, X_val_norm, y_val, X_te_norm, d16_te, y_te, seed):
    """
    FIX 2: Freeze a trained D4 trunk (either Flatten-trained OR Radial-trained) and train ALL FOUR
    readouts (flatten, gap, global6stat, radial) from scratch with IDENTICAL D4 aug and LR!
    """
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

    all_recs = []
    for htype in ["flatten", "gap", "global6stat", "radial"]:
        torch.manual_seed(seed + 77)
        m = DNSteerableLeNetFinal(N=4, imsize=150, head_type=htype, n_rings=6).to(DEVICE)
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
        recs, _ = evaluate_per_galaxy(
            m, gal_ids_te, fold, f"Frozen_{htype}", trunk_name, X_te_norm, d16_te, y_te
        )
        all_recs.extend(recs)
    return all_recs


def analyze_from_persisted_csv(df_gal, title, pairs):
    """FIX 3: Compute ALL headline stats strictly from persisted per-galaxy predictions CSV!"""
    print(f"\n--- {title} (Computed Directly from Persisted Per-Galaxy CSV) ---")
    rows = []
    for (m, ts), g in df_gal.groupby(["model", "trunk_source"]):
        assert g["galaxy_id"].nunique() == len(g), f"Duplicate galaxy IDs in {m}/{ts}!"
        n = len(g)
        acc = g["correct"].mean()
        f1 = f1_score(g["label"], g["can_pred"], average="macro")
        # Binary NLL from clipped prob
        p = np.clip(g["can_prob"].values, 1e-7, 1.0 - 1e-7)
        y = g["label"].values
        nll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
        ece = compute_ece(g["can_prob"].values, y)
        rows.append(dict(
            model=m, trunk_source=ts, N=n,
            correct=int(g["correct"].sum()), acc=acc, f1=f1, nll=nll, ece=ece,
            d4_flips=int(g["d4_flipped"].sum()), d4_flip_pct=100.0 * g["d4_flipped"].mean(),
            d4_std=g["d4_logit_std"].mean(),
            d16_flips=int(g["d16_flipped"].sum()), d16_flip_pct=100.0 * g["d16_flipped"].mean(),
            d16_std=g["d16_logit_std"].mean(),
        ))
    df_sum = pd.DataFrame(rows)
    print(df_sum.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("  Paired galaxy-level contrasts (conditional OOF bootstrap 95% CI + exact McNemar + per-fold net wins):")
    rng = np.random.default_rng(0)
    for (m1, ts1), (m2, ts2) in pairs:
        g1 = df_gal[(df_gal["model"] == m1) & (df_gal["trunk_source"] == ts1)].sort_values("galaxy_id")
        g2 = df_gal[(df_gal["model"] == m2) & (df_gal["trunk_source"] == ts2)].sort_values("galaxy_id")
        assert np.array_equal(g1["galaxy_id"].values, g2["galaxy_id"].values)
        c1 = g1["correct"].values.astype(np.float64)
        c2 = g2["correct"].values.astype(np.float64)
        diff = (c1 - c2) * 100.0
        idx = rng.integers(0, len(diff), size=(4000, len(diff)))
        lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
        b10 = int(((c1 == 1) & (c2 == 0)).sum())
        b01 = int(((c1 == 0) & (c2 == 1)).sum())
        pval = float(binomtest(min(b10, b01), b10 + b01, 0.5).pvalue) if (b10 + b01) > 0 else 1.0
        fold_net = []
        for f in sorted(g1["fold"].unique()):
            fm = (g1["fold"].values == f)
            fold_net.append(int((c1[fm] - c2[fm]).sum()))
        d_d4 = int(g1["d4_flipped"].sum() - g2["d4_flipped"].sum())
        d_d16 = int(g1["d16_flipped"].sum() - g2["d16_flipped"].sum())
        print(
            f"    {m1}({ts1}) vs {m2}({ts2}): dAcc={diff.mean():+5.2f}pp [{lo:+5.2f},{hi:+5.2f}] "
            f"(McNemar p={pval:.2e}, wins={b10}/{b01}, folds={fold_net}) | dD4_flips={d_d4:+d} | dD16_flips={d_d16:+d}"
        )
    return df_sum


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

    # Verify zero duplicate images across all 1222 Confident+Uncertain
    hashes = [hashlib.md5(im.tobytes()).hexdigest() for im in np.concatenate([all_imgs, unc_imgs], axis=0)]
    assert len(set(hashes)) == len(hashes), "Duplicate image detected!"

    env_meta = dict(
        python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
        e2cnn=getattr(e2cnn, "__version__", "0.2.3"), device=str(DEVICE),
        n_confident=int(len(all_imgs)), n_train_orig=int(len(tr_imgs)), n_test_orig=int(len(te_imgs)),
        n_uncertain=int(len(unc_imgs)), unique_md5_hashes=len(set(hashes)),
    )
    with open(os.path.join(OUT_DIR, "environment_metadata.json"), "w") as f:
        json.dump(env_meta, f, indent=2)
    print(f"Metadata verified & saved: {env_meta}", flush=True)

    # =========================================================================
    # FIX 1: LAYER-BY-LAYER AUDIT (2A) + STRIDE-1 PARITY CONTROL
    # =========================================================================
    run_fix1_layer_audit(te_imgs, te_lbls)

    # Precompute D16 PIL orbits ONCE
    print("\nPrecomputing PIL D16 orbits (833 Confident + 389 Uncertain)...", flush=True)
    tp = time.time()
    all_01 = to_raw_01(all_imgs)
    all_norm150 = to_norm_tensor(all_01, pad_to_151=False)
    all_d16_150 = precompute_d16_orbits_pil(all_imgs, pad_to_151=False)
    unc_norm150 = to_norm_tensor(to_raw_01(unc_imgs), pad_to_151=False)
    unc_d16_150 = precompute_d16_orbits_pil(unc_imgs, pad_to_151=False)
    print(f"Precomputation done in {time.time() - tp:.1f}s", flush=True)

    # =========================================================================
    # FIX 2 & 3: 5-FOLD CV (ALL 833 GALAXIES, EQUAL LR=1e-3, 60 EPOCHS) +
    #            GLOBAL6STAT CAPACITY CONTROL + 2x4 CROSSED FROZEN-TRUNK ABLATION
    # =========================================================================
    print("\n" + "=" * 96, flush=True)
    print("FIX 2 & 3: 5-FOLD CV (60 epochs, equal LR=1e-3) + GLOBAL6STAT CONTROL + 2x4 CROSSED TRUNKS", flush=True)
    print("=" * 96, flush=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model_specs = [
        ("Vanilla_Ctrl_O2_Blur", lambda: VanillaLeNetCtrl(150),                              1e-3),
        ("D4_Flatten",           lambda: DNSteerableLeNetFinal(4, 150, "flatten"),           1e-3),
        ("D4_GAP",               lambda: DNSteerableLeNetFinal(4, 150, "gap"),               1e-3),
        ("D4_Global6Stat",       lambda: DNSteerableLeNetFinal(4, 150, "global6stat"),       1e-3),
        ("D4_Radial_K6",         lambda: DNSteerableLeNetFinal(4, 150, "radial", n_rings=6), 1e-3),
    ]

    e2e_gal_records = []
    unc_gal_records = []
    crossed_gal_records = []
    curve_records = []
    best_ep_rows = []

    for fold, (tr_val_idx, te_idx) in enumerate(skf.split(all_imgs, all_lbls)):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=100 + fold)
        sub_tr, sub_va = next(sss.split(all_imgs[tr_val_idx], all_lbls[tr_val_idx]))
        tr_idx = tr_val_idx[sub_tr]
        va_idx = tr_val_idx[sub_va]

        ft0 = time.time()
        trained_trunks = {}

        for mname, ctor, lr in model_specs:
            torch.manual_seed(fold * 10 + 1)
            m = ctor().to(DEVICE)
            m, best_ep, best_vloss, curves = train_with_curves(
                m, all_01[tr_idx], all_lbls[tr_idx], all_norm150[va_idx], all_lbls[va_idx],
                epochs=60, lr=lr, seed=fold * 10 + 1, pad_to_151=False
            )
            for c in curves:
                c["fold"] = fold
                c["model"] = mname
                curve_records.append(c)
            best_ep_rows.append(dict(fold=fold, model=mname, best_epoch=best_ep, best_val_loss=best_vloss))

            recs, summ = evaluate_per_galaxy(
                m, all_ids[te_idx], fold, mname, "end_to_end",
                all_norm150[te_idx], all_d16_150[te_idx], all_lbls[te_idx]
            )
            e2e_gal_records.extend(recs)

            # Evaluate OOD Uncertain (389 galaxies)
            u_recs, _ = evaluate_per_galaxy(
                m, unc_ids, fold, mname, "end_to_end",
                unc_norm150, unc_d16_150, unc_lbls
            )
            unc_gal_records.extend(u_recs)

            if mname in ("D4_Flatten", "D4_Radial_K6"):
                trained_trunks[mname] = m

        # 2x4 CROSSED FROZEN-TRUNK ABLATION (Both Flatten-trained AND Radial-trained trunks!)
        for trunk_label, trunk_model in [
            ("flatten_trained_trunk", trained_trunks["D4_Flatten"]),
            ("radial_trained_trunk",  trained_trunks["D4_Radial_K6"]),
        ]:
            c_recs = run_crossed_frozen_heads(
                trunk_model, trunk_label, fold, all_ids[te_idx],
                all_norm150[tr_idx], all_lbls[tr_idx],
                all_norm150[va_idx], all_lbls[va_idx],
                all_norm150[te_idx], all_d16_150[te_idx], all_lbls[te_idx],
                seed=fold * 10 + 1
            )
            crossed_gal_records.extend(c_recs)

        print(f"  Completed fold {fold+1}/5 (5 E2E models + 2x4 crossed frozen trunks + Uncertain) in {time.time() - ft0:.1f}s", flush=True)

        # Persist incrementally after every fold so zero work can ever be lost!
        pd.DataFrame(e2e_gal_records).to_csv(os.path.join(OUT_DIR, "final_2b_galaxy_predictions.csv"), index=False)
        pd.DataFrame(crossed_gal_records).to_csv(os.path.join(OUT_DIR, "final_2c_crossed_galaxy_predictions.csv"), index=False)
        pd.DataFrame(unc_gal_records).to_csv(os.path.join(OUT_DIR, "final_uncertain_galaxy_predictions.csv"), index=False)
        pd.DataFrame(curve_records).to_csv(os.path.join(OUT_DIR, "final_2b_convergence_curves.csv"), index=False)
        pd.DataFrame(best_ep_rows).to_csv(os.path.join(OUT_DIR, "final_2b_best_epochs.csv"), index=False)

    df_e2e = pd.DataFrame(e2e_gal_records)
    df_crx = pd.DataFrame(crossed_gal_records)
    df_unc = pd.DataFrame(unc_gal_records)
    df_ep = pd.DataFrame(best_ep_rows)

    print("\n--- CONVERGENCE DIAGNOSTIC: SELECTED BEST EPOCH (out of 60) ---")
    print(df_ep.groupby("model")[["best_epoch", "best_val_loss"]].agg(["mean", "min", "max"]).round(4).to_string())

    analyze_from_persisted_csv(
        df_e2e,
        "FINAL 2B END-TO-END 5-FOLD CV (N=833 UNIQUE GALAXIES, EQUAL LR=1e-3, 60 EPOCHS)",
        [
            (("D4_GAP", "end_to_end"),         ("D4_Flatten", "end_to_end")),
            (("D4_Global6Stat", "end_to_end"), ("D4_GAP", "end_to_end")),
            (("D4_Radial_K6", "end_to_end"),   ("D4_GAP", "end_to_end")),
            (("D4_Radial_K6", "end_to_end"),   ("D4_Global6Stat", "end_to_end")),
            (("D4_Radial_K6", "end_to_end"),   ("D4_Flatten", "end_to_end")),
            (("D4_Flatten", "end_to_end"),     ("Vanilla_Ctrl_O2_Blur", "end_to_end")),
        ],
    )

    analyze_from_persisted_csv(
        df_crx,
        "FINAL 2C 2x4 CROSSED FROZEN-TRUNK ABLATION (N=833, BOTH FLATTEN & RADIAL TRUNKS)",
        [
            (("Frozen_radial", "flatten_trained_trunk"), ("Frozen_gap", "flatten_trained_trunk")),
            (("Frozen_radial", "flatten_trained_trunk"), ("Frozen_global6stat", "flatten_trained_trunk")),
            (("Frozen_radial", "flatten_trained_trunk"), ("Frozen_flatten", "flatten_trained_trunk")),
            (("Frozen_radial", "radial_trained_trunk"),  ("Frozen_gap", "radial_trained_trunk")),
            (("Frozen_radial", "radial_trained_trunk"),  ("Frozen_global6stat", "radial_trained_trunk")),
            (("Frozen_radial", "radial_trained_trunk"),  ("Frozen_flatten", "radial_trained_trunk")),
        ],
    )

    print("\n--- FINAL UNCERTAIN OOD SUMMARY (N=389 x 5 fold models) ---")
    u_sum = df_unc.groupby(["model", "fold"]).agg(
        acc=("correct", "mean"), d4_flip=("d4_flipped", "mean"),
        d16_flip=("d16_flipped", "mean"), d4_std=("d4_logit_std", "mean"),
    ).groupby("model").mean().round(4)
    print(u_sum.to_string())

    # =========================================================================
    # BONUS: Add D16_Global6Stat (150x150) on original 104-galaxy split to complement Test 2D
    # =========================================================================
    print("\n" + "=" * 96, flush=True)
    print("BONUS 2D: D16_Global6Stat (150x150, capacity-matched to D16_radial) on orig 104 test split", flush=True)
    print("=" * 96, flush=True)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    s_tr, s_va = next(sss.split(tr_imgs, tr_lbls))
    tr_01 = to_raw_01(tr_imgs)
    te_01 = to_raw_01(te_imgs)
    te_d16_150 = all_d16_150[len(tr_imgs):]
    torch.manual_seed(42)
    m_d16_g6 = DNSteerableLeNetFinal(N=16, imsize=150, head_type="global6stat").to(DEVICE)
    td = time.time()
    m_d16_g6, bep, _, _ = train_with_curves(
        m_d16_g6, tr_01[s_tr], tr_lbls[s_tr], to_norm_tensor(tr_01[s_va], False), tr_lbls[s_va],
        epochs=30, lr=1e-3, seed=42, pad_to_151=False
    )
    recs_g6, sum_g6 = evaluate_per_galaxy(
        m_d16_g6, np.arange(len(te_imgs)), 0, "D16_global6stat", "orig_split_150",
        to_norm_tensor(te_01, False), te_d16_150, te_lbls, batch_sz=64
    )
    pd.DataFrame(recs_g6).to_csv(os.path.join(OUT_DIR, "final_2d_d16_global6stat_predictions.csv"), index=False)
    print(f"  D16_global6stat (150x150): acc={sum_g6['acc']:.4f} ({int(round(sum_g6['acc']*104))}/104), nll={sum_g6['nll']:.4f}, D4_flip={sum_g6['d4_flip_rate']:.4f}, D16_flip={sum_g6['d16_flip_rate']:.4f} ({time.time()-td:.1f}s)", flush=True)

    print(f"\nALL DEFINITIVE OPTION 2 EXPERIMENTS COMPLETED IN {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
