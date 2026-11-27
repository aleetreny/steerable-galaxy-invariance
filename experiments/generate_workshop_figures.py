"""
Generate the 2 publication-grade, compact inline vector figures for the NeurIPS ML4PS workshop paper:
  - fig1_mechanism_and_parity.pdf (5.5 x 2.15 in):
      (a) MiraBest FRI vs. FRII cutouts with radial ring schematic
      (b) Stage-wise exact-D4 relative equivariance error (150^2 vs 151^2 vs stride-1 ctrl)
      (c) Visual pooling mask schematic: Fixed Radial vs. OrbitPerm vs. CentroidRadial (shifted)
  - fig2_pareto_and_shifts.pdf (5.5 x 2.25 in):
      (a) Long-budget 5-fold CV accuracy vs. 32-view PIL flip rate (with exact D4 flips & 8x D4-TTA)
      (b) Off-center astrometric shift stress test (Delta = 0..12 px: CentroidRadial flat at ~90%!)
      (c) Budget sensitivity (Short E2E ~300 steps vs Long E2E ~1,080 steps vs Frozen Trunk ~3.4k steps)
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(ROOT)
RES_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(ROOT, "experiments"))
from MiraBest import MBFRConfident
from run_readout_controls import OrbitPermPool2d

DATA_DIR = os.path.join(ROOT, "data", "mirabest")
if not os.path.exists(os.path.join(DATA_DIR, "batches")):
    DATA_DIR = os.path.join(PARENT, "data", "mirabest")

# NeurIPS-native crisp typography (Times-compatible serif/sans, readable at 5.5 in width)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.3,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "lines.linewidth": 1.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito palette
C_FLAT = "#D55E00"   # Vermilion
C_GAP  = "#7F7F7F"   # Neutral gray
C_G6   = "#CC79A7"   # Reddish purple
C_ORB  = "#E69F00"   # Orange/gold
C_RAD  = "#0072B2"   # Deep blue
C_CRAD = "#009E73"   # Bluish green (hero)
C_VAN  = "#333333"   # Dark charcoal


def make_fig1():
    fig = plt.figure(figsize=(5.5, 2.08))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.35, 1.15], wspace=0.34,
                          left=0.02, right=0.985, top=0.87, bottom=0.17)

    # --- Panel (a): Illustrative FRI & FRII cutouts with schematic radial rings ---
    gs_a = gs[0].subgridspec(1, 2, wspace=0.06)
    ds = MBFRConfident(DATA_DIR, train=True, download=False)
    imgs = ds.data[:, :, :, 0]
    lbls = np.array(ds.targets)
    # Pick clean, high-SNR illustrative FRI (0) and FRII (1)
    fri_idx = np.where(lbls == 0)[0][12]
    frii_idx = np.where(lbls == 1)[0][7]
    for sub_i, (idx, name) in enumerate([(fri_idx, "FRI (core-bright)"), (frii_idx, "FRII (edge-bright)")]):
        ax = fig.add_subplot(gs_a[sub_i])
        im = np.log1p(imgs[idx].astype(np.float32))
        ax.imshow(im, cmap="inferno", origin="lower")
        c = 74.5
        for r in np.linspace(15, 74.5, 5):
            circ = patches.Circle((c, c), r, fill=False, edgecolor="white", lw=0.45, ls="--", alpha=0.65)
            ax.add_patch(circ)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name, fontsize=6.6, pad=2.5)
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)
            sp.set_color("#444444")
    fig.text(0.16, 0.94, "(a) MiraBest morphology & rings", ha="center", va="center", fontsize=7.8, fontweight="bold")

    # --- Panel (b): Stage-wise exact-D4 relative equivariance error ---
    ax_b = fig.add_subplot(gs[1])
    df_a = pd.read_csv(os.path.join(RES_DIR, "final_2a_layer_audit.csv"))
    df_n4 = pd.read_csv(os.path.join(RES_DIR, "p1_2a_equal_n4_audit.csv"))
    stages = ["after_conv1_mean", "after_pool1_mean", "after_conv2_mean", "after_pool2_mean", "after_gpool_mean"]
    x = np.arange(5)
    xlabels = ["Conv1", "Pool1", "Conv2", "Pool2", "GPool"]

    r151 = df_a[(df_a["group"] == "D4") & (df_a["config"] == "151x151_s2_SP")][stages].values[0]
    r150 = df_a[(df_a["group"] == "D4") & (df_a["config"] == "150x150_s2")][stages].values[0]
    rs1  = df_n4[(df_n4["arch_group"] == "D4") & (df_n4["config"] == "151x151_s1_parity_ctrl")][stages].values[0]

    ax_b.plot(x, r151, "-o", color=C_FLAT, ms=3.5, label=r"$151^2$ (pad, $s=2$)")
    ax_b.plot(x, r150, "-s", color=C_RAD, ms=3.3, label=r"$150^2$ (native, $s=2$)")
    ax_b.plot(x, rs1,  "--^", color=C_CRAD, ms=3.2, lw=1.1, label=r"$151^2$ ($s=1$ ctrl)")

    ax_b.set_yscale("log")
    ax_b.set_ylim(3e-8, 2.0)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(xlabels)
    ax_b.set_ylabel(r"Exact-$D_4$ rel. error", labelpad=2)
    ax_b.set_title("(b) Stage-wise parity audit", fontsize=7.8, fontweight="bold", pad=5)
    ax_b.grid(True, which="major", ls=":", lw=0.4, alpha=0.5)
    ax_b.annotate(r"$2.34\times 10^6\times$", xy=(1, r151[1]), xytext=(1.45, 0.012),
                  arrowprops=dict(arrowstyle="->", color=C_FLAT, lw=0.7),
                  fontsize=6.5, fontweight="bold", color=C_FLAT)
    ax_b.legend(loc="center right", bbox_to_anchor=(1.0, 0.44), frameon=True, framealpha=0.92, edgecolor="#cccccc",
                handlelength=1.6, borderpad=0.3, labelspacing=0.2)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # --- Panel (c): Visual comparison of K=6 invariant pooling masks on 36x36 ---
    gs_c = gs[2].subgridspec(1, 3, wspace=0.06)
    S = 36
    c = (S - 1) / 2.0
    yy, xx = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
    # 1) Fixed Radial K=6
    rr = np.sqrt((yy - c) ** 2 + (xx - c) ** 2)
    edges = np.linspace(0.0, c + 1e-4, 6)
    rad_map = np.zeros((S, S), dtype=int)
    for i in range(5):
        m = (rr >= edges[i]) & (rr <= edges[i + 1]) if i == 0 else (rr > edges[i]) & (rr <= edges[i + 1])
        rad_map[m] = i
    rad_map[rr > edges[-1]] = 5
    # 2) OrbitPerm K=6
    op = OrbitPermPool2d(36, 6)
    orb_w = op.orbit_weights.numpy().reshape(6, 36, 36)
    orb_map = np.argmax(orb_w, axis=0)
    # 3) CentroidRadial shifted by (+3, +3) on 36x36 (equivalent to 12px on 150x150)
    cy, cx = c + 3.0, c + 3.0
    rr_s = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    centers = np.linspace(0.0, c * 1.15, 6)
    crad_map = np.argmin(np.abs(rr_s[:, :, None] - centers[None, None, :]), axis=-1)

    cmap = plt.get_cmap("viridis", 6)
    for idx_m, (mp, ttl) in enumerate([(rad_map, "Radial"), (orb_map, "OrbitPerm"), (crad_map, "CentroidRad")]):
        ax = fig.add_subplot(gs_c[idx_m])
        ax.imshow(mp, cmap=cmap, vmin=0, vmax=5, origin="lower", interpolation="nearest")
        if idx_m == 2:
            ax.plot(cx, cy, "+", color="white", ms=4.5, mew=1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(ttl, fontsize=6.4, pad=2.5)
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)
            sp.set_color("#444444")
    fig.text(0.83, 0.94, r"(c) $K{=}6$ exact-$D_4$ masks ($36^2$)", ha="center", va="center", fontsize=7.8, fontweight="bold")

    out_pdf = os.path.join(FIG_DIR, "fig1_mechanism_and_parity.pdf")
    out_png = os.path.join(FIG_DIR, "fig1_mechanism_and_parity.png")
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print("Saved:", out_pdf)


def make_fig2():
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.22), gridspec_kw={"width_ratios": [1.15, 1.25, 1.05], "wspace": 0.34})
    fig.subplots_adjust(left=0.08, right=0.985, top=0.86, bottom=0.20)

    df_w1 = pd.concat([
        pd.read_csv(os.path.join(RES_DIR, "w1_long_e2e_predictions.csv")),
        pd.read_csv(os.path.join(RES_DIR, "w1_fixed_gauss_predictions.csv")),
    ], ignore_index=True)
    df_sh = pd.concat([
        pd.read_csv(os.path.join(RES_DIR, "w3_offcenter_shift_predictions.csv")),
        pd.read_csv(os.path.join(RES_DIR, "w3_fixed_gauss_shift_predictions.csv")),
    ], ignore_index=True)
    df_2b = pd.concat([
        pd.read_csv(os.path.join(RES_DIR, "final_2b_galaxy_predictions.csv")),
        pd.read_csv(os.path.join(RES_DIR, "p1_2b_orbitperm_predictions.csv")),
    ], ignore_index=True)
    df_2c = pd.concat([
        pd.read_csv(os.path.join(RES_DIR, "final_2c_crossed_galaxy_predictions.csv")),
        pd.read_csv(os.path.join(RES_DIR, "p1_2c_orbitperm_predictions.csv")),
    ], ignore_index=True)

    # --- Panel (a): Long-budget Pareto (Accuracy vs 32-view PIL Flip Rate) ---
    ax = axes[0]
    specs = [
        ("D4_Flatten",          "Flatten\n(12.5% $D_4$)", C_FLAT, "o", (-34, -22)),
        ("D4_GAP",              "GAP",                    C_GAP,  "s", (5, -3)),
        ("D4_OrbitPerm_K6",     "OrbitPerm",              C_ORB,  "D", (5, 2)),
        ("D4_FixedGaussRad_K6", "FixedGauss",             C_G6,   "v", (-4, 16)),
        ("D4_Radial_K6",        "Radial",                 C_RAD,  "^", (5, -2)),
        ("D4_CentroidRad_K6",   "CentroidRad",            C_CRAD, "P", (5, -8)),
    ]
    for mn, lbl, col, mk, offset in specs:
        g = df_w1[df_w1["model"] == mn]
        acc = g["correct"].mean() * 100.0
        pil = g["d16_flipped"].mean() * 100.0
        ax.scatter(pil, acc, color=col, marker=mk, s=34, zorder=4, edgecolors="white", linewidths=0.4)
        ax.annotate(lbl, xy=(pil, acc), xytext=offset, textcoords="offset points",
                    fontsize=6.0, color=col, fontweight="bold" if mn in ("D4_CentroidRad_K6", "D4_Radial_K6", "D4_OrbitPerm_K6") else "normal")
    # Also mark Flatten Worst-Case D4 accuracy!
    gf = df_w1[df_w1["model"] == "D4_Flatten"]
    d4_cols = [f"d4_m{k}" for k in range(8)]
    wc_d4 = (((gf[d4_cols].values > 0.0) == gf["label"].values[:, None]).all(axis=1)).mean() * 100.0
    pil_f = gf["d16_flipped"].mean() * 100.0
    acc_f = gf["correct"].mean() * 100.0
    ax.scatter(pil_f, wc_d4, color=C_FLAT, marker="o", facecolors="none", s=30, zorder=3, linewidths=0.9)
    ax.annotate("", xy=(pil_f, wc_d4 + 0.35), xytext=(pil_f, acc_f - 0.35),
                arrowprops=dict(arrowstyle="->", color=C_FLAT, ls="--", lw=0.7))
    ax.text(pil_f - 0.8, wc_d4 - 1.1, "WC-$D_4$\n(84.4%)", fontsize=5.6, color=C_FLAT, ha="right")

    ax.set_xlim(3.2, 21.5)
    ax.set_ylim(82.5, 94.2)
    ax.set_xlabel("32-view PIL flip rate (%)")
    ax.set_ylabel("5-fold CV accuracy (%)")
    ax.set_title("(a) Accuracy vs. stability", fontsize=7.8, fontweight="bold", pad=5)
    ax.grid(True, ls=":", lw=0.4, alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Panel (b): Off-center shift stress test (0..12 px) ---
    ax = axes[1]
    deltas = [0, 2, 4, 8, 12]
    curve_specs = [
        ("D4_CentroidRad_K6",   "CentroidRad", C_CRAD, "-P",  1.7, 6),
        ("D4_GAP",              "GAP",         C_GAP,  "--s", 1.15, 3),
        ("D4_FixedGaussRad_K6", "FixedGauss",  C_G6,   "-v",  1.25, 5),
        ("D4_Radial_K6",        "Radial",      C_RAD,  "-^",  1.2, 4),
        ("D4_OrbitPerm_K6",     "OrbitPerm",   C_ORB,  "-D",  1.15, 3),
        ("D4_Flatten",          "Flatten",     C_FLAT, "-o",  1.15, 3),
    ]
    for mn, lbl, col, fmt, lw, z in curve_specs:
        sub = df_sh[df_sh["model"] == mn]
        ys = [sub[sub["delta_px"] == d]["correct"].mean() * 100.0 for d in deltas]
        ax.plot(deltas, ys, fmt, color=col, lw=lw, ms=3.4, label=lbl, zorder=z)

    ax.set_xticks(deltas)
    ax.set_xlim(-0.5, 12.6)
    ax.set_ylim(54.5, 95)
    ax.set_xlabel(r"Off-center shift $\Delta$ (px)")
    ax.set_ylabel("Mean accuracy (%)")
    ax.set_title("(b) Off-center shift stress", fontsize=7.8, fontweight="bold", pad=5)
    ax.grid(True, ls=":", lw=0.4, alpha=0.5)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, edgecolor="#cccccc",
              ncol=2, columnspacing=0.6, handlelength=1.4, borderpad=0.25, labelspacing=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Panel (c): Optimization budget effect ---
    ax = axes[2]
    # Compare Short E2E (~300 steps), Long E2E (~1,080 steps), Frozen Flatten Trunk (~3.4k steps)
    regimes = ["E2E\n300", "E2E\n1.1k", "Froz.\n3.4k"]
    xr = np.arange(3)
    # Collect accuracies
    def get_2b(m): return df_2b[df_2b["model"] == m]["correct"].mean() * 100.0
    def get_w1(m): return df_w1[df_w1["model"] == m]["correct"].mean() * 100.0
    def get_2c(m):
        sub = df_2c[(df_2c["trunk_source"] == "flatten_trained_trunk") & (df_2c["model"] == m)]
        return sub["correct"].mean() * 100.0

    # Check exact 2c model names
    m_map_2c = {
        "D4_Flatten": "Frozen_flatten",
        "D4_GAP": "Frozen_gap",
        "D4_OrbitPerm_K6": "Frozen_orbitperm",
        "D4_Radial_K6": "Frozen_radial",
    }
    for mn, lbl, col, mk in [
        ("D4_Flatten",      "Flatten",   C_FLAT, "o"),
        ("D4_OrbitPerm_K6", "OrbitPerm", C_ORB,  "D"),
        ("D4_Radial_K6",    "Radial",    C_RAD,  "^"),
        ("D4_GAP",          "GAP",       C_GAP,  "s"),
    ]:
        ys = [get_2b(mn), get_w1(mn), get_2c(m_map_2c[mn])]
        ax.plot(xr, ys, f"-{mk}", color=col, ms=3.5, lw=1.3, label=lbl)

    ax.set_xticks(xr)
    ax.set_xticklabels(regimes)
    ax.set_xlim(-0.25, 2.25)
    ax.set_ylim(79, 93.8)
    ax.set_xlabel("Update budget")
    ax.set_ylabel("5-fold CV accuracy (%)")
    ax.set_title("(c) Budget sensitivity", fontsize=7.8, fontweight="bold", pad=5)
    ax.grid(True, ls=":", lw=0.4, alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out_pdf = os.path.join(FIG_DIR, "fig2_pareto_and_shifts.pdf")
    out_png = os.path.join(FIG_DIR, "fig2_pareto_and_shifts.png")
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print("Saved:", out_pdf)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
