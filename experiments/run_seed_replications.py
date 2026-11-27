"""
P1 Multi-Seed Replication (2 extra independent seeds: offset=1000, 2000) for the core
mechanistic invariant-readout contrast across all 5 stratified folds (N=833/seed):
  - D4_Global6Stat (96 dims, 21,974 params — global order-invariant moments)
  - D4_OrbitPerm_K6 (96 dims, 21,974 params — 6 non-radial exact D4-orbit region means)
  - D4_Radial_K6    (96 dims, 21,974 params — 6 concentric radial ring means)
Combined with seed_offset=0 (final_2b + p1_2b_orbitperm), yields 3 full independent seeds
x 5 folds = 15 folds (2,499 galaxy evaluations per readout) under identical protocol.
"""
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from MiraBest import MBFRConfident
from run_baselines import (
    DEVICE, OUT_DIR, DNSteerableLeNetFinal,
    to_raw_01, to_norm_tensor, precompute_d16_orbits_pil, train_with_curves,
)
from run_readout_controls import DNSteerableLeNetExtended, evaluate_per_galaxy_full


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    tr_ds = MBFRConfident("data/mirabest", train=True, download=False)
    te_ds = MBFRConfident("data/mirabest", train=False, download=False)
    all_imgs = np.concatenate([tr_ds.data[:, :, :, 0], te_ds.data[:, :, :, 0]], axis=0)
    all_lbls = np.concatenate([np.array(tr_ds.targets, dtype=np.int64), np.array(te_ds.targets, dtype=np.int64)], axis=0)
    all_ids = np.arange(len(all_imgs), dtype=np.int64)

    all_01 = to_raw_01(all_imgs)
    all_norm150 = to_norm_tensor(all_01, pad_to_151=False)
    all_d16_150 = precompute_d16_orbits_pil(all_imgs, pad_to_151=False)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    specs = [
        ("D4_Global6Stat",  lambda: DNSteerableLeNetFinal(4, 150, "global6stat")),
        ("D4_OrbitPerm_K6", lambda: DNSteerableLeNetExtended(4, 150, "orbitperm", n_rings=6)),
        ("D4_Radial_K6",    lambda: DNSteerableLeNetFinal(4, 150, "radial", n_rings=6)),
    ]

    out_csv = os.path.join(OUT_DIR, "p1_multiseed_predictions.csv")
    all_recs = []

    for seed_offset in [1000, 2000]:
        print(f"\n{'='*90}\nMULTI-SEED REPLICATION: seed_offset={seed_offset}\n{'='*90}", flush=True)
        for fold, (tr_val_idx, te_idx) in enumerate(skf.split(all_imgs, all_lbls)):
            ft0 = time.time()
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=100 + fold)
            sub_tr, sub_va = next(sss.split(all_imgs[tr_val_idx], all_lbls[tr_val_idx]))
            tr_idx = tr_val_idx[sub_tr]
            va_idx = tr_val_idx[sub_va]
            seed = seed_offset + fold * 10 + 1

            line_parts = []
            for mname, ctor in specs:
                torch.manual_seed(seed)
                m = ctor().to(DEVICE)
                m, bep, _, _ = train_with_curves(
                    m, all_01[tr_idx], all_lbls[tr_idx], all_norm150[va_idx], all_lbls[va_idx],
                    epochs=60, lr=1e-3, seed=seed, pad_to_151=False
                )
                recs = evaluate_per_galaxy_full(
                    m, all_ids[te_idx], fold, mname, "end_to_end",
                    all_norm150[te_idx], all_d16_150[te_idx], all_lbls[te_idx], save_d16_margins=True
                )
                for r in recs:
                    r["seed_offset"] = seed_offset
                    r["best_epoch"] = bep
                all_recs.extend(recs)
                acc = np.mean([r["correct"] for r in recs]) * 100
                line_parts.append(f"{mname}={acc:.1f}%")

            pd.DataFrame(all_recs).to_csv(out_csv, index=False)
            print(f"  seed+{seed_offset} fold {fold+1}/5: {' | '.join(line_parts)} ({time.time()-ft0:.1f}s)", flush=True)

    df = pd.DataFrame(all_recs)
    print("\n=== MULTI-SEED SUMMARY (Offsets 1000 & 2000) ===", flush=True)
    for (so, m), g in df.groupby(["seed_offset", "model"]):
        print(f"  seed+{so:4d} | {m:18s}: {int(g['correct'].sum()):3d}/{len(g)} ({g['correct'].mean()*100:5.2f}%) "
              f"D4={int(g['d4_flipped'].sum()):2d} PIL32={int(g['d16_flipped'].sum()):3d}", flush=True)
    print(f"\nMULTI-SEED REPLICATION COMPLETED IN {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
