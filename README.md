# When Does an E(2)-Steerable CNN Guarantee Invariant Galaxy Classification?

Reproducible code, audited per-galaxy predictions, and LaTeX source for our preprint on exact $D_4$ invariance in $E(2)$-steerable radio-galaxy classifiers.

- **Project Page (GitHub Pages):** https://aleetreny.github.io/steerable-galaxy-invariance/
- **Preprint PDF (direct link):** https://aleetreny.github.io/steerable-galaxy-invariance/paper/preprint.pdf ([`paper/preprint.pdf`](paper/preprint.pdf))
- **Anonymous Submission PDF (strict 4-page main body + Refs + Appendix):** [`paper/ml4ps_paper.pdf`](paper/ml4ps_paper.pdf)
- **Deterministic `< 5s` Table Verification:** [`experiments/audit_workshop_tables.py`](experiments/audit_workshop_tables.py)
- **Tested Environment:** `Python 3.11`, `PyTorch 2.15.0`, `NumPy 1.26.4`, `e2cnn 0.2.3`, `SciPy 1.17.1`, `scikit-learn 1.9.1`

---

## Key Findings

1. **Two Places Where Exact $D_4$ Invariance Breaks:**
   - **Spatial flattening after `GroupPooling`:** Unconstrained affine layers over the remaining $36 \times 36$ grid drop the necessary and sufficient orbit-constancy guarantee $P_g^\top w_{j,c} = w_{j,c}$ (Proposition 1).
   - **Stride-2 parity mismatch:** One-pixel asymmetric padding (`150 → 151`) flips pre-decimation grid length from odd (`147`) to even (`148`) before `PointwiseMaxPoolAntialiased`, spiking exact-$D_4$ relative error by **$2.34 \times 10^6\times$** at `Pool1` (`1.07e-7 → 24.93%`). Source inspection of `escnn v1.0.11` confirms the same two-stage pooling operator.

2. **Accuracy, Worst-Case Invariance, Smooth Gaussian Rings, and Dynamic Centring ($N=833$, 5-Fold CV):**

| Model (`150×150`) | Head Params | Passes | Acc (%) | WC-$D_4$ (%) | Exact $D_4$ Flips | PIL32 Flips | Shift $\Delta=12$ px |
|---|---:|:---:|---:|---:|---:|---:|---:|
| $D_4$ Flatten | 2,498,774 | $1\times$ | 92.20 | 84.39 | 104 (12.5%) | 158 (19.0%) | 66.45% |
| $D_4$ Flatten + $D_4$-TTA | 2,498,774 | $8\times$ | 92.80 | 92.80 | **0 (0.0%)** | — | — |
| $D_4$ GAP | 12,374 | $1\times$ | 87.03 | 87.03 | **0 (0.0%)** | 64 (7.7%) | 86.88% |
| $D_4$ OrbitPerm ($K=6$) | 21,974 | $1\times$ | **91.84** | **91.84** | **0 (0.0%)** | 67 (8.0%) | 64.32% |
| $D_4$ Radial ($K=6$, hard annuli) | 21,974 | $1\times$ | 90.28 | 90.28 | **0 (0.0%)** | 45 (5.4%) | 72.21% |
| $D_4$ FixedGaussRad ($K=6$, fixed centre) | 21,974 | $1\times$ | 91.00 | 91.00 | **0 (0.0%)** | **39 (4.7%)** | 78.33% |
| **$D_4$ CentroidRad ($K=6$, dynamic centroid)** | 21,974 | $1\times$ | 89.68 | 89.68 | **0 (0.0%)** | 55 (6.6%) | **89.86%** |

- Replacing hard annuli (`Radial`) with fixed-centre smooth Gaussian rings (`FixedGaussRad`) recovers `+6.12 pp` at $\Delta=12$ px (`72.21% → 78.33%`) and achieves the lowest continuous-rotation flip rate (**4.7%**), yet still drops `-12.67 pp` under 12 px shifts.
- Anchoring those **identical** Gaussian rings to the $D_4$-equivariant activation centre of mass (`CentroidRad`) adds a pure **`+11.52 ± 2.22 pp`** dynamic-centring gain at $\Delta=12$ px, holding mean accuracy flat at **89.7–90.1%** with **0.0% exact $D_4$ flips**.

---

## Quick Verification (< 5 seconds, No Retraining Required)

```bash
pip install -r requirements.txt
python experiments/audit_workshop_tables.py
```

## Full Reproduction (with Dataset Setup)

1. Download and verify the MiraBest dataset archive (MD5 `965b5daa83b9d8622bb407d718eecb51`):

```bash
mkdir -p data/mirabest
curl -L "https://www.jb.man.ac.uk/research/MiraBest/full_dataset/MiraBest_full_batches.tar.gz" -o data/mirabest/MiraBest_full_batches.tar.gz
tar -xzf data/mirabest/MiraBest_full_batches.tar.gz -C data/mirabest
```

2. Run the training and evaluation suites:

```bash
python experiments/run_option2_final.py
python experiments/run_p1_controls.py
python experiments/run_p1_multiseed.py
python experiments/run_workshop_experiments.py --stage w1 --w1-epochs 120 --bs 64
python experiments/run_fixed_gauss_control.py
python experiments/generate_workshop_figures.py
```

## Licensing & Attribution

`experiments/MiraBest.py` is redistributed from [as595/E2CNNRadGal](https://github.com/as595/E2CNNRadGal/tree/90d104b3437f0881e718087d535479816efcb76f) under the GNU General Public License v3.0 (see [`LICENSE_MiraBest.txt`](LICENSE_MiraBest.txt)).
