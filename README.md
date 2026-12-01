# When Does an E(2)-Steerable CNN Guarantee Invariant Galaxy Classification?

Code and per-galaxy predictions for an audit of rotation and reflection invariance on MiraBest.

Paper: [arXiv:2611.39898](https://arxiv.org/abs/2611.39898) ([PDF](https://arxiv.org/pdf/2611.39898)).

## Overview

We audit exact $D_4$ (quarter-turn and reflection) invariance in Scaife & Porter's public $E(2)$-steerable LeNet implementation (`as595/E2CNNRadGal`, commit `90d104b3`) on MiraBest and trace two separate sources of symmetry loss:

- Flattening the post-`GroupPooling` $36 \times 36$ feature map before the dense layer drops the affine orbit-constancy condition $P_g^\top w_{j,c} = w_{j,c}$, causing trained $D_4$ models to flip predictions on 9.8–12.5% of MiraBest galaxies under exact $D_4$ transforms.
- Padding $150 \times 150$ cutouts to $151 \times 151$ changes the pre-decimation grid size from odd (`147`) to even (`148`) before stride-2 antialiased pooling, increasing exact-$D_4$ equivariance error from $1.07 \times 10^{-7}$ to $24.9\%$ at `Pool1`. The same two-stage pooling operator is present in `escnn v1.0.11`.

We then compare parameter-matched exact-$D_4$-invariant readouts ($113.7\times$ fewer head parameters than flattening, single forward pass), full-group logit averaging ($D_4$-TTA), and an off-centre cutout shift stress test up to 12 px using a fixed-centre Gaussian control (Fixed Gaussian, `FixedGaussRad` in code) to separate smooth ring weighting from dynamic activation centring (Centred Gaussian, `CentroidRad` in code).

## Main Results (MiraBest Confident, $N=833$, 5-Fold CV)

| Model (`150×150`) | Head Params | Passes | Acc (%) | WC-$D_4$ (%) | Exact $D_4$ Flips | PIL32 Flips | Shift $\Delta=12$ px |
|---|---:|:---:|---:|---:|---:|---:|---:|
| $D_4$ Flatten | 2,498,774 | $1\times$ | 92.20 | 84.39 | 104 (12.5%) | 158 (19.0%) | 66.45% |
| $D_4$ Flatten + $D_4$-TTA | 2,498,774 | $8\times$ | 92.80 | 92.80 | 0 (0.0%) | — | — |
| $D_4$ GAP | 12,374 | $1\times$ | 87.03 | 87.03 | 0 (0.0%) | 64 (7.7%) | 86.88% |
| $D_4$ Orbit-union ($K=6$) | 21,974 | $1\times$ | 91.84 | 91.84 | 0 (0.0%) | 67 (8.0%) | 64.32% |
| $D_4$ Radial ($K=6$, hard annuli) | 21,974 | $1\times$ | 90.28 | 90.28 | 0 (0.0%) | 45 (5.4%) | 72.21% |
| $D_4$ Fixed Gaussian ($K=6$, fixed centre) | 21,974 | $1\times$ | 91.00 | 91.00 | 0 (0.0%) | 39 (4.7%) | 78.33% |
| $D_4$ Centred Gaussian ($K=6$, activation centroid) | 21,974 | $1\times$ | 89.68 | 89.68 | 0 (0.0%) | 55 (6.6%) | 89.86% |

Replacing hard annuli (Radial) with fixed-centre smooth Gaussian rings (Fixed Gaussian) recovers +6.12 pp at $\Delta=12$ px (72.21% to 78.33%) and gives the lowest 32-view continuous-rotation flip rate (4.7%), while still dropping 12.67 pp from $\Delta=0$. Anchoring those same Gaussian rings to the $D_4$-equivariant activation centre of mass (Centred Gaussian) adds +11.52 ± 2.22 pp at $\Delta=12$ px, holding mean accuracy at 89.7–90.1% with 0.0% exact $D_4$ flips.

## Reproducing the Results

Install dependencies (`Python 3.11`, `PyTorch 2.15`, `NumPy 1.26`, `e2cnn 0.2.3`):

```bash
pip install -r requirements.txt
```

To recompute the main accuracy and flip rates and the paired contrasts from the saved CSVs in `results/` without retraining:

```bash
python experiments/audit_workshop_tables.py
```

To re-run training and evaluation from scratch, download the MiraBest dataset (MD5 `965b5daa83b9d8622bb407d718eecb51`):

```bash
mkdir -p data/mirabest
curl -L "https://www.jb.man.ac.uk/research/MiraBest/full_dataset/MiraBest_full_batches.tar.gz" -o data/mirabest/MiraBest_full_batches.tar.gz
tar -xzf data/mirabest/MiraBest_full_batches.tar.gz -C data/mirabest
```

Then run:

```bash
python experiments/run_baselines.py
python experiments/run_readout_controls.py
python experiments/run_seed_replications.py
python experiments/run_workshop_experiments.py --stage long-cv --epochs 120 --bs 64
python experiments/run_fixed_gauss_control.py
python experiments/generate_workshop_figures.py
```

## Citation

```bibtex
@misc{trenyortega2026steerable,
  title         = {When Does an {E(2)}-Steerable {CNN} Guarantee Invariant Galaxy Classification?},
  author        = {Treny Ortega, Alejandro},
  year          = {2026},
  eprint        = {2611.39898},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2611.39898}
}
```

## Attribution

`experiments/MiraBest.py` is redistributed from [as595/E2CNNRadGal](https://github.com/as595/E2CNNRadGal/tree/90d104b3437f0881e718087d535479816efcb76f) under the GNU General Public License v3.0 (see [`LICENSE_MiraBest.txt`](LICENSE_MiraBest.txt)).
