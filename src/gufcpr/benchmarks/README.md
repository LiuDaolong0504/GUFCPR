# Benchmarks

This package collects the comparison baselines used against GUFCPR.

## Structure

- `generative/`
  - AE baseline
  - nonlinear mapping baselines: KRR, SVR, MLP
  - ordinary cGAN baseline
- `traditional/`
  - DS
  - PDS
  - CCA
  - TCA
- `fusion/`
  - AF-CNN
  - Cat-CNN
  - TB-CNN
  - CG-CNN
  - SAF-CNN
  - CAF-CNN

## Note on 1D U-Net AE

`UNetAutoEncoder1D` is restored to the same channel-width schedule as the P2PGAN generator:

- `32 -> 64 -> 128 -> 256 -> 512`

This keeps the AE baseline aligned with P2PGAN in parameter scale while still remaining non-adversarial.
