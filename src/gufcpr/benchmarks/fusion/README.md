# Fusion Benchmarks

This subpackage reconstructs the fusion baselines from `04_RawRegression/fusion_base` in a reusable Python form.

## Included methods

- `AF-CNN`: attention-weighted fusion of two projected spectra
- `Cat-CNN`: direct concatenation followed by linear projection
- `TB-CNN`: two-branch MLP encoding followed by concatenation
- `CG-CNN`: cross-gating fusion
- `SAF-CNN`: self-attention fusion
- `CAF-CNN`: cross-attention fusion

## Regressor variants

For `AF`, `Cat`, `TB`, `CG`, and `SAF`, the notebooks provide two CNN heads:

- `.1`: plain convolutional head
- `.2`: strided convolutional head

The code exposes this through `strided=False` or `strided=True`.

`CAF-CNN` is only available in the strided form in the source notebooks.
