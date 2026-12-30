# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


BalloonLib is a physics-informed neural network library for modeling 
hemodynamic response functions using the Balloon model. It embeds the Balloon haemodynamic model as a physics constraint inside a multi-headed neural network, enabling data-driven HRF estimation from fMRI BOLD signals while respecting physiological dynamics.

## [Unreleased]

### Fixed
- `__url__` in `balloonlib/__init__.py` now points to github.com/RodrigoHache/BalloonLib
- `examples/BalloonExample.ipynb` no longer tells readers to clone the separate BalloonModel repository; the simulator ships as `balloonlib.balloonmodellib`

---

## [0.1.0] - 2026-12-30

First public release.

### Added
- Core library: Balloon model equations (`balloonmodellib`), physics constraints (`physics`), layers including `FourierFeatureMapping`, `FactorizedLinear` and `SoftClamp` (`layers`), the `Multihead` model (`model`), training loop and loss (`training`), data handling (`data`), HRF descriptor metrics (HP, TTP, FWHM, TO, AUC, MU, TTU, TT0) (`metrics`), plotting (`plotting`) and Random Weight Factorization layers (`rwf_layers`)
- `MOO_Loss`: `SoftAdapt`, `ReLoBRaLo`, `InverseGradNorm` and `LRAnnealing` loss balancers
- `ar1_whitening`: `AR1Whitening` for the BOLD data term
- `balloon_analysis`: `load_loop`, `describe_hrfs`, `filter_implausible`, `goodness_of_fit`, `compare_groups`, Bayesian comparisons against ground truth and between groups, `plot_hrf_descriptors`, `plot_descriptor_comparison`, `run_analysis`
- `config`: `set_device()` and `set_dtype()` to set the device and dtype in one place
- Mass-balance physics regularisation term in the loss
- Vectorised causal temporal weighting for the ODE loss
- Sphinx docs on Read the Docs, a Quick Start notebook and example scripts
- Test suite and CI for tests (Python 3.10 to 3.12), ruff lint and docs

### Changed
- `train()` now gets the domain from the drive and no longer takes `domain=`
- `plot_balloon_fitting()` no longer takes `stimulus=`, which now comes through `data_params`
- `loss_weights` uses the key `"other"` in place of `"border"`
- The initial-condition boundary now covers the last 50 points instead of one
- The HRF "zero" threshold is now 2.5% of each signal's peak-to-trough amplitude
- Utilities respect the configured device instead of falling back to CPU
- Fewer GPU-CPU syncs in `train()` and `loss()`
- Grubb's exponent and alpha are bounded with a soft clamp

### Removed
- Unused legacy module `normaltimeballoonpin`

---

[Unreleased]: https://github.com/RodrigoHache/BalloonLib/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/RodrigoHache/BalloonLib/releases/tag/v0.1.0