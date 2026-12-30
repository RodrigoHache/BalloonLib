# BalloonLib

[![Documentation](https://img.shields.io/badge/docs-readthedocs-blue)](https://balloonlib.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![DOI](https://zenodo.org/badge/github/1220404158.svg)](https://doi.org/10.5281/zenodo.25806454)

A Python library for **Hemodynamic Response Function (HRF) reconstruction**
through the Balloon Model (Buxton 1998; Stephan 2007) using
**Physics-Informed Neural Networks (PINNs)**.

## Overview

BalloonLib embeds the Balloon haemodynamic model as a physics constraint
inside a multi-headed neural network, enabling data-driven HRF estimation
from fMRI BOLD signals while respecting physiological dynamics.

**Pipeline** (adapted from Maith et al. 2022):

![Pipeline](Img/PipelineMaith2022.png)

### Key Features

- **Multi-head PINN architecture** with Fourier feature mapping and
  Random Weight Factorisation (RWF)
- **Adaptive loss balancing** (Bischof & Kraus 2021) for stable
  multi-objective training
- **Causal temporal weighting** for sequential ODE learning
- **HRF descriptor extraction** (HP, TTP, FWHM, TO, AUC, MU, TTU, TT0)
- Supports both single-trial and block-design fMRI paradigms

## Installation

```bash
# Clone the repository
git clone https://github.com/RodrigoHache/BalloonLib.git
cd BalloonLib

# Install in development mode
pip install -e .

# With development tools (testing, linting)
pip install -e ".[dev]"

# With documentation tools
pip install -e ".[docs]"
```

## Quick Start

```python
import torch
import torch.nn as nn
from balloonlib.model import Multihead
from balloonlib.training import loss, train

# Build the PINN model (time-only input; see the docs for every option)
model = Multihead(
    random_weightsMatrix=True,
    act=nn.Softmax(dim=1),
    dtype=torch.float32,
)
model.init_nn_params()

# Train (balloon_params and data_params as in examples/QuickStart.ipynb)
optimizer = torch.optim.Adam(model.parameters(), lr=4e-3)
loss_trace = train(
    model=model,
    optimizer=optimizer,
    lossfn=loss,
    num_iter=5000,
    Balloon_params=balloon_params,
    data_params=data_params,
    loss_weights={"ode": [0.6], "bold": [0.4], "ic": [1.0], "other": [1.0]},
)
```

For complete working examples, see the notebooks in [`examples/`](examples/).

## Documentation

The full API reference is available at
[balloonlib.readthedocs.io](https://balloonlib.readthedocs.io).

To build the docs locally:

```bash
pip install -e ".[docs]"
cd docs && make html
```

## Project Structure

```
balloonlib/
├── balloonpinnlib.py    # Core PINN model, loss, and training loop
├── balloonmodellib.py   # Balloon model physiological equations
├── plotting.py          # Visualisation utilities
└── rwf_layers.py        # Random Weight Factorisation layers
```

## Citation

If you use BalloonLib in your research, please cite:

```bibtex
@software{balloonlib2026,
  author  = {Avaria, Rodrigo H.},
  title   = {BalloonLib: HRF Reconstruction via Physics-Informed Neural Networks},
  year    = {2026},
  url     = {https://github.com/RodrigoHache/BalloonLib},
  doi     = {10.5281/zenodo.25806455}
}
```

## License

MIT — see [LICENSE](LICENSE) for details.
