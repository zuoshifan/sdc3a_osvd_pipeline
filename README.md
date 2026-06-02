# O-SVD Pipeline for 21cm Foreground Subtraction

This repository contains the pipeline source code for the paper **"Foreground Subtraction with a Tensor-Based Oriented Singular Value Decomposition Method for HI Experiments"**. The O-SVD (Oriented Singular Value Decomposition) method is a tensor-based framework for foreground mitigation in 21cm intensity mapping experiments.

## Overview

21cm intensity mapping is a powerful probe of the large-scale structure of the Universe, but its efficacy is severely limited by astrophysical foregrounds that are orders of magnitude brighter than the cosmological signal. Traditional mitigation strategies often necessitate flattening multidimensional data cubes into two-dimensional matrices, potentially compromising intrinsic spatial-spectral correlations.

The O-SVD method performs decomposition directly on the multilinear manifold, preserving the underlying physical topology and leveraging the distinct coherence properties of astrophysical foregrounds across different dimensions.

## Features

- **Oriented Singular Value Decomposition (O-SVD)**: A tensor-based decomposition method for foreground subtraction
- **PCA-based Foreground Subtraction**: Traditional matrix-based method for comparison
- **Parallel Implementation**: Multiprocessing support for accelerated computation
- **Power Spectrum Estimation**: Tools for computing 2D cylindrical power spectra
- **Visualization Tools**: Scripts for visualizing data cubes and singular value spectra

## Installation

### Prerequisites

- Python 3.8+
- NumPy
- SciPy
- Astropy
- radio-beam

### Install Dependencies

```bash
pip install numpy scipy astropy radio-beam
```

## Project Structure

```
sdc3a_osvd_pipeline/
├── osvd_sub.py              # O-SVD implementation (single-process)
├── osvd_sub_multiprocessing.py  # O-SVD implementation (multi-process)
├── pca_sub.py               # PCA foreground subtraction
├── power_spectrum.py        # Power spectrum estimation tools
├── pipe_osvd.py             # Main pipeline for O-SVD processing
├── pipe_pca.py              # Main pipeline for PCA processing
├── plot_*.py                # Visualization scripts
├── bins_frequency.txt       # Frequency bin definitions
├── bins_kper.txt            # Perpendicular k-bin definitions
├── bins_kpar.txt            # Parallel k-bin definitions
├── sdc3a_data/              # Data directory
│   ├── data_release_v2/     # SDC3a data release
│   └── Truth_revealed/      # Ground truth data
└── LICENSE.txt              # License file
```

## Usage

### Running the O-SVD Pipeline

```bash
python pipe_osvd.py
```

### Running the PCA Pipeline

```bash
python pipe_pca.py
```

### Using O-SVD Directly

```python
from osvd_sub import osvd

# Load your data cube (nfreq, nra, ndec)
data = ...  # shape: (nfreq, nra, ndec)

# Apply O-SVD foreground subtraction
# nmode: number of dominant modes to remove
residual = osvd(data, nmode=17652)
```

### Using PCA Directly

```python
from pca_sub import pca

# Load your data cube (nfreq, nra, ndec)
data = ...  # shape: (nfreq, nra, ndec)

# Apply PCA foreground subtraction
residual = pca(data, nmode=30)
```

## Methods

### O-SVD (Oriented Singular Value Decomposition)

The O-SVD method decomposes a third-order tensor $\mathcal{A} \in \mathbb{C}^{I_1 \times I_2 \times I_3}$ as:

$$\mathcal{A} = (\mathcal{U} *_3 \mathcal{S} *_3 \mathcal{V}) \times_3 \mathbf{U}^{(3)}$$

where:
- $\mathcal{U}, \mathcal{S}, \mathcal{V}$ are third-order tensors
- $\mathbf{U}^{(3)}$ is a unitary matrix from mode-3 SVD
- $_*3$ denotes the three-mode tensor-tensor product
- $\times_3$ denotes the mode-3 tensor-matrix product

### PCA (Principal Component Analysis)

PCA performs eigendecomposition on the covariance matrix of the flattened data matrix, removing dominant components associated with foreground emission.

## Data

This pipeline was developed for the SKA Science Data Challenge 3a (SDC3a) dataset. The data should be placed in the `sdc3a_data/` directory.

### Data Format

- Input: FITS image cubes in Jy/beam units
- Output: Power spectrum data files

## License

This project is licensed under the MIT License - see the [LICENSE.txt](LICENSE.txt) file for details.

## References

If you use this code in your research, please cite our paper:

Zuo, S., Chen, X., & Mao, Y. (2026). Foreground Subtraction with a Tensor-Based Oriented Singular Value Decomposition Method for HI Experiments.

### Additional References

- Zeng, C., & Ng, M. K. 2020, Numerical Linear Algebra with Applications, 27, e2290, Decompositions of third-order tensors: HOSVD, T-SVD, and Beyond

## Acknowledgments

This work was supported by the National Natural Science Foundation of China and National SKA Program of China.

The power spectrum estimation code is adapted from [tools21cm](https://github.com/sambit-giri/tools21cm).
