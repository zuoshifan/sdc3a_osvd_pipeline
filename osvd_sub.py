"""
Oriented Singular Value Decomposition (O-SVD) for 21cm Foreground Subtraction.

This module implements the O-SVD algorithm for foreground mitigation in 
21cm intensity mapping experiments. O-SVD is a tensor-based decomposition 
method that preserves the spatial-spectral correlations in the data cube.

References:
    Zeng, C., & Ng, M. K. 2020, Numerical Linear Algebra with Applications, 27,
    e2290, Decompositions of third-order tensors: HOSVD, T-SVD, and Beyond
    Zuo, S., Chen, X., & Mao, Y. (2026). Foreground Subtraction with a 
    Tensor-Based Oriented Singular Value Decomposition Method for HI Experiments.
"""

import numpy as np
from scipy import linalg as la


def osvd_decomp(A):
    """
    Perform Oriented Singular Value Decomposition (O-SVD) on a third-order tensor.

    O-SVD decomposes a tensor into a hierarchical multilinear structure by 
    first performing SVD on the mode-3 unfolding, then further decomposing
    each resulting spatial mode.

    Parameters:
        A (numpy.ndarray): Input tensor of shape (nx, ny, nz), where:
            - nx, ny: spatial dimensions
            - nz: spectral dimension (oriented axis)

    Returns:
        tuple: A tuple containing:
            - Ut (numpy.ndarray): Unitary tensor of shape (nx, nx, ns)
            - St (numpy.ndarray): Core tensor with singular values, shape (nx, ny, ns)
            - Vt (numpy.ndarray): Unitary tensor of shape (ny, ny, ns)
            - U3 (numpy.ndarray): Unitary matrix from mode-3 SVD, shape (nz, ns)

    Notes:
        The O-SVD decomposition follows the formula:
        A = (Ut *3 St *3 Vt) x3 U3
        
        where *3 denotes the three-mode tensor-tensor product,
        and x3 denotes the mode-3 tensor-matrix product.
    """
    nx, ny, nz = A.shape
    # Mode-3 unfolding: reshape to (nx*ny, nz) and transpose to (nz, nx*ny)
    A3 = A.reshape(nx*ny, nz).T
    # Stage 1: SVD on mode-3 unfolded matrix
    U3, s3, V3T = la.svd(A3, full_matrices=False)
    # U3: (nz, ns), s3: (ns, ), V3T: (ns, nx*ny)

    ns = len(s3)
    Ut = np.zeros((nx, nx, ns), dtype=A.dtype)
    St = np.zeros((nx, ny, ns), dtype=A.dtype)
    Vt = np.zeros((ny, ny, ns), dtype=A.dtype)

    # Stage 2: SVD on each reshaped spatial mode
    for i in range(ns):
        U, s, VT = la.svd(V3T[i, :].reshape(nx, ny), full_matrices=True)
        # U: (nx, nx), s: (min(nx,ny),), VT: (ny, ny)
        Ut[:, :, i] = U
        Vt[:, :, i] = VT
        # Scale spatial singular values by spectral singular values
        for j in range(len(s)):
            St[j, j, i] = s3[i] * s[j]

    return Ut, St, Vt, U3


def osvd(data, nmode=20000):
    """
    Perform foreground subtraction using the O-SVD method.

    This function applies O-SVD decomposition to the input data cube and
    removes the dominant modes that primarily contain foreground emission.

    Parameters:
        data (numpy.ndarray): Input data cube of shape (nfreq, nra, ndec), where:
            - nfreq: number of frequency channels
            - nra: number of right ascension pixels
            - ndec: number of declination pixels
        nmode (int, optional): Number of dominant modes to remove for foreground 
            subtraction. Default is 20000.

    Returns:
        numpy.ndarray: Residual data cube after foreground subtraction, 
            shape (nfreq, nra, ndec). Contains the estimated 21cm signal
            plus noise.

    Examples:
        >>> import numpy as np
        >>> # Create a mock data cube (150 freq channels, 900x900 spatial)
        >>> data = np.random.randn(150, 900, 900)
        >>> # Apply O-SVD foreground subtraction with 17652 modes
        >>> residual = osvd(data, nmode=17652)
        >>> print(residual.shape)
        (150, 900, 900)

    Notes:
        The optimal value of nmode depends on the data and can be determined
        by analyzing the singular value spectrum. For the SKA SDC3a dataset,
        a value of 17652 is recommended for the first sub-band (106-121 MHz).
    """
    # Transpose data to (nra, ndec, nfreq) for O-SVD processing
    data = data.transpose(1, 2, 0)
    nx, ny, nf = data.shape
    
    # Perform O-SVD decomposition
    U, S, V, U3 = osvd_decomp(data)

    # Determine threshold and zero out dominant modes
    s = np.sort(S, axis=None)
    th = s[-nmode]
    S[S > th] = 0.0

    # Reconstruct residual tensor
    R = np.zeros_like(data)
    for k in range(nf):
        R[:, :, k] = U[:, :, k] @ S[:, :, k] @ V[:, :, k]
    # Apply spectral basis transformation
    R = (R.reshape((nx*ny, nf)) @ U3.T).reshape((nx, ny, nf))

    # Transpose back to (nfreq, nra, ndec)
    return R.transpose(2, 0, 1)