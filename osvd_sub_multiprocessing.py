"""
Parallel Implementation of Oriented Singular Value Decomposition (O-SVD).

This module provides a parallelized version of the O-SVD algorithm for 
foreground mitigation in 21cm intensity mapping experiments. The parallel
implementation uses multiprocessing to accelerate the decomposition and
reconstruction steps.

References:
    Zeng, C., & Ng, M. K. 2020, Numerical Linear Algebra with Applications, 27,
    e2290, Decompositions of third-order tensors: HOSVD, T-SVD, and Beyond
    Zuo, S., Chen, X., & Mao, Y. (2026). Foreground Subtraction with a 
    Tensor-Based Oriented Singular Value Decomposition Method for HI Experiments.
"""

import numpy as np
from scipy import linalg as la
import multiprocessing


def compute_USV(i, s3_i, V3T_i):
    """
    Helper function to compute U, S, V matrices for a single spectral mode.
    
    This function is designed to be used with multiprocessing.Pool for parallel
    computation across multiple spectral modes.

    Parameters:
        i (int): Index of the spectral mode (for tracking purposes)
        s3_i (float): Singular value from mode-3 SVD for this mode
        V3T_i (numpy.ndarray): Row from V3T matrix, reshaped to (nx, ny)

    Returns:
        tuple: (Ut_i, St_i, Vt_i) where:
            - Ut_i: Unitary matrix U from SVD
            - St_i: Diagonal matrix with scaled singular values
            - Vt_i: Unitary matrix V^T from SVD
    """
    U, s, VT = la.svd(V3T_i, full_matrices=True)
    Ut_i = U
    Vt_i = VT
    St_i = np.zeros_like(V3T_i)
    for j in range(len(s)):
        St_i[j, j] = s3_i * s[j]
    return Ut_i, St_i, Vt_i


def osvd_decomp(A):
    """
    Perform parallel O-SVD decomposition on a third-order tensor.

    This function implements the two-stage O-SVD algorithm with parallel
    processing for the second stage (spatial SVD decomposition).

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
        Uses 10 worker processes by default for parallel computation.
        The O-SVD decomposition follows: A = (Ut *3 St *3 Vt) x3 U3
    """
    nx, ny, nz = A.shape
    A3 = A.reshape(nx*ny, nz).T
    U3, s3, V3T = la.svd(A3, full_matrices=False)
    # U3: (nz, ns), s3: (ns, ), V3T: (ns, nx*ny)

    ns = len(s3)
    Ut = np.zeros((nx, nx, ns), dtype=A.dtype)
    St = np.zeros((nx, ny, ns), dtype=A.dtype)
    Vt = np.zeros((ny, ny, ns), dtype=A.dtype)

    # Create a pool of worker processes (10 workers)
    with multiprocessing.Pool(10) as pool:
        # Use pool.starmap to apply compute_USV to each mode in parallel
        USV_list = pool.starmap(
            compute_USV, 
            zip(range(ns), [s3[i] for i in range(ns)], [V3T[i, :].reshape(nx, ny) for i in range(ns)])
        )

    # Assign results to the output tensors
    for i in range(ns):
        Ut[:, :, i] = USV_list[i][0]
        St[:, :, i] = USV_list[i][1]
        Vt[:, :, i] = USV_list[i][2]

    return Ut, St, Vt, U3


def compute_R(k, U_k, S_k, V_k):
    """
    Helper function to compute residual slice for a single frequency channel.
    
    This function is designed to be used with multiprocessing.Pool for parallel
    computation across multiple frequency channels.

    Parameters:
        k (int): Index of the frequency channel
        U_k (numpy.ndarray): Unitary matrix U for channel k, shape (nx, nx)
        S_k (numpy.ndarray): Core tensor slice for channel k, shape (nx, ny)
        V_k (numpy.ndarray): Unitary matrix V for channel k, shape (ny, ny)

    Returns:
        numpy.ndarray: Reconstructed slice R_k with shape (nx, ny, 1)
    """
    R_k = U_k @ S_k @ V_k
    return R_k[:, :, np.newaxis]


def osvd(data, nmode=20000):
    """
    Perform parallel foreground subtraction using the O-SVD method.

    This function applies O-SVD decomposition with parallel processing to 
    accelerate computation. It removes dominant modes containing foreground
    emission and returns the residual signal.

    Parameters:
        data (numpy.ndarray): Input data cube of shape (nfreq, nra, ndec), where:
            - nfreq: number of frequency channels
            - nra: number of right ascension pixels
            - ndec: number of declination pixels
        nmode (int, optional): Number of dominant modes to remove for foreground 
            subtraction. If nmode <= 0, automatically determines threshold by
            keeping 95% of the variance. Default is 20000.

    Returns:
        numpy.ndarray: Residual data cube after foreground subtraction, 
            shape (nfreq, nra, ndec). Contains the estimated 21cm signal
            plus noise.

    Examples:
        >>> import numpy as np
        >>> # Create a mock data cube (150 freq channels, 900x900 spatial)
        >>> data = np.random.randn(150, 900, 900)
        >>> # Apply O-SVD foreground subtraction with automatic threshold
        >>> residual = osvd(data, nmode=-1)  # Uses 95% variance threshold
        >>> print(residual.shape)
        (150, 900, 900)

    Notes:
        - Uses 10 worker processes for parallel computation.
        - The optimal nmode depends on the data. For SKA SDC3a first sub-band,
          nmode=17652 is recommended.
        - If nmode <= 0, the threshold is determined by keeping 95% of the
          total variance in the singular values.
    """
    # Transpose data to (nra, ndec, nfreq) for O-SVD processing
    data = data.transpose(1, 2, 0)
    nx, ny, nf = data.shape
    
    # Perform parallel O-SVD decomposition
    U, S, V, U3 = osvd_decomp(data)

    # Determine threshold
    s = np.sort(S, axis=None)
    if nmode > 0:
        th = s[-nmode]
    else:
        # Automatically find threshold that retains 95% of variance
        ss = np.sum(s)
        cs = np.cumsum(s[::-1])
        ind = np.where(cs / ss > 0.95)[0][0]
        print(f'95% variance threshold index: {ind}')
        th = s[-ind]
    
    # Zero out dominant modes
    S[S > th] = 0.0

    # Reconstruct residual in parallel
    with multiprocessing.Pool(10) as pool:
        R_list = pool.starmap(
            compute_R, 
            zip(range(nf), [U[:, :, k] for k in range(nf)], 
                          [S[:, :, k] for k in range(nf)], 
                          [V[:, :, k] for k in range(nf)])
        )

    # Concatenate results and apply spectral basis transformation
    R = np.concatenate(R_list, axis=2)
    R = (R.reshape((nx*ny, nf)) @ U3.T).reshape((nx, ny, nf))

    # Transpose back to (nfreq, nra, ndec)
    return R.transpose(2, 0, 1)