"""
Principal Component Analysis (PCA) for 21cm Foreground Subtraction.

This module implements the PCA-based foreground mitigation technique commonly
used in 21cm intensity mapping experiments. PCA is a matrix-based method that
decomposes the data into orthogonal components (principal components) and
removes the dominant modes that primarily contain foreground emission.
"""

import numpy as np
from scipy import linalg as la


def pca(data, nmode=10):
    """
    Perform foreground subtraction using Principal Component Analysis (PCA).

    This function applies PCA to the input data cube by first flattening the
    spatial dimensions, computing the covariance matrix, and then removing the
    dominant principal components that contain foreground emission.

    Parameters:
        data (numpy.ndarray): Input data cube of shape (nfreq, nra, ndec), where:
            - nfreq: number of frequency channels
            - nra: number of right ascension pixels
            - ndec: number of declination pixels
        nmode (int, optional): Number of dominant principal components to remove.
            Default is 10.

    Returns:
        numpy.ndarray: Residual data cube after foreground subtraction,
            shape (nfreq, nra, ndec). Contains the estimated 21cm signal
            plus noise.

    Examples:
        >>> import numpy as np
        >>> # Create a mock data cube (150 freq channels, 900x900 spatial)
        >>> data = np.random.randn(150, 900, 900)
        >>> # Apply PCA foreground subtraction with 30 modes
        >>> residual = pca(data, nmode=30)
        >>> print(residual.shape)
        (150, 900, 900)

    Notes:
        The PCA method works by:
        1. Flattening the spatial dimensions to create a (nfreq, nra*ndec) matrix
        2. Computing the covariance matrix C = D @ D.T / (nra * ndec)
        3. Performing eigendecomposition to find principal components
        4. Reconstructing foregrounds using the top nmode components
        5. Subtracting foregrounds from original data

        The optimal value of nmode depends on the data. For typical 21cm
        experiments, values between 20-50 are commonly used.
    """
    # Get dimensions of input data
    nf, nra, ndec = data.shape
    
    # Flatten spatial dimensions: (nfreq, nra, ndec) -> (nfreq, nra*ndec)
    D = data.reshape(nf, -1)
    
    # Compute covariance matrix
    C = np.dot(D, D.T) / (nra * ndec)
    
    # Eigendecomposition of covariance matrix
    e, U = la.eigh(C)

    # Create mask to keep only top nmode components
    s = np.zeros_like(e)
    s[-nmode:] = 1.0
    
    # Reconstruct foregrounds using selected components
    F = np.dot(np.dot(U * s, U.T), D)
    F = F.reshape((nf, nra, ndec))
    
    # Subtract foregrounds to get residual (21cm signal + noise)
    R = data - F

    return R