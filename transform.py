# COORDINATION TRANSFORM FUNCTION
#
# Usage:  T = transform(M, i)
#
# Argument:   M -  Extracted Minutiae
#             i -  Index of reference minutia
#
# Returns:    T -  M with new coordinations

# Vahid. K. Alilou
# Department of Computer Engineering
# The University of Semnan
# July 2013

import numpy as np


def transform(M, i):
    """
    Transform minutiae coordinates relative to a reference minutia.
    
    Arguments:
        M - Extracted Minutiae (N x 4 matrix: x, y, type, theta)
        i - Index of reference minutia (0-based in Python)
        
    Returns:
        T - M with new coordinates
    """
    M = np.asarray(M)
    Count = M.shape[0]
    XRef = M[i, 0]
    YRef = M[i, 1]
    ThRef = M[i, 3]
    
    T = np.zeros((Count, 4))
    
    # Transformation Matrix
    R = np.array([
        [np.cos(ThRef), np.sin(ThRef), 0],
        [-np.sin(ThRef), np.cos(ThRef), 0],
        [0, 0, 1]
    ])
    
    for j in range(Count):
        B = np.array([M[j, 0] - XRef, M[j, 1] - YRef, M[j, 3] - ThRef])
        T[j, 0:3] = R @ B
        T[j, 3] = M[j, 2]  # Keep the minutia type
    
    return T
