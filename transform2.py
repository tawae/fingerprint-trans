# COORDINATION TRANSFORM FUNCTION
#
# Usage:  Tnew = transform2(T, alpha)
#
# Argument:   T     - Transformed Minutiae
#             alpha - Rotation angle
#
# Returns:    Tnew  - T with new coordinations

# Vahid. K. Alilou
# Department of Computer Engineering
# The University of Semnan
# July 2013

import numpy as np


def transform2(T, alpha):
    """
    Apply rotation transformation to transformed minutiae.
    
    Arguments:
        T     - Transformed Minutiae (N x 4 matrix)
        alpha - Rotation angle in radians
        
    Returns:
        Tnew - T with new coordinates after rotation
    """
    T = np.asarray(T)
    Count = T.shape[0]
    Tnew = np.zeros((Count, 4))
    
    # Transformation Matrix
    R = np.array([
        [np.cos(alpha), np.sin(alpha), 0, 0],
        [-np.sin(alpha), np.cos(alpha), 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])
    
    for i in range(Count):
        B = T[i, :] - np.array([0, 0, alpha, 0])
        Tnew[i, :] = R @ B
    
    return Tnew
