# DIST2 - Calculates squared distance between two sets of points.
#
# Description:
#   D = dist2(X, C) takes two matrices of vectors and calculates the
#   squared Euclidean distance between them. Both matrices must be of
#   the same column dimension. If X has M rows and N columns, and C has
#   L rows and N columns, then the result has M rows and L columns. The
#   I, Jth entry is the squared distance from the Ith row of X to the
#   Jth row of C.
#
# Copyright (c) Christopher M Bishop, Ian T Nabney (1996, 1997)

import numpy as np


def dist2(x, c):
    """
    Calculate squared Euclidean distance between two sets of points.
    
    Arguments:
        x - First set of points (ndata x dimx)
        c - Second set of points (ncentres x dimc)
        
    Returns:
        n2 - Squared distance matrix (ndata x ncentres)
    """
    x = np.asarray(x)
    c = np.asarray(c)
    
    ndata, dimx = x.shape
    ncentres, dimc = c.shape
    
    if dimx != dimc:
        raise ValueError('Data dimension does not match dimension of centres')
    
    # Compute squared distances using the formula:
    # ||x - c||^2 = ||x||^2 + ||c||^2 - 2*x*c'
    n2 = (np.ones((ncentres, 1)) @ np.sum(x**2, axis=1, keepdims=True).T).T + \
         np.ones((ndata, 1)) @ np.sum(c**2, axis=1, keepdims=True).T - \
         2 * (x @ c.T)
    
    return n2
