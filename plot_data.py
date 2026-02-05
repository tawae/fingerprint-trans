# PLOT DATA
#
# Usage:  plot_data(X, y)
#
# Argument:   X -  Data Points
#             y -  Plot Style (1 for blue, 2 for red, ...)

# Vahid. K. Alilou
# Department of Computer Engineering
# The University of Semnan
# July 2013

import numpy as np
import matplotlib.pyplot as plt


def plot_data(X, y):
    """
    Plot minutiae data points with orientation vectors.
    
    Arguments:
        X - Data points (N x 4 matrix: x, y, theta, type)
        y - Plot style (1 for blue, 2 for red, etc.)
    """
    X = np.asarray(X)
    N = X.shape[0]
    r = 15  # Vector length
    
    # Color palettes
    pale = ['b+', 'r.', 'g.', 'y.', 'm.', 'c.']
    color = ['b', 'r', 'g', 'y', 'm', 'c']
    
    # Adjust index for 0-based indexing
    style_idx = (y - 1) % len(pale)
    
    for i in range(N):
        # Plot point
        plt.plot(X[i, 0], X[i, 1], pale[style_idx])
        
        # Plot orientation vector
        MyX = [X[i, 0], X[i, 0] + r * np.cos(X[i, 2])]
        MyY = [X[i, 1], X[i, 1] + r * np.sin(X[i, 2])]
        plt.plot(MyX, MyY, color[style_idx])
    
    plt.axis('equal')
