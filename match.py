# FINGERPRINT MATCHING SCORE
#
# Usage:  S = match(M1, M2, display_flag)
#
# Argument:   M1 -  First Minutiae
#             M2 -  Second Minutiae
#             display_flag
#
# Returns:    S - Similarity Measure

# Vahid. K. Alilou
# Department of Computer Engineering
# The University of Semnan
# July 2013

import numpy as np
from transform import transform
from transform2 import transform2
from score import score
from plot_data import plot_data


def match(M1, M2, display_flag=False):
    """
    Match two fingerprints and calculate similarity score.
    
    Arguments:
        M1           - First Minutiae (N1 x 4 matrix: x, y, type, theta)
        M2           - Second Minutiae (N2 x 4 matrix)
        display_flag - If True, display matching visualization
        
    Returns:
        S - Similarity Measure (0 to 1)
    """
    M1 = np.asarray(M1)
    M2 = np.asarray(M2)
    
    # Filter minutiae by type (keep only type < 5)
    M1 = M1[M1[:, 2] < 5, :]
    M2 = M2[M2[:, 2] < 5, :]
    
    count1 = M1.shape[0]
    count2 = M2.shape[0]
    
    bi = 0  # Best i
    bj = 0  # Best j
    ba = 0  # Best alpha
    S = 0   # Best Similarity Score
    
    for i in range(count1):
        T1 = transform(M1, i)
        for j in range(count2):
            if M1[i, 2] == M2[j, 2]:  # Same minutia type
                T2 = transform(M2, j)
                for a in range(-5, 6):  # Alpha range
                    T3 = transform2(T2, a * np.pi / 180)
                    sm = score(T1, T3)
                    if S < sm:
                        S = sm
                        bi = i
                        bj = j
                        ba = a
    
    if display_flag:
        import matplotlib.pyplot as plt
        
        plt.figure()
        plt.title(f'Similarity Measure : {S:.4f}')
        
        T1 = transform(M1, bi)
        T2 = transform(M2, bj)
        T3 = transform2(T2, ba * np.pi / 180)
        
        plot_data(T1, 1)
        plot_data(T3, 2)
        
        plt.show()
    
    return S
