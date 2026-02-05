# TRANSFORMED MINUTIAE MATCHING SCORE
#
# Usage:  sm = score(T1, T2)
#
# Argument:   T1 -  First  Transformed Minutiae
#             T2 -  Second Transformed Minutiae
#
# Returns:    sm - Similarity Measure

# Vahid. K. Alilou
# Department of Computer Engineering
# The University of Semnan
# July 2013

import numpy as np


def score(T1, T2):
    """
    Calculate matching score between two sets of transformed minutiae.
    
    Arguments:
        T1 - First Transformed Minutiae (N1 x 4 matrix)
        T2 - Second Transformed Minutiae (N2 x 4 matrix)
        
    Returns:
        sm - Similarity Measure (0 to 1)
    """
    T1 = np.asarray(T1)
    T2 = np.asarray(T2)
    
    Count1 = T1.shape[0]
    Count2 = T2.shape[0]
    n = 0
    
    T = 15   # Threshold for distance
    TT = 14  # Threshold for theta (degrees)
    
    for i in range(Count1):
        Found = False
        j = 0
        while not Found and j < Count2:
            dx = T1[i, 0] - T2[j, 0]
            dy = T1[i, 1] - T2[j, 1]
            d = np.sqrt(dx**2 + dy**2)  # Euclidean Distance between T1(i) & T2(j)
            
            if d < T:
                DTheta = abs(T1[i, 2] - T2[j, 2]) * 180 / np.pi
                DTheta = min(DTheta, 360 - DTheta)
                if DTheta < TT:
                    n += 1  # Increase Score
                    Found = True
            j += 1
    
    # Similarity Index
    sm = np.sqrt(n**2 / (Count1 * Count2)) if Count1 > 0 and Count2 > 0 else 0
    
    return sm
