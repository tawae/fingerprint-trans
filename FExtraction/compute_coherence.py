# COMPUTE_COHERENCE
# Computes the coherence image.
# Usage: cimg = compute_coherence(oimg)
#   oimg - orientation image
#   cimg - coherence image (0-low coherence, 1-high coherence)
#
# Contact: ssc5@eng.buffalo.edu
# Reference: A. Ravishankar Rao, "A taxonomy of texture description", Springer Verlag

import numpy as np


def compute_coherence(oimg):
    """
    Compute coherence image from orientation image.
    
    Arguments:
        oimg - Orientation image
        
    Returns:
        cimg - Coherence image (0-low coherence, 1-high coherence)
    """
    h, w = oimg.shape
    cimg = np.zeros((h, w))
    N = 2
    
    # Pad the image
    oimg_padded = np.concatenate([np.flipud(oimg[:N, :]), oimg, np.flipud(oimg[-N:, :])], axis=0)
    oimg_padded = np.concatenate([np.fliplr(oimg_padded[:, :N]), oimg_padded, np.fliplr(oimg_padded[:, -N:])], axis=1)
    
    # Compute coherence
    for i in range(N, h + N):
        for j in range(N, w + N):
            th = oimg_padded[i, j]
            blk = oimg_padded[i-N:i+N+1, j-N:j+N+1]
            cimg[i-N, j-N] = np.sum(np.abs(np.cos(blk - th))) / ((2*N + 1)**2)
    
    return cimg
