# SMOOTHEN_FREQUENCY_IMAGE
# Smoothens the frequency image through a process of diffusion
#
# Usage: new_fimg = smoothen_frequency_image(fimg, RLOW, RHIGH, diff_cycles)
#   fimg        - frequency image
#   RLOW        - lowest allowed ridge separation
#   RHIGH       - highest allowed ridge separation
#   diff_cycles - number of diffusion cycles
#
# Contact: ssc5@eng.buffalo.edu
# Reference: S. Chikkerur, C.Wu and V. Govindaraju, "Systematic approach for
#            feature extraction in Fingerprint Images", ICBA 2004

import numpy as np
from scipy.ndimage import gaussian_filter


def smoothen_frequency_image(fimg, RLOW, RHIGH, diff_cycles):
    """
    Smoothen frequency image through diffusion.
    
    Arguments:
        fimg        - Frequency image
        RLOW        - Lowest allowed ridge separation
        RHIGH       - Highest allowed ridge separation
        diff_cycles - Number of diffusion cycles
        
    Returns:
        nfimg - Filtered frequency image
    """
    valid_nbrs = 3  # uses only pixels with more than valid_nbrs for diffusion
    ht, wt = fimg.shape
    nfimg = fimg.copy()
    N = 1
    
    # Create Gaussian kernel
    h = _fspecial_gaussian(2*N + 1)
    
    cycles = 0
    invalid_cnt = np.sum((fimg < RLOW) | (fimg > RHIGH))
    
    while (invalid_cnt > 0 and cycles < diff_cycles) or cycles < diff_cycles:
        # Pad the image
        fimg_padded = np.concatenate([np.flipud(fimg[:N, :]), fimg, np.flipud(fimg[-N:, :])], axis=0)
        fimg_padded = np.concatenate([np.fliplr(fimg_padded[:, :N]), fimg_padded, np.fliplr(fimg_padded[:, -N:])], axis=1)
        
        # Perform diffusion
        for i in range(N, ht + N):
            for j in range(N, wt + N):
                blk = fimg_padded[i-N:i+N+1, j-N:j+N+1]
                msk = (blk >= RLOW) & (blk <= RHIGH)
                if np.sum(msk) >= valid_nbrs:
                    blk = blk * msk
                    nfimg[i-N, j-N] = np.sum(blk * h) / np.sum(h * msk)
                else:
                    nfimg[i-N, j-N] = -1  # invalid value
        
        # Prepare for next iteration
        fimg = nfimg.copy()
        invalid_cnt = np.sum((fimg < RLOW) | (fimg > RHIGH))
        cycles += 1
    
    return nfimg


def _fspecial_gaussian(size, sigma=None):
    """Create a Gaussian filter kernel similar to MATLAB's fspecial('gaussian')."""
    if sigma is None:
        sigma = (size - 1) / 6.0
    
    x = np.arange(-(size//2), size//2 + 1)
    x, y = np.meshgrid(x, x)
    g = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return g / np.sum(g)
