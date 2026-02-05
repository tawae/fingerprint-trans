# SMOOTHEN_ORIENTATION_IMAGE
# Smoothens the orientation image through vectorial gaussian filtering
#
# Usage: new_oimg = smoothen_orientation_image(oimg)
#   oimg     - orientation image
#   new_oimg - filtered orientation image
#
# Contact: ssc5@eng.buffalo.edu
# Reference: M. Kaas and A. Witkin, "Analyzing oriented patterns", CVGIP 37(4), 1987

import numpy as np
from scipy.ndimage import gaussian_filter


def smoothen_orientation_image(oimg):
    """
    Smoothen orientation image through vectorial gaussian filtering.
    
    Arguments:
        oimg - Orientation image
        
    Returns:
        noimg - Filtered orientation image
    """
    # Smoothen the image
    gx = np.cos(2 * oimg)
    gy = np.sin(2 * oimg)
    
    # Gaussian filter with sigma corresponding to 5x5 kernel
    gfx = gaussian_filter(gx, sigma=1.0, mode='reflect')
    gfy = gaussian_filter(gy, sigma=1.0, mode='reflect')
    
    noimg = np.arctan2(gfy, gfx)
    noimg[noimg < 0] = noimg[noimg < 0] + 2 * np.pi
    noimg = 0.5 * noimg
    
    return noimg
