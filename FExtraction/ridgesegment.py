# RIDGESEGMENT - Normalises fingerprint image and segments ridge region
#
# Function identifies ridge regions of a fingerprint image and returns a
# mask identifying this region. It also normalises the intensity values of
# the image so that the ridge regions have zero mean, unit standard
# deviation.
#
# This function breaks the image up into blocks of size blksze x blksze and
# evaluates the standard deviation in each region. If the standard
# deviation is above the threshold it is deemed part of the fingerprint.
#
# Peter Kovesi
# School of Computer Science & Software Engineering
# The University of Western Australia
# January 2005

import numpy as np
from scipy import ndimage
from .normalise import normalise


def ridgesegment(im, blksze, thresh):
    """
    Normalise fingerprint image and segment ridge region.
    
    Arguments:
        im     - Fingerprint image to be segmented
        blksze - Block size over which the standard deviation is determined
        thresh - Threshold of standard deviation to decide if a block is a ridge region
        
    Returns:
        normim  - Image where ridge regions are renormalised to have zero mean, unit std dev
        mask    - Mask indicating ridge-like regions (0 for non-ridge, 1 for ridge)
        maskind - Array of indices of locations within the mask
    """
    im = normalise(im, 0, 1)  # normalise to have zero mean, unit std dev
    
    rows, cols = im.shape
    
    # Calculate standard deviation in blocks
    # Equivalent to blkproc in MATLAB
    new_rows = (rows // blksze) * blksze
    new_cols = (cols // blksze) * blksze
    im_cropped = im[:new_rows, :new_cols]
    
    stddevim = np.zeros_like(im)
    
    for i in range(0, new_rows, blksze):
        for j in range(0, new_cols, blksze):
            block = im_cropped[i:i+blksze, j:j+blksze]
            std_val = np.std(block)
            stddevim[i:i+blksze, j:j+blksze] = std_val
    
    mask = (stddevim > thresh).astype(np.float64)
    maskind = np.where(mask.flatten() > 0)[0]
    
    # Renormalise image so that the *ridge regions* have zero mean, unit
    # standard deviation.
    ridge_pixels = im.flatten()[maskind]
    im = im - np.mean(ridge_pixels)
    normim = im / np.std(ridge_pixels)
    
    return normim, mask, maskind
