# NORMALISE - Normalises image values to 0-1, or to desired mean and variance
#
# Usage:
#     n = normalise(im)
#
# Offsets and rescales image so that the minimum value is 0
# and the maximum value is 1. Result is returned in n. If the image is
# colour the image is converted to HSV and the value/intensity component
# is normalised to 0-1 before being converted back to RGB.
#
#     n = normalise(im, reqmean, reqvar)
#
# Arguments:  im      - A grey-level input image.
#             reqmean - The required mean value of the image.
#             reqvar  - The required variance of the image.
#
# Offsets and rescales image so that it has mean reqmean and variance
# reqvar. Colour images cannot be normalised in this manner.

# Copyright (c) 1996-2005 Peter Kovesi
# School of Computer Science & Software Engineering
# The University of Western Australia

import numpy as np
from skimage import color


def normalise(im, reqmean=None, reqvar=None):
    """
    Normalise image values.
    
    Arguments:
        im      - Input image
        reqmean - Optional required mean value
        reqvar  - Optional required variance
        
    Returns:
        n - Normalised image
    """
    if (reqmean is None) != (reqvar is None):
        raise ValueError('No of arguments must be 1 or 3')
    
    if reqmean is None:  # Normalise 0 - 1
        if im.ndim == 3:  # Assume colour image
            hsv = color.rgb2hsv(im)
            v = hsv[:, :, 2]
            v = v - np.min(v)  # Just normalise value component
            v = v / np.max(v)
            hsv[:, :, 2] = v
            n = color.hsv2rgb(hsv)
        else:  # Assume greyscale
            im = im.astype(np.float64)
            n = im - np.min(im)
            n = n / np.max(n)
    else:  # Normalise to desired mean and variance
        if im.ndim == 3:  # colour image?
            raise ValueError('cannot normalise colour image to desired mean and variance')
        
        im = im.astype(np.float64)
        im = im - np.mean(im)
        im = im / np.std(im)  # Zero mean, unit std dev
        
        n = reqmean + im * np.sqrt(reqvar)
    
    return n
