# FREQEST - Estimate fingerprint ridge frequency within image block
#
# Function to estimate the fingerprint ridge frequency within a small block
# of a fingerprint image. This function is used by RIDGEFREQ
#
# Peter Kovesi
# School of Computer Science & Software Engineering
# The University of Western Australia
# January 2005

import numpy as np
from scipy import ndimage
from scipy.ndimage import rotate


def freqest(im, orientim, windsze, minWaveLength, maxWaveLength):
    """
    Estimate fingerprint ridge frequency within image block.
    
    Arguments:
        im            - Image block to be processed
        orientim      - Ridge orientation image of image block
        windsze       - Window length used to identify peaks (odd integer)
        minWaveLength - Minimum ridge wavelength in pixels
        maxWaveLength - Maximum ridge wavelength in pixels
        
    Returns:
        freqim - Image block with estimated ridge spatial frequency
    """
    rows, cols = im.shape
    
    # Find mean orientation within the block
    orientim_flat = 2 * orientim.flatten()
    cosorient = np.mean(np.cos(orientim_flat))
    sinorient = np.mean(np.sin(orientim_flat))
    orient = np.arctan2(sinorient, cosorient) / 2
    
    # Rotate the image block so that the ridges are vertical
    rotim = rotate(im, orient / np.pi * 180 + 90, reshape=False, order=0, mode='nearest')
    
    # Crop the image so that the rotated image does not contain any invalid regions
    cropsze = int(np.fix(rows / np.sqrt(2)))
    offset = int(np.fix((rows - cropsze) / 2))
    rotim = rotim[offset:offset+cropsze, offset:offset+cropsze]
    
    # Sum down the columns to get a projection of the grey values down the ridges
    proj = np.sum(rotim, axis=0)
    
    # Find peaks in projected grey values by performing a greyscale dilation
    dilation = ndimage.maximum_filter1d(proj, windsze, mode='nearest')
    maxpts = (dilation == proj) & (proj > np.mean(proj))
    maxind = np.where(maxpts)[0]
    
    # Determine the spatial frequency of the ridges
    if len(maxind) < 2:
        freqim = np.zeros(im.shape)
    else:
        NoOfPeaks = len(maxind)
        waveLength = (maxind[-1] - maxind[0]) / (NoOfPeaks - 1)
        if waveLength > minWaveLength and waveLength < maxWaveLength:
            freqim = (1 / waveLength) * np.ones(im.shape)
        else:
            freqim = np.zeros(im.shape)
    
    return freqim
