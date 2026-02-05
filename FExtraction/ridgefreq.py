# RIDGEFREQ - Calculates a ridge frequency image
#
# Function to estimate the fingerprint ridge frequency across a
# fingerprint image. This is done by considering blocks of the image and
# determining a ridgecount within each block by a call to FREQEST.
#
# Peter Kovesi
# School of Computer Science & Software Engineering
# The University of Western Australia
# January 2005

import numpy as np
from .freqest import freqest


def ridgefreq(im, mask, orient, blksze, windsze, minWaveLength, maxWaveLength):
    """
    Calculate ridge frequency image.
    
    Arguments:
        im            - Image to be processed
        mask          - Mask defining ridge regions (from ridgesegment)
        orient        - Ridge orientation image (from ridgeorient)
        blksze        - Size of image block to use (e.g., 32)
        windsze       - Window length used to identify peaks (odd integer, e.g., 3 or 5)
        minWaveLength - Minimum ridge wavelength in pixels
        maxWaveLength - Maximum ridge wavelength in pixels
        
    Returns:
        freq       - Image with estimated ridge spatial frequency per block
        medianfreq - Median frequency value over all valid regions
    """
    rows, cols = im.shape
    freq = np.zeros(im.shape)
    
    for r in range(0, rows - blksze, blksze):
        for c in range(0, cols - blksze, blksze):
            blkim = im[r:r+blksze, c:c+blksze]
            blkor = orient[r:r+blksze, c:c+blksze]
            
            freq[r:r+blksze, c:c+blksze] = freqest(blkim, blkor, windsze, 
                                                    minWaveLength, maxWaveLength)
    
    # Mask out frequencies calculated for non ridge regions
    freq = freq * mask
    
    # Find median frequency over all the valid regions of the image
    valid_freq = freq[freq > 0]
    if len(valid_freq) > 0:
        medianfreq = np.median(valid_freq)
    else:
        medianfreq = 0
    
    return freq, medianfreq
