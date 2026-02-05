# RIDGEFILTER - enhances fingerprint image via oriented filters
#
# Function to enhance fingerprint image via oriented filters
#
# Peter Kovesi
# School of Computer Science & Software Engineering
# The University of Western Australia
# January 2005

import numpy as np
from scipy.ndimage import rotate


def ridgefilter(im, orient, freq, kx, ky, showfilter=False):
    """
    Enhance fingerprint image via oriented filters.
    
    Arguments:
        im         - Image to be processed
        orient     - Ridge orientation image (from ridgeorient)
        freq       - Ridge frequency image (from ridgefreq)
        kx         - Scale factor for sigma in x direction (along filter)
        ky         - Scale factor for sigma in y direction (across filter)
        showfilter - Optional flag to display the largest scale filter
        
    Returns:
        newim - The enhanced image
    """
    angleInc = 3  # Fixed angle increment between filter orientations in degrees
    
    im = im.astype(np.float64)
    rows, cols = im.shape
    newim = np.zeros((rows, cols))
    
    # Find where there is valid frequency data
    validr, validc = np.where(freq > 0)
    ind = np.ravel_multi_index((validr, validc), (rows, cols))
    
    # Round the array of frequencies to the nearest 0.01
    freq_copy = freq.copy()
    freq_copy.flat[ind] = np.round(freq_copy.flat[ind] * 100) / 100
    
    # Generate an array of the distinct frequencies present
    unfreq = np.unique(freq_copy.flat[ind])
    
    # Generate a table: given freq*100 as integer index, returns index in unfreq
    freqindex = np.ones(100, dtype=int)
    for k, uf in enumerate(unfreq):
        idx = int(round(uf * 100))
        if idx < 100:
            freqindex[idx] = k
    
    # Generate filters for these distinct frequencies and orientations
    num_orient = 180 // angleInc
    filters = {}
    sze = {}
    
    for k, uf in enumerate(unfreq):
        sigmax = (1 / uf) * kx
        sigmay = (1 / uf) * ky
        
        sze[k] = int(round(3 * max(sigmax, sigmay)))
        s = sze[k]
        x, y = np.meshgrid(np.arange(-s, s+1), np.arange(-s, s+1))
        reffilter = np.exp(-(x**2 / sigmax**2 + y**2 / sigmay**2) / 2) * np.cos(2 * np.pi * uf * x)
        
        # Generate rotated versions of the filter
        for o in range(num_orient):
            angle = -(o * angleInc + 90)
            filters[(k, o)] = rotate(reffilter, angle, reshape=False, order=1, mode='constant')
    
    # Find indices of matrix points greater than maxsze from the image boundary
    maxsze = sze[0] if len(sze) > 0 else 0
    finalind = np.where((validr > maxsze) & (validr < rows - maxsze) & 
                        (validc > maxsze) & (validc < cols - maxsze))[0]
    
    # Convert orientation values from radians to index value
    maxorientindex = round(180 / angleInc)
    orientindex = np.round(orient / np.pi * 180 / angleInc).astype(int)
    orientindex[orientindex < 1] = orientindex[orientindex < 1] + maxorientindex
    orientindex[orientindex > maxorientindex] = orientindex[orientindex > maxorientindex] - maxorientindex
    orientindex = orientindex - 1  # Convert to 0-based indexing
    
    # Finally do the filtering
    for k in range(len(finalind)):
        r = validr[finalind[k]]
        c = validc[finalind[k]]
        
        # Find filter corresponding to freq(r,c)
        freq_val = freq_copy[r, c]
        idx = int(round(freq_val * 100))
        if idx >= 100:
            idx = 99
        filterindex = freqindex[idx]
        
        s = sze[filterindex]
        filt = filters[(filterindex, orientindex[r, c])]
        
        # Make sure filter size matches extracted region
        region = im[r-s:r+s+1, c-s:c+s+1]
        if region.shape == filt.shape:
            newim[r, c] = np.sum(region * filt)
    
    return newim
