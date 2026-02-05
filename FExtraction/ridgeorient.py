# RIDGEORIENT - Estimates the local orientation of ridges in a fingerprint
#
# Usage:  orientim, reliability = ridgeorient(im, gradientsigma, blocksigma, orientsmoothsigma)
#
# Arguments:  im                - A normalised input image.
#             gradientsigma     - Sigma of the derivative of Gaussian
#             blocksigma        - Sigma of the Gaussian weighting
#             orientsmoothsigma - Sigma of the Gaussian used to smooth
#
# Returns:    orientim          - The orientation image in radians.
#             reliability       - Measure of the reliability of the orientation measure.
#
# Original version by Raymond Thai, May 2003
# Reworked by Peter Kovesi, January 2005

import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter


def ridgeorient(im, gradientsigma, blocksigma, orientsmoothsigma):
    """
    Estimate local ridge orientation in a fingerprint image.
    
    Arguments:
        im                - A normalised input image
        gradientsigma     - Sigma of the derivative of Gaussian used to compute gradients
        blocksigma        - Sigma of the Gaussian weighting used to sum gradient moments
        orientsmoothsigma - Sigma of the Gaussian used to smooth the orientation field
        
    Returns:
        orientim    - The orientation image in radians
        reliability - Measure of reliability (0 to 1)
    """
    rows, cols = im.shape
    
    # Calculate image gradients
    sze = int(np.fix(6 * gradientsigma))
    if sze % 2 == 0:
        sze = sze + 1
    
    # Create Gaussian filter and its gradient
    x = np.arange(-(sze//2), sze//2 + 1)
    gauss = np.exp(-x**2 / (2 * gradientsigma**2))
    gauss = gauss / np.sum(gauss)
    
    # Gradient of Gaussian
    dgauss = -x * gauss / (gradientsigma**2)
    
    # Gradient of the image
    Gx = ndimage.convolve1d(im, dgauss, axis=1, mode='nearest')
    Gx = ndimage.convolve1d(Gx, gauss, axis=0, mode='nearest')
    
    Gy = ndimage.convolve1d(im, dgauss, axis=0, mode='nearest')
    Gy = ndimage.convolve1d(Gy, gauss, axis=1, mode='nearest')
    
    # Covariance data for the image gradients
    Gxx = Gx**2
    Gxy = Gx * Gy
    Gyy = Gy**2
    
    # Smooth the covariance data
    Gxx = gaussian_filter(Gxx, blocksigma)
    Gxy = 2 * gaussian_filter(Gxy, blocksigma)
    Gyy = gaussian_filter(Gyy, blocksigma)
    
    # Analytic solution of principal direction
    denom = np.sqrt(Gxy**2 + (Gxx - Gyy)**2) + np.finfo(float).eps
    sin2theta = Gxy / denom
    cos2theta = (Gxx - Gyy) / denom
    
    # Smooth the orientation
    cos2theta = gaussian_filter(cos2theta, orientsmoothsigma)
    sin2theta = gaussian_filter(sin2theta, orientsmoothsigma)
    
    orientim = np.pi/2 + np.arctan2(sin2theta, cos2theta) / 2
    
    # Calculate 'reliability' of orientation data
    Imin = (Gyy + Gxx)/2 - (Gxx - Gyy) * cos2theta/2 - Gxy * sin2theta/2
    Imax = Gyy + Gxx - Imin
    
    reliability = 1 - Imin / (Imax + 0.001)
    
    # Mask reliability to exclude regions where the denominator was small
    reliability = reliability * (denom > 0.001)
    
    return orientim, reliability
