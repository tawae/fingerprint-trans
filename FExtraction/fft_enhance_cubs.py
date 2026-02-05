# FFT_ENHANCE_CUBS
# Enhances the fingerprint image using FFT-based filtering
#
# Contact: ssc5@eng.buffalo.edu
# Reference: S. Chikkerur, C. Wu and Govindaraju, "A Systematic approach for
#            feature extraction in fingerprint images", ICBA 2004

import numpy as np
from scipy import ndimage
from scipy.io import loadmat
import os
from .smoothen_orientation_image import smoothen_orientation_image
from .smoothen_frequency_image import smoothen_frequency_image
from .compute_coherence import compute_coherence


# Global variable for FFT size
NFFT = 32


def fft_enhance_cubs(img, BLKSZ):
    """
    Enhance fingerprint image using FFT-based filtering.
    
    Arguments:
        img   - Input fingerprint image (should be double/float type)
        BLKSZ - Block size (use -1 for default parameters)
        
    Returns:
        enhimg - Enhanced image
        cimg   - Coherence image
        oimg   - Orientation image
        fimg   - Frequency image
        bwimg  - Bandwidth image
        eimg   - Energy image
    """
    global NFFT
    
    if BLKSZ > 0:
        NFFT = 32
        OVRLP = 2
        ALPHA = 0.5
        RMIN = 4
        RMAX = 40
        ESTRETCH = 20
        ETHRESH = 19
    else:
        NFFT = 32
        BLKSZ = 12
        OVRLP = 6
        ALPHA = 0.5
        RMIN = 3
        RMAX = 18
        ESTRETCH = 20
        ETHRESH = 6
    
    nHt, nWt = img.shape
    img = img.astype(np.float64)
    nBlkHt = int(np.floor((nHt - 2*OVRLP) / BLKSZ))
    nBlkWt = int(np.floor((nWt - 2*OVRLP) / BLKSZ))
    fftSrc = np.zeros((nBlkHt * nBlkWt, NFFT * NFFT), dtype=complex)
    nWndSz = BLKSZ + 2*OVRLP
    
    # Allocate outputs
    oimg = np.zeros((nBlkHt, nBlkWt))
    fimg = np.zeros((nBlkHt, nBlkWt))
    bwimg = np.zeros((nBlkHt, nBlkWt))
    eimg = np.zeros((nBlkHt, nBlkWt))
    enhimg = np.zeros((nHt, nWt))
    
    # Precomputations
    x, y = np.meshgrid(np.arange(nWndSz), np.arange(nWndSz))
    dMult = np.power(-1.0, x + y)
    
    x, y = np.meshgrid(np.arange(-NFFT//2, NFFT//2), np.arange(-NFFT//2, NFFT//2))
    r = np.sqrt(x**2 + y**2) + np.finfo(float).eps
    th = np.arctan2(y, x)
    th[th < 0] = th[th < 0] + np.pi
    
    w = raised_cosine_window(BLKSZ, OVRLP)
    
    # Load filters - try to load mat files, otherwise use generated ones
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(script_dir)
        mat_dir = os.path.join(parent_dir, '..', 'FExtraction')
        
        angf_pi_4_data = loadmat(os.path.join(mat_dir, 'angular_filters_pi_4.mat'))
        angf_pi_4 = angf_pi_4_data['angf']
        angf_pi_2_data = loadmat(os.path.join(mat_dir, 'angular_filters_pi_2.mat'))
        angf_pi_2 = angf_pi_2_data['angf']
    except:
        # Generate default filters if .mat files not found
        angf_pi_4 = _generate_angular_filters(NFFT, np.pi/4)
        angf_pi_2 = _generate_angular_filters(NFFT, np.pi/2)
    
    # Bandpass filter
    FLOW = NFFT / RMAX
    FHIGH = NFFT / RMIN
    
    dRLow = 1.0 / (1 + (r / FHIGH)**4)
    dRHigh = 1.0 / (1 + (FLOW / r)**4)
    dBPass = dRLow * dRHigh
    
    # FFT Analysis
    for i in range(nBlkHt):
        nRow = i * BLKSZ + OVRLP
        for j in range(nBlkWt):
            nCol = j * BLKSZ + OVRLP
            
            # Extract local block
            blk = img[nRow-OVRLP:nRow+BLKSZ+OVRLP, nCol-OVRLP:nCol+BLKSZ+OVRLP]
            
            if blk.shape != (nWndSz, nWndSz):
                continue
            
            # Remove DC
            dAvg = np.sum(blk) / (nWndSz * nWndSz)
            blk = blk - dAvg
            blk = blk * w
            
            # Do pre filtering
            blkfft = np.fft.fft2(blk * dMult, (NFFT, NFFT))
            blkfft = blkfft * dBPass
            dEnergy = np.abs(blkfft)**2
            blkfft = blkfft * np.sqrt(dEnergy)
            fftSrc[nBlkWt * i + j, :] = blkfft.flatten()
            dEnergy = np.abs(blkfft)**2
            
            # Compute statistics
            dTotal = np.sum(dEnergy) / (NFFT * NFFT)
            fimg[i, j] = NFFT / (compute_mean_frequency(dEnergy, r) + np.finfo(float).eps)
            oimg[i, j] = compute_mean_angle(dEnergy, th)
            eimg[i, j] = np.log(dTotal + np.finfo(float).eps)
    
    # Precomputations for reconstruction
    x, y = np.meshgrid(np.arange(-NFFT//2, NFFT//2), np.arange(-NFFT//2, NFFT//2))
    dMult_recon = np.power(-1.0, x + y)
    
    # Process the resulting maps
    for _ in range(3):
        oimg = smoothen_orientation_image(oimg)
    
    fimg = smoothen_frequency_image(fimg, RMIN, RMAX, 5)
    cimg = compute_coherence(oimg)
    bwimg = get_angular_bw_image(cimg)
    
    # FFT reconstruction
    for i in range(nBlkHt):
        nRow = i * BLKSZ + OVRLP
        for j in range(nBlkWt):
            nCol = j * BLKSZ + OVRLP
            
            # Apply the filters
            blkfft = fftSrc[nBlkWt * i + j, :].reshape((NFFT, NFFT))
            
            # Reconstruction
            af = get_angular_filter(oimg[i, j], bwimg[i, j], angf_pi_4, angf_pi_2, NFFT)
            blkfft = blkfft * af
            blk = np.real(np.fft.ifft2(blkfft) * dMult_recon)
            
            row_start = nRow
            row_end = min(nRow + BLKSZ, nHt)
            col_start = nCol
            col_end = min(nCol + BLKSZ, nWt)
            
            blk_row_end = min(BLKSZ, row_end - row_start)
            blk_col_end = min(BLKSZ, col_end - col_start)
            
            enhimg[row_start:row_end, col_start:col_end] = blk[OVRLP:OVRLP+blk_row_end, OVRLP:OVRLP+blk_col_end]
    
    # Contrast enhancement
    enhimg = np.sqrt(np.abs(enhimg)) * np.sign(enhimg)
    mx = np.max(enhimg)
    mn = np.min(enhimg)
    if mx != mn:
        enhimg = ((enhimg - mn) / (mx - mn) * 254 + 1).astype(np.uint8)
    else:
        enhimg = (enhimg * 0 + 128).astype(np.uint8)
    
    # Clean up the image
    emsk = ndimage.zoom(eimg, (nHt / nBlkHt, nWt / nBlkWt), order=1)
    emsk = emsk[:nHt, :nWt]
    enhimg[emsk < ETHRESH] = 128
    
    return enhimg, cimg, oimg, fimg, bwimg, eimg


def raised_cosine(nBlkSz, nOvrlp):
    """Returns 1D raised cosine function."""
    nWndSz = nBlkSz + 2 * nOvrlp
    x = np.abs(np.arange(-nWndSz//2, nWndSz//2))
    y = 0.5 * (np.cos(np.pi * (x - nBlkSz/2) / nOvrlp) + 1)
    y[np.abs(x) < nBlkSz/2] = 1
    return y


def raised_cosine_window(blksz, ovrlp):
    """Returns 2D raised cosine window."""
    y = raised_cosine(blksz, ovrlp)
    w = np.outer(y, y)
    return w


def get_angular_filter(t0, bw, angf_pi_4, angf_pi_2, NFFT):
    """Generate angular filter centered around t0 with bandwidth bw."""
    TSTEPS = angf_pi_4.shape[1] if angf_pi_4.ndim > 1 else 12
    DELTAT = np.pi / TSTEPS
    
    # Get the closest filter
    i = int(np.floor((t0 + DELTAT/2) / DELTAT))
    i = i % TSTEPS
    
    if bw == np.pi/4:
        if angf_pi_4.ndim > 1:
            r = angf_pi_4[:, i].reshape((NFFT, NFFT)).T
        else:
            r = np.ones((NFFT, NFFT))
    elif bw == np.pi/2:
        if angf_pi_2.ndim > 1:
            r = angf_pi_2[:, i].reshape((NFFT, NFFT)).T
        else:
            r = np.ones((NFFT, NFFT))
    else:
        r = np.ones((NFFT, NFFT))
    
    return r


def get_angular_bw_image(c):
    """Get angular bandwidth image based on coherence."""
    bwimg = np.zeros(c.shape)
    bwimg[:, :] = np.pi/2  # med bw
    bwimg[c <= 0.7] = np.pi  # high bw
    bwimg[c >= 0.9] = np.pi/4  # low bw
    return bwimg


def compute_mean_angle(dEnergy, th):
    """Compute mean angle from energy and theta."""
    sth = np.sin(2 * th)
    cth = np.cos(2 * th)
    num = np.sum(dEnergy * sth)
    den = np.sum(dEnergy * cth)
    mth = 0.5 * np.arctan2(num, den)
    if mth < 0:
        mth = mth + np.pi
    return mth


def compute_mean_frequency(dEnergy, r):
    """Compute mean frequency from energy and radius."""
    num = np.sum(dEnergy * r)
    den = np.sum(dEnergy)
    mr = num / (den + np.finfo(float).eps)
    return mr


def _generate_angular_filters(NFFT, BW):
    """Generate angular filters if .mat files not available."""
    TSTEPS = 12
    DELTAT = np.pi / TSTEPS
    
    x, y = np.meshgrid(np.arange(-NFFT//2, NFFT//2), np.arange(-NFFT//2, NFFT//2))
    th = np.arctan2(y, x)
    th[th < 0] = th[th < 0] + 2*np.pi
    
    filters = np.zeros((NFFT * NFFT, TSTEPS))
    
    for idx, t0 in enumerate(np.arange(0, np.pi, DELTAT)):
        t1 = t0 + np.pi
        
        # First lobe
        d = np.abs(th - t0)
        d = np.minimum(d, 2*np.pi - d)
        msk = 1 + np.cos(d * np.pi / BW)
        msk[d > BW] = 0
        rmsk = msk.copy()
        
        # Second lobe
        d = np.abs(th - t1)
        d = np.minimum(d, 2*np.pi - d)
        msk = 1 + np.cos(d * np.pi / BW)
        msk[d > BW] = 0
        rmsk = rmsk + msk
        
        filters[:, idx] = rmsk.T.flatten()
    
    return filters
