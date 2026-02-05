# GENERATING FMR AND FNMR DATA
#
# Usage:  build_fmr()
#
# Argument:   Nothing

# Vahid. K. Alilou
# Department of Computer Engineering
# The University of Semnan
# July 2013

import numpy as np
import pickle
import os
from build_db import load_db
from match import match


def build_fmr(db_path=None):
    """
    Generate FMR (False Match Rate) and FNMR (False Non-Match Rate) data.
    
    Arguments:
        db_path - Path to database file
        
    Returns:
        fmr  - False Match Rate matrix (100 x P)
        fnmr - False Non-Match Rate matrix (100 x P)
    """
    ff = load_db(db_path)
    P = len(ff)
    
    if P == 0:
        raise ValueError("Database is empty")
    
    fmr = np.zeros((100, P))
    fnmr = np.zeros((100, P))
    
    for p_idx in range(P):
        ffnew = ff[p_idx]
        S = np.zeros(72)
        
        for i in range(min(72, P)):
            second = f'10{(i // 8) + 1}_{(i % 8) + 1}'
            S[i] = match(ffnew, ff[i], display_flag=False)
            print(f'\b\b{i}', end='', flush=True)
        
        # Ground truth - same finger images (8 per finger)
        gt = np.arange(1, 9) + ((p_idx // 8) * 8)
        gt = gt[gt <= 72] - 1  # Convert to 0-based indexing
        
        k = 0
        for a in np.arange(0.01, 1.01, 0.01):
            s = 0
            g = np.where(S > a)[0]
            
            for gt_idx in gt:
                s += np.sum(g == gt_idx)
            
            fmr[k, p_idx] = (len(g) - s) / 72
            fnmr[k, p_idx] = 1 - s / 8
            k += 1
        
        print()
    
    # Save results
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    
    with open(os.path.join(parent_dir, 'fmr.pkl'), 'wb') as f:
        pickle.dump({'fmr': fmr}, f)
    
    with open(os.path.join(parent_dir, 'fnmr.pkl'), 'wb') as f:
        pickle.dump({'fnmr': fnmr}, f)
    
    print(f'FMR and FNMR saved')
    
    return fmr, fnmr


def load_fmr_fnmr(fmr_path=None, fnmr_path=None):
    """
    Load FMR and FNMR data.
    
    Arguments:
        fmr_path  - Path to FMR file
        fnmr_path - Path to FNMR file
        
    Returns:
        fmr  - False Match Rate matrix
        fnmr - False Non-Match Rate matrix
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    
    if fmr_path is None:
        fmr_path = os.path.join(parent_dir, 'fmr.pkl')
    if fnmr_path is None:
        fnmr_path = os.path.join(parent_dir, 'fnmr.pkl')
    
    # Try Python pickle
    if os.path.exists(fmr_path) and os.path.exists(fnmr_path):
        with open(fmr_path, 'rb') as f:
            fmr_data = pickle.load(f)
        with open(fnmr_path, 'rb') as f:
            fnmr_data = pickle.load(f)
        return fmr_data['fmr'], fnmr_data['fnmr']
    
    # Try MATLAB .mat files
    mat_fmr = fmr_path.replace('.pkl', '.mat')
    mat_fnmr = fnmr_path.replace('.pkl', '.mat')
    
    if os.path.exists(mat_fmr) and os.path.exists(mat_fnmr):
        from scipy.io import loadmat
        fmr_data = loadmat(mat_fmr)
        fnmr_data = loadmat(mat_fnmr)
        return fmr_data['fmr'], fnmr_data['fnmr']
    
    raise FileNotFoundError(f'FMR/FNMR files not found')
