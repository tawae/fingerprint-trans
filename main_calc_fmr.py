#!/usr/bin/env python3
"""
Main Calc FMR - FMR and FNMR calculation and plotting

Vahid. K. Alilou
Department of Computer Engineering
The University of Semnan
July 2013
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from build_fmr import build_fmr, load_fmr_fnmr


def main():
    """Calculate and plot FMR and FNMR curves."""
    ## BUILDING FMR AND FNMR (takes about 2 hours)
    # Uncomment to calculate:
    # build_fmr()
    
    ## PLOT FMR & FNMR
    try:
        fmr, fnmr = load_fmr_fnmr()
    except FileNotFoundError:
        # Try loading from original MATLAB .mat files
        script_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(script_dir)
        
        from scipy.io import loadmat
        fmr_path = os.path.join(parent_dir, 'fmr.mat')
        fnmr_path = os.path.join(parent_dir, 'fnmr.mat')
        
        if os.path.exists(fmr_path) and os.path.exists(fnmr_path):
            fmr = loadmat(fmr_path)['fmr']
            fnmr = loadmat(fnmr_path)['fnmr']
        else:
            print('FMR/FNMR data not found. Run build_fmr() first.')
            return
    
    plt.figure(figsize=(10, 6))
    
    x = np.arange(0.01, 1.01, 0.01)
    
    # Average FMR
    afmr = np.mean(fmr, axis=1)
    plt.plot(x, afmr, linewidth=2, label='FMR')
    plt.annotate('← FNMR', xy=(0.60, 0.3), fontsize=10)
    
    # Average FNMR
    afnmr = np.mean(fnmr, axis=1)
    plt.plot(x, afnmr, 'r', linewidth=2, label='FNMR')
    plt.annotate('FMR →', xy=(0.27, 0.5), fontsize=10, ha='right')
    
    # Zero FMR line
    plt.axvline(x=0.48, ymin=0.01, ymax=0.88, linestyle='-.', color='m')
    plt.annotate('Zero FMR', xy=(0.42, 0.92), fontsize=10)
    
    # EER point
    plt.annotate('EER', xy=(0.37, 0.09), fontsize=10)
    
    plt.xlabel('Similarity Score')
    plt.ylabel('Rate')
    plt.title('FMR and FNMR Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
