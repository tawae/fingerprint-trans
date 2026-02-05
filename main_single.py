#!/usr/bin/env python3
"""
Main Single - Single fingerprint matching demonstration

Vahid. K. Alilou
Department of Computer Engineering
The University of Semnan
July 2013
"""

import sys
import os
import numpy as np
from PIL import Image

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ext_finger import ext_finger
from build_db import load_db
from match import match


def main():
    """Run single fingerprint matching demonstration."""
    # Get script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    fvc_dir = os.path.join(parent_dir, 'FVC2002')
    if not os.path.exists(fvc_dir):
        fvc_dir = os.path.join(script_dir, 'FVC2002')
    if os.path.exists(os.path.join(fvc_dir, 'DB1_B')):
        fvc_dir = os.path.join(fvc_dir, 'DB1_B')
    
    ## EXTRACT FEATURES FROM AN ARBITRARY FINGERPRINT
    filename = '101_1.tif'
    filepath = os.path.join(fvc_dir, filename)
    
    img = np.array(Image.open(filepath))
    if img.ndim == 3:
        img = np.mean(img, axis=2).astype(np.uint8)
    
    print(f'Extracting features from {filename} ...')
    ffnew = ext_finger(img, display_flag=True)
    
    ## GET FEATURES FROM DATABASE AND MATCH
    try:
        ff = load_db()
        i = 1  # 0-based index (second template)
        
        second = f'10{(i // 8) + 1}_{(i % 8) + 1}'
        print(f'Computing similarity between {filename} and {second} from FVC2002')
        
        S = match(ffnew, ff[i], display_flag=True)
        print(f'Similarity Score: {S:.4f}')
    except FileNotFoundError as e:
        print(f'Database not found: {e}')
        print('Run build_db() first to create the database.')


if __name__ == '__main__':
    main()
