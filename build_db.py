# BUILDING FINGERPRINT MINUTIAE DATABASE
#
# Usage:  build_db(ICount, JCount)
#
# Argument:   ICount -  Number of FingerPrints
#             JCount -  Number of Images Per FingerPrint

# Vahid. K. Alilou
# Department of Computer Engineering
# The University of Semnan
# July 2013

import numpy as np
from PIL import Image
import pickle
import os
from ext_finger import ext_finger


def build_db(ICount, JCount, data_dir=None):
    """
    Build fingerprint minutiae database.
    
    Arguments:
        ICount   - Number of FingerPrints
        JCount   - Number of Images Per FingerPrint
        data_dir - Directory containing fingerprint images (default: FVC2002)
        
    Returns:
        ff - List of extracted minutiae for each fingerprint
    """
    if data_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(os.path.dirname(script_dir), 'FVC2002')
        if not os.path.exists(data_dir):
            data_dir = os.path.join(script_dir, 'FVC2002')
        if os.path.exists(os.path.join(data_dir, 'DB1_B')):
            data_dir = os.path.join(data_dir, 'DB1_B')
    
    p = 0
    ff = []
    
    for i in range(1, ICount + 1):
        for j in range(1, JCount + 1):
            # Note: Original MATLAB uses num2str(48) which seems like a bug
            # It should be j. Using j here for correct behavior.
            filename = f'10{i}_{j}.tif'
            filepath = os.path.join(data_dir, filename)
            
            try:
                img = np.array(Image.open(filepath))
                p += 1
                
                # Convert to grayscale if color
                if img.ndim == 3:
                    img = np.mean(img, axis=2).astype(np.uint8)
                
                print(f'extracting features from {filename} ...')
                ff.append(ext_finger(img, display_flag=False))
            except FileNotFoundError:
                print(f'File not found: {filepath}')
                continue
    
    # Save database
    output_path = os.path.join(os.path.dirname(script_dir), 'db.pkl')
    with open(output_path, 'wb') as f:
        pickle.dump({'ff': ff}, f)
    
    print(f'Database saved to {output_path}')
    
    return ff


def load_db(db_path=None):
    """
    Load fingerprint minutiae database.
    
    Arguments:
        db_path - Path to database file (default: db.pkl in parent directory)
        
    Returns:
        ff - List of extracted minutiae
    """
    if db_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        db_path = os.path.join(os.path.dirname(script_dir), 'db.pkl')
    
    # Try loading Python pickle first
    if os.path.exists(db_path):
        with open(db_path, 'rb') as f:
            data = pickle.load(f)
        return data['ff']
    
    # Try loading MATLAB .mat file
    mat_path = db_path.replace('.pkl', '.mat')
    if os.path.exists(mat_path):
        from scipy.io import loadmat
        data = loadmat(mat_path)
        ff = []
        for i in range(data['ff'].shape[1]):
            ff.append(data['ff'][0, i])
        return ff
    
    raise FileNotFoundError(f'Database not found at {db_path} or {mat_path}')
