# EXTRACTING FEATURE FROM A FINGERPRINT IMAGE
#
# Usage:  ret = ext_finger(img, display_flag)
#
# Argument:   img - FingerPrint Image
#             display_flag
#
# Returns:    ret - Minutiae
#
# Adapted from Joshua Abraham, "Fingerprint Matching using A Hybrid
# Shape and Orientation Descriptor", State of the art in Biometrics,
# ISBN 978-953-307-489-4, July 2011

# Vahid. K. Alilou
# Department of Computer Engineering
# The University of Semnan
# July 2013

import numpy as np
from skimage import morphology
from f_enhance import f_enhance
from FExtraction.p import p
from FExtraction.dist2 import dist2
from FExtraction.test_bifurcation import test_bifurcation


def ext_finger(img, display_flag=False):
    """
    Extract minutiae features from a fingerprint image.
    
    Arguments:
        img          - Fingerprint Image
        display_flag - If True, display visualization
        
    Returns:
        ret - Minutiae array (N x 6: x, y, type, theta, m_f, flag)
    """
    block_size_c = 24
    YA = YB = XA = XB = 0
    
    # Enhancement
    if display_flag:
        print(' >>> enhancement ', end='')
    
    img = np.asarray(img, dtype=np.float64)
    yt = 0
    xl = 0
    yb = img.shape[0]
    xr = img.shape[1]
    
    # Clean up borders
    for x in range(min(55, img.shape[0])):
        if np.sum(img[x, :] < 200) < 8:
            img[:x+1, :] = 255
            yt = x
    
    for x in range(min(225, img.shape[0]), img.shape[0]):
        if np.sum(img[x, :] < 200) < 3:
            img[max(0, x-17):, :] = 255
            yb = x
            break
    
    for y in range(min(200, img.shape[1]), img.shape[1]):
        if np.sum(img[:, y] < 200) < 1:
            img[:, y:] = 255
            xr = y
            break
    
    for y in range(min(75, img.shape[1])):
        if np.sum(img[:, y] < 200) < 1:
            img[:, :y+1] = 255
            xl = y
    
    binim, mask, cimg, cimg2, orient_img, orient_img_m = f_enhance(img)
    
    # Making Mask
    if display_flag:
        print('done.\n >>> making mask ', end='')
    
    mask_t = mask.copy()
    
    for y in range(19, mask.shape[0] - block_size_c * 2):
        for x in range(block_size_c, mask.shape[1] - block_size_c * 2):
            n_mask = 0
            for yy in range(-1, 2):
                for xx in range(-1, 2):
                    y_t = y + yy * block_size_c
                    x_t = x + xx * block_size_c
                    if (y_t > 0 and x_t > 0 and (y_t != y or x_t != x) and 
                        y_t < mask.shape[0] and x_t < mask.shape[1] and mask[y_t, x_t] == 0):
                        n_mask += 1
            
            if n_mask == 0:
                continue
            
            if (mask[y, x] == 0 or y > mask.shape[0] - 20 or y < yt or 
                y > yb or x < xl or x > xr):
                cy = min(int(np.ceil(y / block_size_c)), cimg2.shape[0] - 1)
                cx = min(int(np.ceil(x / block_size_c)), cimg2.shape[1] - 1)
                cimg2[cy, cx] = 255
                mask_t[y, x] = 0
                continue
            
            skip = False
            for i in range(y, min(y + 2, mask.shape[0])):
                for j in range(max(0, x - 9), min(x + 10, mask.shape[1])):
                    if not (i > 0 and j > 0 and i < mask.shape[0] and j < mask.shape[1] and mask[i, j] > 0):
                        cy = min(int(np.ceil(y / block_size_c)), cimg2.shape[0] - 1)
                        cx = min(int(np.ceil(x / block_size_c)), cimg2.shape[1] - 1)
                        cimg2[cy, cx] = 255
                        mask_t[y, x] = 0
                        skip = True
                        break
                if skip:
                    break
    
    mask = mask_t
    
    # Thinning
    inv_binim = (binim == 0).astype(np.uint8)
    thinned = morphology.skeletonize(inv_binim > 0)
    
    mask_t = mask.copy()
    
    # Check mask continuity
    if (np.sum(mask[125:150, 150:250] > 0) > 0 and 
        np.sum(mask[250:275, 150:250] > 0) > 0):
        mask[150:250, 150:250] = 1
    
    method = -1
    core_y = 0
    core_x = 0
    core_val = 0
    lc = 0
    
    o_img = np.sin(orient_img)
    o_img[mask == 0] = 1
    
    lower_t = 0.1
    
    # Find delta points
    v = np.min(cimg, axis=0)
    y_arr = np.argmin(cimg, axis=0)
    dt1 = np.min(v)
    x_dt1 = np.argmin(v)
    delta1_y = y_arr[x_dt1] * block_size_c // 2
    delta1_x = x_dt1 * block_size_c // 2
    
    v[x_dt1] = 255
    if x_dt1 + 1 < len(v):
        v[x_dt1 + 1] = 255
    dt2 = np.min(v)
    x_dt2 = np.argmin(v)
    delta2_y = y_arr[x_dt2] * block_size_c // 2
    delta2_x = x_dt2 * block_size_c // 2
    
    v[x_dt2] = 255
    if x_dt2 + 1 < len(v):
        v[x_dt2 + 1] = 255
    dt3 = np.min(v)
    x_dt3 = np.argmin(v)
    delta3_y = y_arr[x_dt3] * block_size_c // 2
    delta3_x = x_dt3 * block_size_c // 2
    
    db = 60
    if ((dt1 < 1 and delta1_y + db < core_y and delta1_y > 15) or 
        (dt2 < 1 and delta2_y + db < core_y and delta2_y > 15) or 
        (dt3 < 1 and delta3_y + db < core_y and delta3_y > 15)):
        core_val = 255
    
    # Find core point
    for y in range(10, o_img.shape[0] - 10):
        for x in range(10, o_img.shape[1] - 10):
            s1 = 0
            t = 10
            if y < 50 and x > 250:
                t = 11
            
            yt_val = 20 if y > 38 else 5
            
            if lc > 0.41 and (core_y + 60 < y):
                break
            
            if (mask[y, x] == 0 or mask[max(y-t, 0), x] == 0 or 
                mask[y, min(x+t, o_img.shape[1]-1)] == 0 or 
                mask[y, max(x-t, 0)] == 0 or 
                mask[max(y-t, 0), min(x+t, o_img.shape[1]-1)] == 0 or 
                mask[max(y-t, 0), max(x-t, 0)] == 0 or 
                o_img[y, x] < lc or o_img[y, x] < 0.1):
                continue
            
            if ((dt1 < 1 and delta1_y + db < y and delta1_y > 15) or 
                (dt2 < 1 and delta2_y + db < y and delta2_y > 15) or 
                (dt3 < 1 and delta3_y + db < y and delta3_y > 15)):
                continue
            
            # Calculate s1-s6 for core detection
            for a in range(y, min(y + 3, o_img.shape[0])):
                for b in range(x, min(x + 2, o_img.shape[1])):
                    s1 += o_img[a, b]
            s1 = s1 / 6
            
            # s2
            s2_vals = []
            for a in range(max(y-3, 0), y):
                for b in range(x, min(x + 2, o_img.shape[1])):
                    s2_vals.append(o_img[a, b])
            if len(s2_vals) > 0 and min(s2_vals) < lower_t:
                s2 = sum(s2_vals) / 6
            else:
                s2 = s1
            
            # s3
            s3_vals = []
            for a in range(y, min(y + 3, o_img.shape[0])):
                for b in range(min(x + 2, o_img.shape[1] - 1), min(x + 4, o_img.shape[1])):
                    s3_vals.append(o_img[a, b])
            if len(s3_vals) > 0 and min(s3_vals) < lower_t:
                s3 = sum(s3_vals) / 6
            else:
                s3 = s1
            
            # s4
            s4_vals = []
            for a in range(y, min(y + 3, o_img.shape[0])):
                for b in range(max(x - 2, 0), x):
                    s4_vals.append(o_img[a, b])
            if len(s4_vals) > 0 and min(s4_vals) < lower_t:
                s4 = sum(s4_vals) / 6
            else:
                s4 = s1
            
            # s5
            s5_vals = []
            for a in range(max(y - 3, 0), y):
                for b in range(max(x - 2, 0), x):
                    s5_vals.append(o_img[a, b])
            if len(s5_vals) > 0 and min(s5_vals) < lower_t:
                s5 = sum(s5_vals) / 6
            else:
                s5 = s1
            
            # s6
            s6_vals = []
            for a in range(max(y - 3, 0), y):
                for b in range(min(x + 2, o_img.shape[1] - 1), min(x + 4, o_img.shape[1])):
                    s6_vals.append(o_img[a, b])
            if len(s6_vals) > 0 and min(s6_vals) < lower_t:
                s6 = sum(s6_vals) / 6
            else:
                s6 = s1
            
            # Update core point based on best difference
            if s1 - s2 > core_val:
                core_val = s1 - s2
                core_x = x
                core_y = y
                lc = o_img[y, x]
                method = 1
            if s1 - s3 > core_val:
                core_val = s1 - s3
                core_x = x
                core_y = y
                lc = o_img[y, x]
                method = 2
            if x < 300 and s1 - s4 > core_val:
                core_val = s1 - s4
                core_x = x
                core_y = y
                lc = o_img[y, x]
                method = 3
            if x < 300 and s1 - s5 > core_val:
                core_val = s1 - s5
                core_x = x
                core_y = y
                lc = o_img[y, x]
                method = 4
            if s1 - s6 > core_val:
                core_val = s1 - s6
                core_x = x
                core_y = y
                lc = o_img[y, x]
                method = 5
    
    # Validate core
    yt_val = 20 if core_y > 37 else 5
    test_smooth = 100
    if core_y > 0:
        y_start = max(0, core_y - yt_val - 5)
        y_end = min(o_img.shape[0], core_y - yt_val + 6)
        x_start = max(0, core_x - 5)
        x_end = min(o_img.shape[1], core_x + 6)
        test_smooth = np.sum(o_img[y_start:y_end, x_start:x_end])
    
    start_t = 0
    if lc > 0.41 and ((test_smooth < 109.5 and method != 2) or test_smooth < 100):
        start_t = 0
        core_val = 1 / (core_val + 1)
    else:
        core_x = 0
        core_y = 0
        core_val = 255
    
    mask = mask_t
    path_len = 45
    
    # Finding Minutiae
    if display_flag:
        print('done.\n >>> finding minutiae ', end='')
    
    minu_count = 0
    minutiae = []
    min_path_index = []
    
    # Loop through image and find minutiae
    for y in range(20, img.shape[0] - 14):
        for x in range(21, img.shape[1] - 21):
            if thinned[y, x]:  # only continue if pixel is white
                # Calculate CN (Crossing Number)
                CN = 0
                for i in range(1, 9):
                    t1, _, _ = p(thinned.astype(int), x, y, i)
                    t2, _, _ = p(thinned.astype(int), x, y, i + 1 if i < 8 else 1)
                    CN += abs(t1 - t2)
                CN = CN / 2
                
                if CN == 1 or CN == 3:
                    # Check mask around minutia
                    skip = False
                    for i in range(max(0, y - 5), min(mask.shape[0], y + 6)):
                        for j in range(max(0, x - 5), min(mask.shape[1], x + 6)):
                            if mask[i, j] == 0:
                                skip = True
                                break
                        if skip:
                            break
                    
                    if skip:
                        continue
                    
                    # Get median orientation
                    t_a = []
                    for e in range(max(0, y - 1), min(orient_img_m.shape[0], y + 2)):
                        for f in range(max(0, x - 1), min(orient_img_m.shape[1], x + 2)):
                            t_a.append(orient_img_m[e, f])
                    
                    m_o = np.median(t_a) if len(t_a) > 0 else 0
                    m_f = 0
                    sx = 0
                    sy = 0
                    
                    if CN == 3:
                        # Test bifurcation
                        try:
                            CN_new, prog, sx, sy, ang = test_bifurcation(
                                thinned.astype(int), x, y, m_o, core_x, core_y)
                            if prog < 3:
                                continue
                            if ang < np.pi:
                                m_o = np.mod(m_o + np.pi, 2 * np.pi)
                            CN = CN_new
                        except:
                            continue
                    else:
                        # Trace ridge for termination
                        progress = 0
                        xx, yy = x, y
                        pao = -1
                        pos = 0
                        while (progress < 15 and xx > 1 and yy > 1 and 
                               yy < img.shape[0] and xx < img.shape[1] and pos > -1):
                            pos = -1
                            for g in range(1, 9):
                                try:
                                    ta, xa, ya = p(thinned.astype(int), xx, yy, g)
                                    tb, xb, yb = p(thinned.astype(int), xx, yy, g + 1 if g < 8 else 1)
                                    if ta > tb and pos == -1 and g != pao:
                                        pos = ta
                                        if g < 5:
                                            pao = 4 + g
                                        else:
                                            pao = (4 + g) % 9 + 1
                                        xx, yy = xa, ya
                                except:
                                    break
                            progress += 1
                        
                        if progress < 10:
                            continue
                        
                        if np.mod(np.arctan2(y - yy, xx - x), 2 * np.pi) > np.pi:
                            m_o = m_o + np.pi
                    
                    minutiae.append([x, y, CN, m_o, m_f, 1])
                    min_path_index.append([sx, sy])
                    minu_count += 1
    
    if minu_count == 0:
        return np.array([[0, 0, 0, 0, 0, 1]])
    
    minutiae = np.array(minutiae)
    min_path_index = np.array(min_path_index)
    
    # Filtering False Minutiae
    if display_flag:
        print('done.\n >>> filtering false minutiae ', end='')
    
    # Filter based on mask proximity
    t_minutiae = []
    t_mpi = []
    for i in range(minu_count):
        X = int(minutiae[i, 0])
        Y = int(minutiae[i, 1])
        rc = 0
        for y in range(max(0, Y - 2), min(binim.shape[0], Y + 3)):
            if rc > 0:
                break
            for x in range(max(0, X - 2), min(binim.shape[1], X + 3)):
                if mask[y, x] == 0:
                    rc += 1
                    break
        if rc == 0:
            t_minutiae.append(minutiae[i])
            t_mpi.append(min_path_index[i])
    
    if len(t_minutiae) == 0:
        return np.array([[0, 0, 0, 0, 0, 1]])
    
    minutiae = np.array(t_minutiae)
    min_path_index = np.array(t_mpi)
    minu_count = len(minutiae)
    
    # Filter based on distance
    t_minutiae = []
    dist_m = dist2(minutiae[:, 0:2], minutiae[:, 0:2])
    dist_test = 49
    
    for i in range(minu_count):
        reject_flag = False
        P_x = int(minutiae[i, 0])
        P_y = int(minutiae[i, 1])
        
        for j in range(i + 1, minu_count):
            if dist_m[i, j] <= dist_test:
                reject_flag = True
                break
        
        if not reject_flag and mask[P_y, P_x] > 0:
            t_minutiae.append(minutiae[i])
    
    if len(t_minutiae) == 0:
        return np.array([[0, 0, 0, 0, 0, 1]])
    
    minutiae = np.array(t_minutiae)
    minu_count = len(minutiae)
    
    # Add core and delta points
    if core_val < 1:
        minutiae = np.vstack([minutiae, [core_x, core_y, 5, start_t, 0, 1]])
        minu_count += 1
    
    if dt1 < 1:
        minutiae = np.vstack([minutiae, [delta1_x, delta1_y, 7, 0, 1, 1]])
        minu_count += 1
    
    if dt2 < 1:
        minutiae = np.vstack([minutiae, [delta2_x, delta2_y, 7, 0, 1, 1]])
        minu_count += 1
    
    if dt3 < 1:
        minutiae = np.vstack([minutiae, [delta3_x, delta3_y, 7, 0, 1, 1]])
        minu_count += 1
    
    # Visualization
    if display_flag:
        print('done.')
        import matplotlib.pyplot as plt
        
        # Create visualization
        minutiae_img = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)
        
        for i in range(minu_count):
            x1 = int(minutiae[i, 0])
            y1 = int(minutiae[i, 1])
            
            y_start = max(0, y1 - 2)
            y_end = min(img.shape[0], y1 + 3)
            x_start = max(0, x1 - 2)
            x_end = min(img.shape[1], x1 + 3)
            
            if minutiae[i, 2] == 1:  # Termination
                color = [255, 0, 0] if minutiae[i, 3] > np.pi else [205, 100, 100]
            elif minutiae[i, 2] == 2:
                color = [255, 0, 255]
            elif minutiae[i, 2] == 3:  # Bifurcation
                color = [0, 0, 255] if minutiae[i, 3] > np.pi else [255, 0, 255]
            elif minutiae[i, 2] == 5:  # Core
                y_start = max(0, y1 - 4)
                y_end = min(img.shape[0], y1 + 5)
                x_start = max(0, x1 - 4)
                x_end = min(img.shape[1], x1 + 5)
                color = [0, 255, 0]
            elif minutiae[i, 2] > 5:  # Delta
                color = [128, 128, 0]
            else:
                color = [255, 255, 255]
            
            minutiae_img[y_start:y_end, x_start:x_end] = color
        
        # Create combined image
        combined = minutiae_img.copy()
        for x in range(thinned.shape[1]):
            for y in range(thinned.shape[0]):
                if mask[y, x] == 0:
                    combined[y, x] = [0, 0, 0]
                elif thinned[y, x]:
                    combined[y, x] = [255, 255, 255]
                else:
                    combined[y, x] = [0, 0, 0]
                
                if (minutiae_img[y, x, 0] != 0 or 
                    minutiae_img[y, x, 1] != 0 or 
                    minutiae_img[y, x, 2] != 0):
                    combined[y, x] = minutiae_img[y, x]
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(img, cmap='gray')
        axes[0].set_title('Original image')
        axes[1].imshow(combined)
        axes[1].set_title('Minutiae')
        plt.show()
    
    return minutiae
