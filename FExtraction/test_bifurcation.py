# TEST_BIFURCATION
# Returns if the single ridge in a bifurcation is
# going the same direction as the orientation (res=3)
# or in the opposite (res=2)

import numpy as np
from .p import p
from .dist2 import dist2


def test_bifurcation(img, x, y, o, core_x, core_y):
    """
    Test bifurcation direction.
    
    Arguments:
        img    - Thinned image
        x, y   - Coordinates of bifurcation point
        o      - Orientation
        core_x, core_y - Core point coordinates
        
    Returns:
        res      - Result (2 or 3)
        progress - Progress counter
        sx, sy   - Single ridge endpoint
        angle    - Angle
    """
    iax = iay = ibx = iby = icx = icy = 0
    progress = 1
    path_len = 4
    
    pax = pay = pbx = pby = pcx = pcy = 0
    pao = pbo = pco = 0  # 1-8 position of 3x3 square around minutia
    
    for i in range(1, 9):
        ta, xa, ya = p(img, x, y, i)
        tb, xb, yb = p(img, x, y, i + 1 if i < 8 else 1)
        
        if ta > tb:
            if pao == 0:
                pao = 4 + i if i < 5 else ((4 + i) % 9) + 1
                pax = xa
                pay = ya
            elif pbo == 0:
                pbo = 4 + i if i < 5 else ((4 + i) % 9) + 1
                pbx = xa
                pby = ya
            else:
                pco = 4 + i if i < 5 else ((4 + i) % 9) + 1
                pcx = xa
                pcy = ya
                break
    
    xaa = yaa = xbb = ybb = xcc = ycc = 0
    
    hist = [[pay, pax], [pby, pbx], [pcy, pcx], [y, x]]
    stop = False
    
    while progress < path_len and not stop:
        progress += 1
        da = db = dc = 0
        
        if pao != 0:
            # Check CN for path a
            cn = 0
            for ii in range(1, 9):
                t1, x_A, y_A = p(img, pax, pay, ii)
                t2, x_B, y_B = p(img, pax, pay, ii + 1 if ii < 8 else 1)
                cn += abs(t1 - t2)
            cn = cn / 2
            
            if cn == 1 or cn == 3:
                stop = True
            
            i = 1
            while i < 9 and da == 0:
                ta, xa, ya = p(img, pax, pay, i)
                tz, xz, yz = p(img, pax, pay, i + 1 if i < 8 else 1)
                
                # Check if in history
                in_hist = any(h[0] == ya and h[1] == xa for h in hist)
                if in_hist:
                    i += 1
                    continue
                
                if ta > tz and (xa != x or xa != y):
                    pax = xa
                    pay = ya
                    hist.append([pay, pax])
                    da = 1
                    xaa = xa
                    yaa = ya
                i += 1
            
            if da == 0:
                break
        
        if pbo != 0 and not stop:
            cn = 0
            for ii in range(1, 9):
                t1, x_A, y_A = p(img, pbx, pby, ii)
                t2, x_B, y_B = p(img, pbx, pby, ii + 1 if ii < 8 else 1)
                cn += abs(t1 - t2)
            cn = cn / 2
            
            if cn == 1 or cn == 3:
                stop = True
            
            i = 1
            while i < 9 and db == 0:
                ta, xa, ya = p(img, pbx, pby, i)
                tz, xz, yz = p(img, pbx, pby, i + 1 if i < 8 else 1)
                
                in_hist = any(h[0] == ya and h[1] == xa for h in hist)
                if in_hist:
                    i += 1
                    continue
                
                if ta > tz and (xa != x or xa != y):
                    pbx = xa
                    pby = ya
                    hist.append([pby, pbx])
                    db = 1
                    xbb = xa
                    ybb = ya
                i += 1
        
        if pco != 0 and not stop:
            cn = 0
            for ii in range(1, 9):
                t1, x_A, y_A = p(img, pcx, pcy, ii)
                t2, x_B, y_B = p(img, pcx, pcy, ii + 1 if ii < 8 else 1)
                cn += abs(t1 - t2)
            cn = cn / 2
            
            if cn == 1 or cn == 3:
                stop = True
            
            i = 1
            while i < 9 and dc == 0:
                ta, xa, ya = p(img, pcx, pcy, i)
                tz, xz, yz = p(img, pcx, pcy, i + 1 if i < 8 else 1)
                
                in_hist = any(h[0] == ya and h[1] == xa for h in hist)
                if in_hist:
                    i += 1
                    continue
                
                if ta > tz and (xa != x or xa != y):
                    pcx = xa
                    pcy = ya
                    hist.append([pcy, pcx])
                    dc = 1
                    xcc = xa
                    ycc = ya
                i += 1
    
    # Calculate distances
    d1 = np.sqrt(dist2(np.array([[xaa, yaa]]), np.array([[xbb, ybb]]))[0, 0]) if xaa != 0 or xbb != 0 else 0
    d2 = np.sqrt(dist2(np.array([[xaa, yaa]]), np.array([[xcc, ycc]]))[0, 0]) if xaa != 0 or xcc != 0 else 0
    d3 = np.sqrt(dist2(np.array([[xcc, ycc]]), np.array([[xbb, ybb]]))[0, 0]) if xcc != 0 or xbb != 0 else 0
    
    if d1 >= d3 and d2 >= d3:
        sx = xaa
        sy = yaa
        ind = pao
    elif d1 >= d2 and d3 >= d2:
        sx = xbb
        sy = ybb
        ind = pbo
    elif d3 >= d1 and d2 >= d1:
        sx = xcc
        sy = ycc
        ind = pco
    else:
        sx = xaa
        sy = yaa
        ind = pao
    
    # Calculate distances to core
    d1 = np.sqrt(dist2(np.array([[xaa, yaa]]), np.array([[core_x, core_y]]))[0, 0]) if core_x != 0 else 0
    d2 = np.sqrt(dist2(np.array([[xbb, ybb]]), np.array([[core_x, core_y]]))[0, 0]) if core_x != 0 else 0
    d3 = np.sqrt(dist2(np.array([[xcc, ycc]]), np.array([[core_x, core_y]]))[0, 0]) if core_x != 0 else 0
    
    qx = qy = 0
    if d1 >= d2 and d1 >= d3:
        qx = xaa
        qy = yaa
        ind = pao
    elif d2 >= d3 and d2 >= d1:
        qx = xbb
        qy = ybb
        ind = pbo
    elif d3 >= d2 and d3 >= d1:
        qx = xcc
        qy = ycc
        ind = pco
    
    angle = np.mod(np.arctan2(y - sy, sx - x), 2 * np.pi) if sx != 0 else 0
    
    if qx == sx and qy == sy:
        res = 3
    else:
        res = 3
    
    return res, progress, sx, sy, angle
