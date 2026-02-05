# PIXEL NEIGHBOR ACCESSOR
# Get pixel value based on chart:
#  4 | 3 | 2
#  5 |   | 1
#  6 | 7 | 8

def p(img, x, y, i):
    """
    Get pixel value and coordinates based on neighbor index.
    
    Arguments:
        img - Input image (2D array)
        x   - X coordinate (column)
        y   - Y coordinate (row)
        i   - Neighbor index (1-9, where 9 wraps to 1)
        
    Returns:
        j - Pixel value at neighbor position
        X - X coordinate of neighbor
        Y - Y coordinate of neighbor
    """
    if i == 1 or i == 9:
        Y = y
        X = x + 1
        j = img[y, x + 1]
    elif i == 2:
        Y = y - 1
        X = x + 1
        j = img[y - 1, x + 1]
    elif i == 3:
        Y = y - 1
        X = x
        j = img[y - 1, x]
    elif i == 4:
        Y = y - 1
        X = x - 1
        j = img[y - 1, x - 1]
    elif i == 5:
        Y = y
        X = x - 1
        j = img[y, x - 1]
    elif i == 6:
        Y = y + 1
        X = x - 1
        j = img[y + 1, x - 1]
    elif i == 7:
        Y = y + 1
        X = x
        j = img[y + 1, x]
    elif i == 8:
        Y = y + 1
        X = x + 1
        j = img[y + 1, x + 1]
    else:
        raise ValueError(f"Invalid neighbor index: {i}")
    
    return j, X, Y
