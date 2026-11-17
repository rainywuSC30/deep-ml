
import numpy as np
def calculate_brightness(img):
    try:
        img = np.asarray(img, dtype=np.float64)
    except (ValueError, TypeError):
        return -1  # 包括各行长度不同等情况
    if img.ndim != 2 or img.size == 0:
        return -1
    
    if np.any((img < 0) | (img > 255)) : return -1
    return float(np.mean(img))
