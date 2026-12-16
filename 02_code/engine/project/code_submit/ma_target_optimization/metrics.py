import numpy as np

def states(ma):
    ma = np.asarray(ma, float)
    if not np.isfinite(ma).all():
        raise ValueError('Non-finite MA values')
    return np.where(ma < 50, 0, np.where(ma <= 70, 1, 2))
