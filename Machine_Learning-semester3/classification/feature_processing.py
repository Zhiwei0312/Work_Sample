# -*- coding: utf-8 -*-
"""Functions used to process the features and calculating means and standard deviations."""
import numpy as np

def invalid_data_process(tX, threshold):
    """
    This function cleans the features in a set of samples:
    Features having too many invalid (-999) values are dropped.
    Otherwise, invalid entries are replaced with the average of the valid entries.
    """
    N = tX.shape[0]
    perc = []
    del_index = []
    for col in range(tX.shape[1]):
        index = np.argwhere(tX[:, col] == -999)
        Nb_Invalid = len(index)
        p = Nb_Invalid / N
        perc.append(p)
        if p > threshold:
            del_index.append(col)
        else:
            tX[index, col] = 0
            avg = np.mean(tX[:, col])
            tX[index,col] = avg
    tX = np.delete(tX, del_index, axis=1)
    return del_index, tX, perc
