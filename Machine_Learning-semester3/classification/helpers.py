# -*- coding: utf-8 -*-
"""Some helper functions."""

import numpy as np


# cost functions

def compute_mse(y, tx, w):
    """Calculate the loss by MSE.
    
    :param y:  output vector
    :param tx: feature matrix
    :param w:  weight vector
    :returns:  loss by mse
    """
    f = tx @ w
    e = y - f
    return (e.T @ e) / (2 * len(y))


def compute_rmse(mse):
    """Calculate the loss by RMSE
    
    :param mse: the mean squared error
    :returns    the root mean squared error
    """
    return np.sqrt(2 * mse)


def compute_mse_truncated(y, tx, w):
    """Calculate the loss by MSE, tweaked for classification tasks.
    
    :param y:  output vector
    :param tx: feature matrix
    :param w:  weight vector
    :returns:  loss by mse, tweaked for classification
    """
    f = tx @ w
    e = y - f
    
    plus = (y == 1)
    minus = (y == 0)
    
    e_p = e_m = np.zeros(e.shape)
    
    e_p[plus] = e[plus]
    e_p[e_p < 0.5] = 0
    e[plus] = e_p[plus]
    
    e_m[minus] = e[minus]
    e_m[e_m >= -0.5] = 0
    e[minus] = e_m[minus]
    
    return (e.T @ e) / (2 * len(y))
    
    
def calculate_logistic_loss(y, tx, w):
    """Compute the loss by negative log likelihood, using a simplified formula
    
    :param y:  output vector
    :param tx: feature matrix
    :param w:  weight vector
    :returns:  loss by negative log likelihood
    """
    loss = np.sum(np.log(1 + np.exp(tx @ w))) - (y.T @ tx @ w)
    return np.squeeze(loss)


def calculate_logistic_loss_truncated(y, tx, w):
    """Compute the loss by negative log likelihood, truncated version
    
    :param y:  output vector
    :param tx: feature matrix
    :param w:  weight vector
    :returns:  loss by negative log likelihood
    """
    pred = tx @ w
    large = pred > 10
    small = pred <= 10
    
    pred_small = np.zeros(np.shape(pred))
    pred_small[small] = pred[small]
    term1_small = np.log(1 + np.exp(pred_small))
    term1 = np.zeros(np.shape(pred))
    term1[small] = term1_small[small]
    term1[large] = pred[large]
    term2 = np.multiply(y,pred)
    loss = np.sum(term1 - term2)
    
    return loss


# gradient calculation functions

def compute_gradient(y, tx, w):
    """Compute the gradient of the MSE loss
    
    :param y:  predictions vector
    :param tx: feature matrix
    :param w:  weight vector
    :returns:  the gradient vector
    """
    f = tx @ w
    e = y - f
    return (-1/len(y)) * tx.T @ e


def compute_gradient_truncated(y, tx, w):
    """Compute the gradient of the MSE loss, tweaked for classification tasks.
    
    :param y:  predictions vector
    :param tx: feature matrix
    :param w:  weight vector
    :returns:  the gradient vector
    """
    f = tx @ w
    e = y - f
    
    plus = y == 1
    minus = y == 0
    
    e_p = e_m = np.zeros(np.shape(e))
    
    e_p[plus] = e[plus]
    e_p[e_p < 0] = 0
    e[plus] = e_p[plus]
    
    e_m[minus] = e[minus]
    e_m[e_m >= 0] = 0
    e[minus] = e_m[minus]
    
    return (-1/len(y)) * tx.T @ e


def calculate_logistic_gradient(y, tx, w):
    """Compute the gradient of the cost by negative log likelihood.

    :param y:          predictions vector
    :param tx:         feature matrix
    :param initial_w:  weight vector
    :returns:          the gradient vector
    """
    return tx.T @ (sigmoid(tx @ w) - y)


def calculate_logistic_gradient_truncated(y, tx, w):
    """Compute the gradient of the cost by negative log likelihood, truncated version

    :param y:          predictions vector
    :param tx:         feature matrix
    :param initial_w:  weight vector
    :returns:          the gradient vector
    """
    return tx.T @ (sigmoid_truncated(tx @ w) - y)


# miscallaneous helpers

def batch_iter(y, tx, batch_size, num_batches=1, shuffle=True):
    """
    Generate a minibatch iterator for a dataset.
    Takes as input two iterables (here the output desired values 'y' and the input data 'tx')
    Outputs an iterator which gives mini-batches of `batch_size` matching elements from `y` and `tx`.
    Data can be randomly shuffled to avoid ordering in the original data messing with the randomness of the minibatches.
    Example of use :
    for minibatch_y, minibatch_tx in batch_iter(y, tx, 32):
        <DO-SOMETHING>
    """
    data_size = len(y)

    if shuffle:
        shuffle_indices = np.random.permutation(np.arange(data_size))
        shuffled_y = y[shuffle_indices]
        shuffled_tx = tx[shuffle_indices]
    else:
        shuffled_y = y
        shuffled_tx = tx
    for batch_num in range(num_batches):
        start_index = batch_num * batch_size
        end_index = min((batch_num + 1) * batch_size, data_size)
        if start_index != end_index:
            yield shuffled_y[start_index:end_index], shuffled_tx[start_index:end_index]

            
def split_data(x, y, ratio, seed=1):
    """Split the feature matrix x and the corresponding
    output vector y based on the given split ratio
    into a training set and a test set.
    
    :param x:          feature matrix
    :param y:          output vector
    :param ratio:      split ratio
    :param seed:       seed for the random generator
    :returns:          feature matrices and output vectors for training and testing
    """
    # set seed
    np.random.seed(seed)
    
    # permutate indices
    indices = np.random.permutation(x.shape[0])
    
    # determine where collection of indices should be split
    split_index = int(ratio * len(x))
    
    # split data
    tr_indices, te_indices = indices[:split_index], indices[split_index:]
    return x[tr_indices], y[tr_indices], x[te_indices], y[te_indices]


def build_k_indices(y, k_fold, seed):
    """Build k indices for k-fold splitting of the data
    into a single validation set and (k-1) training sets

    :param y:          output vector
    :param k_fold:     the number of folds
    :param seed:       seed for the random generator
    :returns:          k indices for data splitting
    """
    num_row = y.shape[0]
    interval = int(num_row / k_fold)
    np.random.seed(seed)
    indices = np.random.permutation(num_row)
    k_indices = [indices[k * interval: (k + 1) * interval]
                 for k in range(k_fold)]
    return np.array(k_indices)


def add_ones(x):
    """Prefixes a column of ones to an array"""
    return np.c_[np.ones((x.shape[0], 1)), x]


def cross_validation(y, x, k_indices, k):
    """Return the standardized XTrain, YTrain, XTest, Ytest during the k-th iterations in K-fold cross validation"""
    test = k_indices[k]
    train = np.delete(k_indices, k, 0).flatten()

    XTrain = x[train]
    XTest = x[test]
    YTrain = y[train]
    YTest = y[test]
    
    XTrain, mean, std = standardize_tr(XTrain)
    XTest = standardize_te(XTest, mean, std)
    XTrain = add_ones(XTrain)
    XTest = add_ones(XTest)
    
    return XTrain, XTest, YTrain, YTest


def standardize_tr(X):
    """Normalize the training data"""
    mean_X = np.mean(X, axis=0)
    X = X - mean_X
    std_X = np.std(X, axis=0)
    X = X / std_X
    return X, mean_X, std_X


def standardize_te(X, mean, std):
    """Normalize the test data,
    by using mean and std derived from training data"""
    X = (X-mean) / std
    return X


def align_array(array):
    min = 0
    for element in array:
        if len(element) < min or min <= 0:
            min = len(element)
    for i in range(len(array)):
        array[i] = array[i][:min]
    return array


def compute_average(array):
    for ind, element in enumerate(array):
        element = np.array(element)
        if ind == 0:
            all_element = element
        else:
            all_element = all_element + element
    return (all_element/(ind+1)) 
        

def eval_accuracy(label,tx,w):
    """evaluate accuracy of model, return the accuracy"""
    pred = tx @ w
    pred = np.where(pred>0.5,1,0)
    accuracy = np.abs(label - pred)
    rate = 1 - np.sum(accuracy)/len(label)
    return rate

    
def build_poly(x, degree):
    """Polynomial basis function for input data x, for j=1 up to j=degree."""
    if degree <=1:
        return x
    else:
        x0 = x.copy()
        for i in range(2, degree+1):
            x = np.hstack((x, np.power(x0, i)))
        return x


def sigmoid(t):
    """Apply sigmoid (logistic) function on t."""
    return 1.0/(1 + np.exp(-t))


def sigmoid_truncated(t):
    """Apply sigmoid (logistic) function on t, truncated version."""  
    plus = t >= 0
    minus = t < 0
    t_plus = t_minus = np.zeros(np.shape(t))
    t_plus[plus] = t[plus]
    t_minus[minus] = t[minus]

    y1 = np.exp(t_minus)/(1+np.exp(t_minus))
    y2 = 1/(1+np.exp(-t_plus))
    y1[plus] = y2[minus] = 0
    y = np.zeros(np.shape(t))

    y[minus] = y1[minus]
    y[plus] = y2[plus]

    return y
