# -*- coding: utf-8 -*-
"""
This file includes implementations of six machine learning methods:

1. least_squares_GD        : Linear regression using gradient descent
2. least_squares_SGD       : Linear regression using stochastic gradient descent
3. least_squares           : Least squares regression using normal equations
4. ridge_regression        : Ridge regression using normal equations
5. logistic_regression     : Logistic regression using gradient descent
6. reg_logistic_regression : Regularized logistic regression using gradient descent
"""

import numpy as np
from helpers import *


# 1. Linear regression using gradient descent:

def least_squares_GD(y, tx, initial_w, max_iters, gamma):
    """Gradient descent algorithm.
    
    :param y:              output vector
    :param tx:             feature matrix
    :param initial_w:      initial weight vector
    :param max_iters:      maximum number of iterations
    :param gamma:          the step size for the gradient descent
    :returns:              the last weight vector and the corresponding loss value
    """    
    # Define parameters to store w, gradient and loss
    loss = 0
    w = initial_w
    
    for n_iter in range(max_iters):
        # compute gradient and loss
        gradient = compute_gradient(y, tx, w)
        loss = compute_mse(y, tx, w)
        
        # update weight vector
        w = w - gamma * gradient

        print(f"Gradient Descent({n_iter}/{max_iters - 1}): loss={loss}, w0={w[0]}, w1={w[1]}")

    return w, loss


# 2. Linear regression using stochastic gradient descent:

def least_squares_SGD(y, tx, initial_w, max_iters, gamma):
    """Stochastic gradient descent algorithm.
    
    :param y:              output vector
    :param tx:             feature matrix
    :param initial_w:      initial weight vector
    :param max_iters:      maximum number of iterations
    :param gamma:          the step size for the gradient descent
    :returns:              the last weight vector and the corresponding loss value
    """
    batch_size = 1
    
    # Define parameters to store w and loss
    loss = 0
    w = initial_w    
    
    for index, (batch_y, batch_tx) in enumerate(batch_iter(y, tx, batch_size, max_iters)):
        # compute gradient and loss
        loss = compute_mse(batch_y, batch_tx, w)
        gradient = compute_gradient(batch_y, batch_tx, w)

        # update weight vector
        w = w - (gamma * gradient) / batch_size

        print(f"Stochastic Gradient Descent({index}/{max_iters - 1}): loss={loss}, w0={w[0]}, w1={w[1]}")

    return w, loss


# 3. Least squares regression using normal equations:

def least_squares(y, tx):
    """Calculate the least squares solution.
    
    :param y:  output vector
    :param tx: feature matrix
    :returns:  the weight vector and the corresponding loss value    
    """
    
    # optimal weights
    w = np.linalg.inv(tx.T @ tx) @ tx.T @ y
    
    # compute loss
    loss = compute_mse(y, tx, w)
    
    return w, loss


# 4. Ridge regression using normal equations:

def ridge_regression(y, tx, lambda_):
    """Calculate the ridge regression solution.
    
    :param y:       output vector
    :param tx:      feature matrix
    :param lambda_: regularization hyper-parameter
    :returns:       the weight vector and the corresponding loss value
    """
    # optimal weights
    (N, D) = tx.shape
    regulizer = 2 * N * lambda_ * np.eye(D)
    w = np.linalg.inv(tx.T @ tx + regulizer) @ tx.T @ y
    
    # compute loss
    loss = compute_mse(y, tx, w)
    
    return w, loss


# 5. Logistic regression using gradient descent:

def logistic_regression(y, tx, initial_w, max_iters, gamma):
    """Logistic regression using gradient descent
    
    :param y:          output vector
    :param tx:         feature matrix
    :param initial_w:  initial weight vector
    :param max_iters:  maximum number of iterations
    :param gamma:      the step size for the gradient descent
    :returns:          the last weight vector and the corresponding loss value
    """
    # init parameters
    threshold = 1e-8
    w = initial_w
    losses = []

    # start the logistic regression
    for iter in range(max_iters):
        # compute the cost and the gradient
        loss = calculate_logistic_loss(y, tx, w)
        gradient = calculate_logistic_gradient(y, tx, w)

        # update w
        w = w - gamma * gradient
        
        # log info
        if iter % 100 == 0:
            print(f"Current iteration={iter}, loss={loss}")
        
        losses.append(loss)
        
        # converge criterion
        if len(losses) > 1 and np.abs(losses[-1] - losses[-2]) < threshold:
            break
            
    return w, losses[-1]


# 6. Regularized logistic regression using gradient descent

def reg_logistic_regression(y, tx, lambda_, initial_w, max_iters, gamma):
    """Regularized logistic regression using gradient descent
    
    :param y:          output vector
    :param tx:         feature matrix
    :param lambda_:    regularization hyper-parameter
    :param initial_w:  initial weight vector
    :param max_iters:  maximum number of iterations
    :param gamma:      the step size for the gradient descent
    :returns:          the last weight vector and the corresponding loss value
    """
    # init parameters
    threshold = 1e-8
    w = initial_w
    losses = []

    # start the logistic regression
    for iter in range(max_iters):
        # compute the cost and the gradient
        loss = calculate_logistic_loss(y, tx, w) + (lambda_/2.0) * (np.linalg.norm(w) ** 2)
        gradient = calculate_logistic_gradient(y, tx, w) + (lambda_ * w)

        # update w
        w = w - gamma * gradient
        
        # log info
        if iter % 100 == 0:
            print(f"Current iteration={iter}, loss={loss}")
            
        losses.append(loss)
        
        # converge criterion
        if len(losses) > 1 and np.abs(losses[-1] - losses[-2]) < threshold:
            break
    
    return w, losses[-1]

