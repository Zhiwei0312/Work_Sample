# -*- coding: utf-8 -*-
"""
This file includes implementations of machine learning methods
used for analysis and model training in this project.
"""

import numpy as np
from helpers import *


# Custom implementation of linear regression using gradient descent

def least_squares_GD_custom(y, tx, initial_w, max_iters, gamma, classification=False):
    """Gradient descent algorithm, custom implementation
    
    :param y:              output vector
    :param tx:             feature matrix
    :param initial_w:      initial weight vector
    :param max_iters:      maximum number of iterations
    :param gamma:          the step size for the gradient descent
    :param classification: if True then switch to the modified version for classification tasks (optional)
    :returns:              the last weight vector and loss values for all iterations
    """
    threshold = 1e-4
    
    # Define parameters to store w, gradient and loss
    loss = gradient = 0
    losses = []
    w = initial_w
    
    for n_iter in range(max_iters):
        # compute gradient and loss
        if classification:
            gradient = compute_gradient_truncated(y, tx, w)
            loss = compute_mse_truncated(y, tx, w)
        else:
            gradient = compute_gradient(y, tx, w)
            loss = compute_mse(y, tx, w)
        
        # update weight vector
        w = w - gamma * gradient

        # print(f"Gradient Descent({n_iter}/{max_iters - 1}): loss={loss}, w0={w[0]}, w1={w[1]}")
        
        losses.append(loss)
        if len(losses) > 1 and np.abs(losses[-1] - losses[-2])/losses[-2] < threshold:
            break

    return losses, w


# Custom implementation of linear regression using stochastic gradient descent

def least_squares_SGD_custom(y, tx, initial_w, max_iters, gamma, classification=False):
    """Stochastic gradient descent algorithm.
    
    :param y:              output vector
    :param tx:             feature matrix
    :param initial_w:      initial weight vector
    :param max_iters:      maximum number of iterations
    :param gamma:          the step size for the gradient descent
    :param classification: if True then switch to the modified version for classification tasks (optional)
    :returns:              the last weight vector and loss values for all iterations
    """
    threshold = 1e-5
    batch_size = 1
    
    # Define parameters to store w and loss
    loss = gradient = 0
    losses = []
    w = initial_w    
    
    for index, (batch_y, batch_tx) in enumerate(batch_iter(y, tx, batch_size, max_iters)):
        # compute gradient and loss
        if classification:
            loss = compute_mse_truncated(batch_y, batch_tx, w)
            gradient = compute_gradient_truncated(batch_y, batch_tx, w)
        else:
            loss = compute_mse(batch_y, batch_tx, w)
            gradient = compute_gradient(batch_y, batch_tx, w)

        # update weight vector
        w = w - (gamma * gradient) / batch_size

        # print(f"Stochastic Gradient Descent({index}/{max_iters - 1}): loss={loss}, w0={w[0]}, w1={w[1]}")
            
        losses.append(loss)
        if len(losses) > 1 and np.abs(losses[-1] - losses[-2])/losses[-2] < threshold:
            break

    return losses, w


# Custom implementation of logistic regression

def learning_by_gradient_descent(y, tx, w, gamma):
    """Do one step of gradient descent using logistic regression.
    
    :param y:          output vector
    :param tx:         feature matrix
    :param w:          weight vector
    :param gamma:      the step size for the gradient descent
    :returns:          the loss and updated weight vector
    """
    loss = calculate_logistic_loss_truncated(y, tx, w)
    grad = calculate_logistic_gradient_truncated(y, tx, w)

    w = w - gamma * grad

    return loss, w


def logistic_regression_custom(y, tx, initial_w, max_iters, gamma):
    """Logistic regression using gradient descent, custom implementation
    
    :param y:          output vector
    :param tx:         feature matrix
    :param initial_w:  initial weight vector
    :param max_iters:  maximum number of iterations
    :param gamma:      the step size for the gradient descent
    :returns:          the last weight vector and the corresponding loss value
    """
    # init parameters
    threshold = 1e-4
    losses = []
    w = initial_w

    for iter in range(max_iters):
        loss, w = learning_by_gradient_descent(y, tx, w, gamma)
        # log info
        if iter % 1000 == 0:
            print("Current iteration={i}, loss={l}".format(i=iter, l=loss))
        # converge criterion
        losses.append(loss)
        if len(losses) > 100 and np.abs(sum(losses[-50:]) - sum(losses[-100:-50]))/sum(losses[-100:-50]) < threshold:
            break
            
    return losses, w



# Custom implementation of regularized logistic regression

def learning_by_penalized_gradient(y, tx, w, gamma, lambda_):
    """Do one step of gradient descent, using the penalized logistic regression.
    
    :param y:          output vector
    :param tx:         feature matrix
    :param w:          weight vector
    :param gamma:      the step size for the gradient descent
    :param lambda_:    regularization hyper-parameter
    :returns:          the loss and updated weight vector
    """
    loss = calculate_logistic_loss_truncated(y, tx, w) + (lambda_/2.0) * (w.T @ w)
    grad = calculate_logistic_gradient_truncated(y, tx, w) + (lambda_ * w)
    
    w = w - gamma * grad
    
    return loss, w


def reg_logistic_regression_custom(y, tx, lambda_, initial_w, max_iters, gamma):
    """Regularized logistic regression using gradient descent, custom implementation
    
    :param y:          output vector
    :param tx:         feature matrix
    :param lambda_:    regularization hyper-parameter
    :param initial_w:  initial weight vector
    :param max_iters:  maximum number of iterations
    :param gamma:      the step size for the gradient descent
    :returns:          the last weight vector and the corresponding loss value
    """
    # init parameters
    threshold = 1e-4
    losses = []

    w = initial_w

    # start the logistic regression
    for iter in range(max_iters):
        loss, w = learning_by_penalized_gradient(y, tx, w, gamma, lambda_)
        if iter % 1000 == 0:
            print("Current iteration={i}, loss={l}".format(i=iter, l=loss))
        # converge criterion
        losses.append(loss)
        if len(losses) > 1 and np.abs(losses[-1] - losses[-2])/losses[-2] < threshold:
            break
            
    return losses, w
