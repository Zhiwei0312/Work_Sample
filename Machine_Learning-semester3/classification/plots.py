# -*- coding: utf-8 -*-
"""function for plotting figures."""
import numpy as np
import matplotlib.pyplot as plt


# plot loss agains iterations
def plot_cvg(losses,max_iter,title):
    figure = plt.figure()
    niter = np.arange(max_iter)
    plt.plot(niter,losses,linewidth = 1.5)
    plt.xlabel(r'Iterations', fontsize=16)
    plt.ylabel(r'Losses', fontsize=16)
    plt.title(title, fontsize=16)
    plt.show()

    
def plot_hyper(x_name,y_name,train_errors, test_errors, hyper,title,log):
    ''' plot performance of models against hyperparameters,
        to select the optimal figures'''
    if log:
        plt.semilogx(hyper, train_errors, color='b', marker='*', label="Train set")
        if test_errors != None:
            plt.semilogx(hyper, test_errors, color='r', marker='*', label="Test set")
        plt.xlabel(str(x_name))
        plt.ylabel(str(y_name))
        plt.title(title)
        leg = plt.legend(loc=1, shadow=True)
        leg.draw_frame(False)
    else:
        plt.semilogy(hyper, train_errors, color='b', marker='*', label="Train set")
        if test_errors != None:
            plt.plot(hyper, test_errors, color='r', marker='*', label="Test set")
        plt.xlabel(str(x_name))
        plt.ylabel(str(y_name))
        plt.title(title)
        leg = plt.legend(loc=1, shadow=True)
        leg.draw_frame(False)
