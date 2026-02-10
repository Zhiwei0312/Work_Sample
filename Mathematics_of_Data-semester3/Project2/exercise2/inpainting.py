import sys
sys.path.append('../')
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
from skimage.restoration import denoise_tv_chambolle
from skimage.measure import compare_ssim as ssim
from mpl_toolkits.axes_grid1 import make_axes_locatable
from utils import *
from operators import *

def ISTA(fx, gx, gradf, proxg, params):

    method_name = 'ISTA'
    print_start_message(method_name)

    tic = time.time()
# modified here: 'maxit' --> 'maxit_determ'
    run_details = {'X_final': None, 'conv': np.zeros(params['maxit'] + 1)}
    run_details['conv'][0] = fx(params['x0']) + params['lambda'] * gx(params['x0'])

    x = params['x0']
    alpha = 1/params['Lips']
    for k in range(params['maxit']):
        x = proxg(x - gradf(x) * alpha, alpha)
        run_details['conv'][k+1] = fx(x) + params['lambda'] * gx(x)


        if k % params['iter_print'] == 0:
            print_progress(k, params['maxit'], run_details['conv'][k+1], fx(x), gx(x))

        if params['stopping_criterion'] == 'absolute':
            if absolute_stop_criteria(run_details['conv'][k+1],params['F_star'],params['tol']):
                break
    # modified above, maxit -- maxit_determ, k --> k+1
    run_details['k']=k
    run_details['X_final'] = x
    print_end_message(method_name, time.time() - tic)
    return x,run_details


def FISTA(fx, gx, gradfx, proxg, params, verbose=False):

    if params['restart_fista']:
        method_name = 'FISTA-RESTART'
    else:
        method_name = 'FISTA'

    tic = time.time()
    run_details = {'X_final': None, 'conv': np.zeros(params['maxit'] + 1)}
    run_details['conv'][0] = fx(params['x0']) + params['lambda'] * gx(params['x0'])


    x = params['x0']
    alpha = 1/params['Lips']
    y = params['x0']
    t = 1
    # for restart
    # x_prev = params['x0']
    # theta = 1
    # theta_prev = 1
    for k in range(params['maxit']):

        # print(y.shape)
        # print(gradfx(y).shape)
        x_next = proxg(y - gradfx(y) * alpha, alpha)
        if params['restart_fista'] and gradient_scheme_restart_condition(x, x_next, y):
            t_next = 1.0
            y_next = x

            x_next = x
        else:
            t_next = (1 + np.sqrt(1 + 4 * t**2))/2
            y_next = x_next + (t-1) * (x_next - x)/t_next
            
        # record loss
        run_details['conv'][k+1] = fx(x) + params['lambda'] * gx(x)

        if k % params['iter_print'] == 0:
            print_progress(k, params['maxit'], run_details['conv'][k+1], fx(x), gx(x))

        if params['stopping_criterion'] == 'relative':
            if k == 0:
                err0 = np.linalg.norm(y_next-y)
            if relative_stop_criteria(y,y_next,err0,params['tol']):
                break
        if params['stopping_criterion'] == 'absolute':
            if absolute_stop_criteria(run_details['conv'][k+1],params['F_star'],params['tol']):
                break

        t = t_next
        x = x_next
        y = y_next
        # record convergence
        # modified here: run_details['conv'][k] = fx() + lmbd * gx()


    run_details['k']=k
    run_details['X_final'] = x
    print_end_message(method_name, time.time() - tic)
    return x,run_details

def relative_stop_criteria(y,y_next,err0,threshold):
    err = np.linalg.norm(y_next - y)
    rerr = err/err0
    if rerr < threshold:
        return True
    else:
        return False

def absolute_stop_criteria(F,F_star,threshold):
    err = abs(F-F_star)/F_star
    if err < threshold:
        return True
    else:
        return False



def gradient_scheme_restart_condition(X_k, X_k_next, Y_k):

    grd = Y_k - X_k_next
    direction = X_k_next - X_k
    if np.trace(np.dot(np.transpose(grd),direction)) > 0:
        return True
    else:
        return False
    
def reconstruct_l1(image, indices, optimizer, params):
    # Wavelet operator
    r = RepresentationOperator(m=params["m"])

    # Define the overall operator
    forward_operator = lambda x: ｐ_omega(r.WT(x),indices)  # P_Omega.W^T
    adjoint_operator = lambda x: r.W(p_omega_t(x,indices,params['m'])) # W. P_Omega^T

    # Generate measurements
    N = image.shape[0]*image.shape[1]
    im = np.reshape(image, (N, 1))[:, 0]
    b = p_omega(im,indices)

    fx = lambda x: np.linalg.norm(b-forward_operator(x))**2 / 2 
    gx = lambda x: np.linalg.norm(x,ord=1) 
    proxg = lambda x, y: l1_prox(x, params['lambda'] * y)
    gradf = lambda x: - adjoint_operator(b) + adjoint_operator(forward_operator(x)) 

    x, info = optimizer(fx, gx, gradf, proxg, params)
    print()
    return r.WT(x).reshape((params['m'], params['m'])), info

def p_omega_t_reshape(x, indices, N):  # P_Omega^T
    y = np.zeros((N,1))
    y[indices] = x
    return y



def reconstruct_TV(image, indices, optimizer, params):
    """
        image: undersampled image (mxm) to be reconstructed
        indices: indices of the undersampled locations
        optimizer: method of reconstruction (FISTA/ISTA function handle)
        params:
    """
    # Define the overall operator
    forward_operator = lambda x: ｐ_omega(x,indices)# P_Omega.W^T
    adjoint_operator = lambda x: p_omega_t_reshape(x, indices, params['N'])# W. P_Omega^T

    # Generate measurements
    N = image.shape[0] * image.shape[1]
    im = np.reshape(image, (N, 1))[:, 0]
    b = p_omega(im,indices)

    fx = lambda x: np.linalg.norm(b-forward_operator(x))**2 / 2 
    # here tune the TV parameter -- opt
    gx = lambda x: TV_norm(np.reshape(x, (params['m'], params['m']))) 
    proxg = lambda x, y: denoise_tv_chambolle(x.reshape((params['m'], params['m'])),
                                              weight=params["lambda"] * y, eps=1e-5,
                                              n_iter_max=50).reshape((params['N'], 1))
    gradf = lambda x:  - adjoint_operator(b) + adjoint_operator(forward_operator(x))

    x, info = optimizer(fx, gx, gradf, proxg, params)
    return x.reshape((params['m'], params['m'])), info


if __name__ == "__main__":

    ##############################
    # Load image and sample mask #
    ##############################
    shape = (256, 256)
    params = {
        'maxit': 500,
        'tol': 1e-15,
        'Lips': 1.0, 
        'lambda': 0.01,
        'x0': np.zeros((shape[0] * shape[1], 1)),
        'restart_fista':False,
        'stopping_criterion': None,
        'iter_print': 100,
        'shape': shape,
        'verbose': True,
        'm': shape[0],
        'rate': 0.4,
        'N': shape[0] * shape[1],
        'sweep': False,
        'F_star': None # subject to change here
    }
    PATH = './data/lena.jpeg'
    image = load_image(PATH, params['shape'])

    im_us, mask = apply_random_mask(image, params['rate'])
    indices = np.nonzero(mask.flatten(order='F'))[0]
    params['indices'] = indices
    # Choose optimization parameters

    #####################################
    # # exercise 2.2.b: sweep over lambda #
    # #####################################
    # sweep over lambda for exercise 2.2.b
    print('starting exericse 2.2...')
    params['sweep'] = True
    params['maxit'] = 200
    if params['sweep']:
        psnr_list_l1 = []
        psnr_list_tv = []
        lambda_lists = np.linspace(1e-4, 1e-1, 30)
        for lambda_ in lambda_lists:
            params['lambda'] = lambda_
            
            reconstruction_l1 = reconstruct_l1(image, indices, FISTA, params)[0]
            psnr_l1 = psnr(image, reconstruction_l1)

            reconstruction_tv = reconstruct_TV(image, indices, FISTA, params)[0]
            psnr_tv = psnr(image, reconstruction_tv)

            psnr_list_l1.append(psnr_l1)
            psnr_list_tv.append(psnr_tv)

        plt.semilogx(lambda_lists,psnr_list_l1,label = 'reconstruct_l1')
        plt.semilogx(lambda_lists,psnr_list_tv,label = 'reconstruct_tv')
        plt.xlabel('lambda')
        plt.ylabel('psnr')
        plt.legend()
        plt.title('psnr vs lambda')
        plt.show()

        # select the optimal lambda 
        lambda_l1_opt = lambda_lists[psnr_list_l1.index(max(psnr_list_l1))]
        lambda_tv_opt = lambda_lists[psnr_list_tv.index(max(psnr_list_tv))]

        print('lambda_l1_opt = ',str(lambda_l1_opt)) 
        print('lambda_tv_opt = ',str(lambda_tv_opt))

        # reconstruct the image using the optimal lambda
        params['lambda'] = lambda_l1_opt
        reconstruction_l1 = reconstruct_l1(image, indices, FISTA, params)[0]
        psnr_l1 = psnr(image, reconstruction_l1)
        params['lambda'] = lambda_tv_opt
        reconstruction_tv = reconstruct_TV(image, indices, FISTA, params)[0]
        psnr_tv = psnr(image, reconstruction_tv)

        # plot the image
        fig, ax = plt.subplots(1, 4, figsize=(15, 5))
        ax[0].imshow(image, cmap='gray')
        ax[0].set_title('Original')
        ax[1].imshow(im_us, cmap='gray')
        ax[1].set_title('Original with missing pixels')
        ax[2].imshow(reconstruction_l1, cmap="gray")
        ax[2].set_title('l1 - PSNR = {:.2f}\n lambda = {:.2f}'.format(psnr_l1,lambda_l1_opt))
        ax[3].imshow(reconstruction_tv, cmap="gray")
        ax[3].set_title('tv - PSNR = {:.2f}\n lambda = {:.2f}'.format(psnr_tv,lambda_tv_opt))
        [axi.set_axis_off() for axi in ax.flatten()]
        plt.show()
    # ############################################################
    # for Exercise 2.III.b. derive F_star for l1 regularization#
    ############################################################
    params['sweep'] = False
    print('starting exericse 2.3.b...')
    params['lambda']=0.01
    params['restart_fista'] = True
    params['maxit'] = 5000
    params['stopping_criterion'] = 'relative'
    t_start = time.time()
    reconstruction_l1,info_fstar = reconstruct_l1(image, indices, FISTA, params)
    t_l1 = time.time() - t_start
    print('F_star is ', info_fstar['conv'][info_fstar['k']])
    ############################################################################################
    # for Exercise 2.III.c. compare ISTA, FISTA, FISTA wtih Restart, for absolute stop criteria#
    ############################################################################################
    F_star = info_fstar['conv'][info_fstar['k']]
    params['F_star'] = F_star 
    print('starting exericse 2.3.c...')
    params['maxit'] = 2000
    params['lambda']=0.01
    params['stopping_criterion'] = 'absolute'

    params['restart_fista'] = False
    t_start = time.time()
    reconstruction_ISTA,info_ISTA = reconstruct_l1(image, indices, ISTA, params)
    t_l1 = time.time() - t_start

    t_start = time.time()
    reconstruction_FISTA,info_FISTA = reconstruct_l1(image, indices, FISTA, params)
    t_l1 = time.time() - t_start

    params['restart_fista'] = True
    t_start = time.time()
    reconstruction_FISTA_restart,info_FISTA_restart = reconstruct_l1(image, indices, FISTA, params)
    t_l1 = time.time() - t_start

    plt.semilogy(range(info_ISTA['k']+1),abs(info_ISTA['conv'][0:info_ISTA['k']+1]-params['F_star'])/params['F_star'], label = 'ISTA')
    plt.semilogy(range(info_FISTA['k']+1),abs(info_FISTA['conv'][0:info_FISTA['k']+1]-params['F_star'])/params['F_star'], label = 'FISTA')
    plt.semilogy(range(info_FISTA_restart['k']+1),abs(info_FISTA_restart['conv'][0:info_FISTA_restart['k']+1]-params['F_star'])/params['F_star'], label = 'FISTA with Restart')
    plt.xlabel('iterations')
    plt.ylabel('absolute error')
    plt.legend()
    plt.title('Comparison of ISTA, FISTA, FISTA-R (F_star)')
    plt.show()    

    ##################################################################################################################
    #for Exercise 2.III.d. compare ISTA, FISTA, FISTA wtih Restart (F_ground_truth_image), for absolute stop criteria#
    ##################################################################################################################
    print('starting exericse 2.3.d...')
    params['maxit'] = 1000
    params['stopping_criterion'] = 'absolute'

    # generate F_ground_truth
    r = RepresentationOperator(m=params["m"])
    forward_operator = lambda x: ｐ_omega(r.WT(x),indices)## TO BE FILLED ##  # P_Omega.W^T
    adjoint_operator = lambda x: r.W(p_omega_t(x,indices,params['m']))## TO BE FILLED ##  # W. P_Omega^T
    N = image.shape[0]*image.shape[1]
    im = np.reshape(image, (N, 1))[:, 0]
    b = p_omega(im,indices)## TO BE FILLED ##
    fx = lambda x: ((b - forward_operator(x)) ** 2).sum() / 2.0 ## TO BE FILLED ##
    gx = lambda x: np.abs(x).sum() ## TO BE FILLED ##
    im_gt = r.W(im)
    F_start = fx(im_gt) + params['lambda'] * gx(im_gt)
    print(gx(im))
    print(fx(im))
    print('F_start = ', str(F_start))
    params['F_star'] = F_start

    params['restart_fista'] = False
    t_start = time.time()
    reconstruction_ISTA,info_ISTA = reconstruct_l1(image, indices, ISTA, params)
    t_l1 = time.time() - t_start

    t_start = time.time()
    reconstruction_FISTA,info_FISTA = reconstruct_l1(image, indices, FISTA, params)
    t_l1 = time.time() - t_start

    params['restart_fista'] = True
    t_start = time.time()
    reconstruction_FISTA_restart,info_FISTA_restart = reconstruct_l1(image, indices, FISTA, params)
    t_l1 = time.time() - t_start

    plt.semilogy(range(info_ISTA['k']+1),abs(info_ISTA['conv'][0:info_ISTA['k']+1]-params['F_star'])/params['F_star'], label = 'ISTA')
    plt.semilogy(range(info_FISTA['k']+1),abs(info_FISTA['conv'][0:info_FISTA['k']+1]-params['F_star'])/params['F_star'], label = 'FISTA')
    plt.semilogy(range(info_FISTA_restart['k']+1),abs(info_FISTA_restart['conv'][0:info_FISTA_restart['k']+1]-params['F_star'])/params['F_star'], label = 'FISTA with Restart')
    plt.xlabel('iterations')
    plt.ylabel('absolute error')
    plt.legend()
    plt.title('Comparison of ISTA, FISTA, FISTA-R (F_ground_truth)')
    plt.show()   
    
    params['F_star'] = F_star
    #######################################################################################
    # for Exercise 2.4.a. Reconstruction using L1 and TV regualrization with FISTA-Restart#
    #######################################################################################
    print('starting exericse 2.4.a...')
    params['maxit'] = 500
    params['restart_fista'] = True
    params['stopping_criterion'] = False

    params['lambda'] = 0.0104
    t_start = time.time()
    reconstruction_l1,info_l1 = reconstruct_l1(image, indices, FISTA, params)
    t_l1 = time.time() - t_start
    psnr_l1 = psnr(image, reconstruction_l1)
    ssim_l1 = ssim(image, reconstruction_l1)
    print('psnr_l1 = ', str(psnr_l1))

    params['lambda'] = 0.0035
    t_start = time.time()
    reconstruction_tv, info_tv = reconstruct_TV(image, indices, FISTA, params)
    t_tv = time.time() - t_start
    psnr_tv = psnr(image, reconstruction_tv)
    ssim_tv = ssim(image, reconstruction_tv)
    print('psnr_tv = ', str(psnr_tv))

    # visualize the reconstructed images and the error maps for l1
    fig, ax = plt.subplots(1, 4, figsize=(15, 5))
    ax[0].imshow(image, cmap='gray')
    ax[0].set_title('Original')
    ax[1].imshow(im_us, cmap='gray')
    ax[1].set_title('Original with missing pixels')
    ax[2].imshow(reconstruction_l1, cmap="gray")
    ax[2].set_title('l1 - PSNR = {:.2f}\n SSIM  = {:.2f} - Time: {:.2f}s'.format(psnr_l1, ssim_l1, t_l1))
    im = ax[3].imshow(abs(image - reconstruction_l1), cmap="inferno", vmax=.05)
    # Plot the colorbar
    divider = make_axes_locatable(ax[3])
    cax = divider.append_axes('right', size='5%', pad=0.05)
    fig.colorbar(im, cax=cax, orientation='vertical');
    [axi.set_axis_off() for axi in ax.flatten()]
    plt.show()
    # visualize the reconstructed images and the error maps for tv
    fig, ax = plt.subplots(1, 4, figsize=(15, 5))
    ax[0].imshow(image, cmap='gray')
    ax[0].set_title('Original')
    ax[1].imshow(im_us, cmap='gray')
    ax[1].set_title('Original with missing pixels')
    ax[2].imshow(reconstruction_tv, cmap="gray")
    ax[2].set_title('tv - PSNR = {:.2f}\n SSIM  = {:.2f} - Time: {:.2f}s'.format(psnr_tv, ssim_tv, t_tv))
    im = ax[3].imshow(abs(image - reconstruction_tv), cmap="inferno", vmax=.05)
    # Plot the colorbar
    divider = make_axes_locatable(ax[3])
    cax = divider.append_axes('right', size='5%', pad=0.05)
    fig.colorbar(im, cax=cax, orientation='vertical');
    [axi.set_axis_off() for axi in ax.flatten()]
    plt.show()


    #######################################################################################
    # for Exercise 2.4.b. Reconstruction using L1 and TV regualrization with FISTA-Restart#
    #######################################################################################
    print('starting exericse 2.4.a...')
    params['maxit'] = 5
    params['restart_fista'] = True
    params['stopping_criterion'] = False

    params['lambda'] = 0.0104
    t_start = time.time()
    reconstruction_l1,info_l1 = reconstruct_l1(image, indices, FISTA, params)
    t_l1 = time.time() - t_start
    psnr_l1 = psnr(image, reconstruction_l1)
    ssim_l1 = ssim(image, reconstruction_l1)
    print('psnr_l1 = ', str(psnr_l1))

    params['lambda'] = 0.0035
    t_start = time.time()
    reconstruction_tv, info_tv = reconstruct_TV(image, indices, FISTA, params)
    t_tv = time.time() - t_start
    psnr_tv = psnr(image, reconstruction_tv)
    ssim_tv = ssim(image, reconstruction_tv)
    print('psnr_tv = ', str(psnr_tv))

    # visualize the reconstructed images and the error maps for l1
    fig, ax = plt.subplots(1, 4, figsize=(15, 5))
    ax[0].imshow(image, cmap='gray')
    ax[0].set_title('Original')
    ax[1].imshow(im_us, cmap='gray')
    ax[1].set_title('Original with missing pixels')
    ax[2].imshow(reconstruction_l1, cmap="gray")
    ax[2].set_title('l1 - PSNR = {:.2f}\n SSIM  = {:.2f} - Time: {:.2f}s'.format(psnr_l1, ssim_l1, t_l1))
    im = ax[3].imshow(abs(image - reconstruction_l1), cmap="inferno", vmax=.05)
    # Plot the colorbar
    divider = make_axes_locatable(ax[3])
    cax = divider.append_axes('right', size='5%', pad=0.05)
    fig.colorbar(im, cax=cax, orientation='vertical');
    [axi.set_axis_off() for axi in ax.flatten()]
    plt.show()
    # visualize the reconstructed images and the error maps for tv
    fig, ax = plt.subplots(1, 4, figsize=(15, 5))
    ax[0].imshow(image, cmap='gray')
    ax[0].set_title('Original')
    ax[1].imshow(im_us, cmap='gray')
    ax[1].set_title('Original with missing pixels')
    ax[2].imshow(reconstruction_tv, cmap="gray")
    ax[2].set_title('tv - PSNR = {:.2f}\n SSIM  = {:.2f} - Time: {:.2f}s'.format(psnr_tv, ssim_tv, t_tv))
    im = ax[3].imshow(abs(image - reconstruction_tv), cmap="inferno", vmax=.05)
    # Plot the colorbar
    divider = make_axes_locatable(ax[3])
    cax = divider.append_axes('right', size='5%', pad=0.05)
    fig.colorbar(im, cax=cax, orientation='vertical');
    [axi.set_axis_off() for axi in ax.flatten()]
    plt.show()
