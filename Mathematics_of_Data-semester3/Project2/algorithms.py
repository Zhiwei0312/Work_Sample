import time
import numpy as np
from random import randint

from utils import print_end_message, print_start_message, print_progress

def ista(fx, gx, gradfx, proxg, params):
    method_name = 'ISTA'
    print_start_message(method_name)

    tic = time.time()
# modified here: 'maxit' --> 'maxit_determ'
    run_details = {'X_final': None, 'conv': np.zeros(params['maxit'] + 1)}
    run_details['conv'][0] = fx(params['x0']) + params['lambda'] * gx(params['x0'])


    x = params['x0']
    alpha = 1/params['Lips']
    for k in range(params['maxit']):
        x = proxg(x - gradfx(x) * alpha, alpha * params['lambda'])
        run_details['conv'][k+1] = fx(x) + params['lambda'] * gx(x)

        if k % params['iter_print'] == 0:
            print_progress(k, params['maxit'], run_details['conv'][k+1], fx(x), gx(x))
    # modified above, maxit -- maxit_determ, k --> k+1

    run_details['X_final'] = x

    print_end_message(method_name, time.time() - tic)
    return run_details




def fista(fx, gx, gradfx, proxg, params):
    if params['restart_fista']:
        method_name = 'FISTA-RESTART'
    else:
        method_name = 'FISTA'
    print_start_message(method_name)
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

        x_next = proxg(y - gradfx(y) * alpha, alpha * params['lambda'])
        if params['restart_fista'] and gradient_scheme_restart_condition(x, x_next, y):
            t_next = 1.0
            y_next = x
            x_next = proxg(y - gradfx(y) * alpha, alpha * params['lambda'])
        else:
            t_next = (1 + np.sqrt(1 + 4 * t**2))/2
            y = x_next + (t-1) * (x_next - x)/t_next
            
        t = t_next
        x = x_next
        # record convergence
        # modified here: run_details['conv'][k] = fx() + lmbd * gx()
        run_details['conv'][k+1] = fx(x) + params['lambda'] * gx(x)
        if k % params['iter_print'] == 0:
            print_progress(k, params['maxit'], run_details['conv'][k+1], fx(x), gx(x))

    run_details['X_final'] = x

    print_end_message(method_name, time.time() - tic)
    return run_details




def gradient_scheme_restart_condition(X_k, X_k_next, Y_k):

    grd = Y_k - X_k_next
    direction = X_k_next - X_k
    if np.trace(np.dot(np.transpose(grd),direction)) >0:
        return True
    else:
        return False






def prox_sg(fx, gx, stocgradfx, proxg, params):
    method_name = 'PROX-SG'
    print_start_message(method_name)

    tic = time.time()


    run_details = {'X_final': None, 'conv': np.zeros(params['maxit'] + 1)}
    run_details['conv'][0] = fx(params['x0']) + params['lambda'] * gx(params['x0'])


    x = params['x0']
    x_t = 0
    step_t = 0
    for k in range(params['maxit']):
        alpha = params['stoch_rate_regime'](k)
        x = proxg(x - alpha * stocgradfx(x, params['minib_size']),alpha * params['lambda'])
        x_t = x_t +alpha * x
        step_t = step_t + alpha


        run_details['conv'][k+1] = fx(x_t/step_t) + params['lambda'] * gx(x_t/step_t)

        if k % params['iter_print'] == 0:
            print_progress(k, params['maxit'], run_details['conv'][k+1], fx(x_t/step_t), gx(x_t/step_t))

    run_details['X_final'] = x

    print_end_message(method_name, time.time() - tic)
    return run_details
