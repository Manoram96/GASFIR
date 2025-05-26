"""Utility functions for GASFIR package.

This module provides utility functions for calculations in the GASFIR package,
including window functions, zero crossing detection, momentum grid generation,
and other helper functions.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import numpy.typing as npt
from numba import njit, prange
from .field_functions import LaserField

@njit()
def soft_window(
    x_grid: npt.NDArray[np.float64],
    x_begin: float,
    x_end: float
) -> npt.NDArray[np.float64]:
    """Compute a soft window function.

    Creates a window function that smoothly transitions from 1 to 0 between
    x_begin and x_end. The window is constant outside this range.

    Args:
        x_grid: Array of x values
        x_begin: Start point of transition
        x_end: End point of transition, can be smaller than x_begin

    Returns:
        Array containing window values at each x point
    """
    window = np.zeros(len(x_grid))
    x_min = min((x_begin, x_end))
    x_max = max((x_begin, x_end))
    
    # Find transition region indices
    u = np.nonzero(x_grid < x_min)[0]
    i1 = min((u[-1] + 1, len(x_grid))) if len(u) > 0 else 0
    u = np.nonzero(x_grid > x_max)[0]
    i2 = u[0] if len(u) > 0 else len(x_grid)
    
    # Compute window values
    if x_begin <= x_end:
        window[:i1] = 1
        if i2 > i1:
            window[i1:i2] = np.cos(
                np.pi/2.0 * (x_grid[i1:i2]-x_min) / (x_max - x_min)
            )**2
    else:
        window[i2:] = 1
        if i2 > i1:
            window[i1:i2] = np.sin(
                np.pi/2.0 * (x_grid[i1:i2]-x_min) / (x_max - x_min)
            )**2
    return window


@njit(parallel=True, fastmath = False,cache = True)
def find_zero_crossings(X, Y):
    """ Find all the zero crossings: y(x) = 0

Parameters
----------
X : a 1D float array of x-values sorted in ascending order;
    the array may not have identical elements;
Y : a float array of the same shape as X;

Returns
-------
out : an array of x-values where the linearly interpolated function y(x)
has zero values (an empty list if there are no zero crossings).
"""
    Z = Y[:-1] * Y[1:]
    out = []
    for i in np.nonzero(Z <= 0)[0]:
        if Z[i] == 0:
            if Y[i] == 0:
                out.append(X[i])
        else:
            # there is a zero crossing between X[i] and X[i+1]
            out.append((X[i]*Y[i+1] - X[i+1]*Y[i]) / (Y[i+1] - Y[i]))
    return np.array(out)


@njit(parallel=True, fastmath = False,cache = True)
def find_extrema_positions(X, Y):
    """ Find all the extrema of the given function

    Parameters
    ----------
    X : a 1D float array of x-values sorted in ascending order;
        the array may not have identical elements;
    Y : a float array of the same shape as X;

    Returns
    -------
    out : an array of x-values where the linearly interpolated y'(x)
    has zero values (an empty list if there are no such x-values).
    """
    dY_dX = (Y[1:] - Y[:-1]) / (X[1:] - X[:-1])
    return find_zero_crossings(0.5 * (X[1:] + X[:-1]), dY_dX)

@njit(parallel=True, fastmath = False,cache = False)
def integrate_oscillating_function_jit(X, f, phi, phase_step_threshold=1e-3):
    r""" The function evaluates \int dx f(x) exp[i phi(x)] using an algorithm
    suitable for integrating quickly oscillating functions.

    Parameters
    ----------
    X: a vector of sorted x-values;
    f: either a vector or a 2D matrix where each column contains
        the values of a function f(x);
    phi: either a vector or a 2D matrix where each column contains
        the values of a complex-valued phase phi(x);
    phase_step_threshold (float): a small positive number; the formula that
        approximates the integration of an oscillating function over a
        small interval contains phi(x+dx)-phi(x) in the denominator;
        this parameter prevents divisions by very small numbers.

    Returns
    -------
    result: a row vector where elements correspond to the columns in
      'f' and 'phi'.
    """
    
    # check that the input data is OK
    assert(X.shape[0] == f.shape[0])
    assert(X.shape[0] == phi.shape[0])
    phi=-1j*phi
    # evaluate the integral(s)
    dx = X[1:] - X[:-1]
    result=np.zeros((f.shape[1]),dtype=np.complex128)
    for i in range(f.shape[1]):
        f1 = f[:-1, i]
        f2 = f[1:, i]
        phi1=phi[1:, i]
        phi2=phi[:-1, i]
        df = f2 - f1
        dphi = phi1-phi2
        Z=np.where(np.abs(dphi).real < phase_step_threshold,  (0.5 * (f1+f2) + 0.125*1j * dphi * df) *np.exp(0.5*1j*(phi1 + phi2)), 1 / dphi**2 * (np.exp(1j * phi1) * (df - 1j*f2*dphi)-(df - 1j*f1*dphi) * np.exp(1j * phi2)))
        result[i]=np.sum(Z*dx)
    return result

### the following are a set of function for an experimental high order oscillating function integral scheme ###
## as of right now, it is not used in the code and remains unoptimized ##
@njit(fastmath = False)
def calculate_c(dx, f, phi):
    a0, a1, a2, a3 = (f[0], f[1], f[2], f[3])
    b0, b1=(phi[0], phi[1])
    c0 = 1 / (2 * dx**5) * (-2 * (6 * a3 + 3 * a2 * dx + (a1 + a3 * b1) * dx**2) + (12 * a3 + 6 * a2 * dx + 2 * (a1 - 5 * a3 * b1) * dx**2 - 6 * (2 * a3 * b0 + a2 * b1) * dx**3 - 2 * (3 * a2 * b0 + b1 * (a1 - 2 * a3 * b1)) * dx**4 + 2 * b1 * (a0 + 6 * a3 * b0 + 2 * a2 * b1) * dx**5 + (6 * a0 * b0 + 9 * a3 * b0**2 + 4 * b1 * (3 * a2 * b0 + a1 * b1)) * dx**6 + (9 * a2 * b0**2 + 4 * b1 * (3 * a1 * b0 + a0 * b1)) * dx**7 + 3 * b0 * (3 * a1 * b0 + 4 * a0 * b1) * dx**8 + 9 * a0 * b0**2 * dx**9) * np.exp(dx**2 * (b1 + b0 * dx)))
    c1 = 1 / dx**4 * (dx * (8 * a2 + 3 * a1 * dx) + 3 * a3 * (5 + b1 * dx**2) - (15 * a3 + 8 * a2 * dx + 3 * (a1 - 4 * a3 * b1) * dx**2 - (15 * a3 * b0 + 8 * a2 * b1) * dx**3 + (-9 * a2 * b0 + 4 * b1 * (-a1 + a3 * b1)) * dx**4 + (-3 * a1 * b0 + 4 * b1 * (3 * a3 * b0 + a2 * b1)) * dx**5 + (3 * a0 * b0 + 9 * a3 * b0**2 + 4 * b1 * (3 * a2 * b0 + a1 * b1)) * dx**6 + (9 * a2 * b0**2 + 4 * b1 * (3 * a1 * b0 + a0 * b1)) * dx**7 + 3 * b0 * (3 * a1 * b0 + 4 * a0 * b1) * dx**8 + 9 * a0 * b0**2 * dx**9) * np.exp(dx**2 * (b1 + b0 * dx)))
    c2 = 1 / (2 * dx**3) * (-20 * a3 - 12 * a2 * dx - 6 * (a1 + a3 * b1) * dx**2 + (6 * dx * (2 * a2 + a1 * dx) + a3 * (20 + 4 * b1**2 * dx**4 + 9 * b0 * dx**3 * (-2 + b0 * dx**3) + 2 * b1 * dx**2 * (-7 + 6 * b0 * dx**3)) + dx**3 * (-6 * a1 * dx * (b1 + b0 * dx) + dx**2 * (a2 + a1 * dx) * (2 * b1 + 3 * b0 * dx)**2 - 2 * a2 * (5 * b1 + 6 * b0 * dx) + a0 * (2 + 4 * b1**2 * dx**4 + 9 * b0**2 * dx**6 + 2 * b1 * dx**2 * (-1 + 6 * b0 * dx**3)))) * np.exp(dx**2 * (b1 + b0 * dx)))
    c3 = a1 + a3 * b1
    c4 = a2
    c5 = a3

    return {'c0': c0, 'c1': c1, 'c2': c2, 'c3': c3, 'c4': c4, 'c5': c5, 'b2': phi[2], 'b3': phi[3]}

#@jit(fastmath = False)
def calculate_expression(dx, b2, c0, c1, c2, c3, c4, c5):
    term1 = 120 * c0 + b2 * (-24 * c1 + b2 * (6 * c2 + b2 * (-2 * c3 + b2 * (c4 - b2 * c5))))
    term3 = 120 * c0 + b2 * (-24 * c1 + b2 * (6 * c2 - 2 * b2 * c3 + b2**2 * c4))
    term4 = -60 * c0 + b2 * (12 * c1 + b2 * (-3 * c2 + b2 * c3))
    term5 = 20 * c0 + b2 * (-4 * c1 + b2 * c2)
    term6 = -5 * c0 + b2 * c1

    d=b2*dx

    return (-term1*np.expm1(d) + np.exp(d) * d * np.polynomial.polynomial.polyval(d, [c0,  term6, term5, term4, term3][::-1], tensor=False))/ b2**6

#@jit(fastmath = False)
def calculate_expression_appx(dx, b2, c0, c1, c2, c3, c4, c5):
    term1 = c5 #* dx
    term2 = 1/2 * (c4 + b2 * c5) #* dx**2
    term3 = 1/6 * (2 * c3 + b2 * (2 * c4 + b2 * c5)) #* dx**3
    term4 = 1/8 * (2 * c2 + b2 * (2 * c3 + b2 * c4)) #* dx**4
    term5 = 1/10 * (2 * c1 + b2 * (2 * c2 + b2 * c3)) #* dx**5
    term6 = 1/12 * (2 * c0 + b2 * (2 * c1 + b2 * c2)) #* dx**6
    term7 = 1/14 * b2 * (2 * c0 + b2 * c1) #* dx**7
    term8 = 1/16 * b2**2 * c0 #* dx**8
    result=np.polynomial.polynomial.polyval(dx, [term8, term7, term6, term5, term4, term3, term2, term1][::-1], tensor=False)
    return result*dx

#@jit(fastmath = False)
def calculate_expression_main(dx, b2, b3, c0, c1, c2, c3, c4, c5):
    s=(np.abs(b2)<=1e-10)
    # print(s.shape)
    result=np.zeros(b2.shape)
    if np.any(s):
        result=calculate_expression_appx(dx, b2, c0, c1, c2, c3, c4, c5)
    s=np.logical_not(s)
    if np.any(s):
        dx, b2, c0, c1, c2, c3, c4, c5=(np.tile(dx, b2.shape[1])[s], b2[s], c0[s], c1[s], c2[s], c3[s], c4[s], c5[s])
        # print(dx.shape, s)
        result[s]=calculate_expression(dx, b2, c0, c1, c2, c3, c4, c5)
        
    return result*np.exp(b3)

def integrate_oscillating_function_splined(X, f, phi, phase_step_threshold=1e-3):
    r""" The function evaluates \int dx f(x) exp[i phi(x)] using an algorithm
    suitable for integrating quickly oscillating functions.

    Parameters
    ----------
    X: a vector of sorted x-values;
    f: either a vector or a matrix where each column contains
        the values of a function f(x);
    phi: either a vector or a matrix where each column contains
        the values of a real-valued phase phi(x);
    phase_step_threshold (float): a small positive number; the formula that
        approximates the integration of an oscillating function over a
        small interval contains phi(x+dx)-phi(x) in the denominator;
        this parameter prevents divisions by very small numbers.

    Returns
    -------
    result: a row vector where elements correspond to the columns in
      'f' and 'phi'.
    """
    # check that the input data is OK
    assert(X.shape[0] == f.shape[0])
    assert(X.shape[0] == phi.shape[0])
    # assert(np.all(np.imag(phi)) == 0)
    # evaluate the integral(s)
    dx= X[1:] - X[:-1]
    #dx = np.append(X[1:] - X[:-1],0.)
    dx=dx[:,None]  #np.tile(dx, (f.shape[1],1)).T
    fR=CubicSpline(X, f.real, bc_type='natural').c
    fI=CubicSpline(X, f.imag, bc_type='natural').c
    f=np.vectorize(complex)(fR,fI)
    phiR=CubicSpline(X, phi.real, bc_type='natural').c
    phiI=CubicSpline(X, phi.imag, bc_type='natural').c
    phi=np.vectorize(complex)(phiR,phiI)
    # print(np.polyval(f, dx)*np.exp(np.polyval(phi, dx)))
    #print(np.sum(np.polyval(f, dx)*np.exp(np.polyval(phi, dx)), axis=0))
    #print(f.shape, phi.shape, dx.shape)
    cDict=calculate_c(dx, f, phi)
    expr=calculate_expression_main(dx, **cDict)
    plt.plot(X[1:], np.cumsum(expr[:,0], axis=0))
    plt.show()
    plt.close()
    Z=np.sum(expr, axis=0)
    return Z
    Z=np.sum(np.where(abs(cDict['b2'])<=1e-3, calculate_expression_appx(dx, **cDict), calculate_expression(dx, **cDict)), axis=0)
    return Z


@njit()
def meshgrid(x, y):
    xx = np.empty(shape=(x.size, y.size), dtype=x.dtype)
    yy = np.empty(shape=(x.size, y.size), dtype=y.dtype)
    for j in range(y.size):
        for k in range(x.size):
            xx[k, j] = x[k]  # change to x[k] if indexing xy
            yy[k, j] = y[j]  # change to y[j] if indexing xy
    return xx, yy

#@njit()
def get_momentum_grid(div_p, div_theta, laser_field, Ip):
    tot_energy=laser_field.get_total_energy(Ip)
    tau_injection=np.diff(laser_field.get_time_interval())[0]
    p_phys_max = np.sqrt(2*3.17*tot_energy)

    dcostheta=1/(2**2*p_phys_max)/div_theta
    density_theta=int(np.log2(2/dcostheta-1))+1
    length_cos=max(15,int(2**(density_theta))+1)
    Theta_grid=np.linspace(0, np.pi, length_cos)
    intA=laser_field.int_A(laser_field.get_tgrid())
    Int_max=max(max(intA)-min(intA),1)
    dp=min(10*np.pi/(tau_injection), np.pi/abs(4*Int_max))/div_p # np.pi/(2*tau_injection*4)
    p_grid=np.unique(np.concatenate((np.arange(0, p_phys_max+dp, dp)
                                            , np.arange(p_phys_max+dp, 2*p_phys_max, dp*8))))
    window = soft_window(p_grid, p_phys_max, 2*p_phys_max)
    return p_grid, Theta_grid, window
