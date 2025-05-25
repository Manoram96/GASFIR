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

@njit(parallel=True, fastmath=False, cache=True)
def find_zero_crossings(X: npt.NDArray[np.float64], Y: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Find all the zero crossings: y(x) = 0.

    Args:
        X: A 1D float array of x-values sorted in ascending order;
           the array may not have identical elements
        Y: A float array of the same shape as X

    Returns:
        Array of x-values where the linearly interpolated function y(x)
        has zero values (an empty list if there are no zero crossings)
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

@njit(parallel=True, fastmath=False, cache=True)
def find_extrema_positions(X: npt.NDArray[np.float64], Y: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Find all the extrema of the given function.

    Args:
        X: A 1D float array of x-values sorted in ascending order;
           the array may not have identical elements
        Y: A float array of the same shape as X

    Returns:
        Array of x-values where the linearly interpolated y'(x)
        has zero values (an empty list if there are no such x-values)
    """
    dY_dX = (Y[1:] - Y[:-1]) / (X[1:] - X[:-1])
    return find_zero_crossings(0.5 * (X[1:] + X[:-1]), dY_dX)

@njit()
def meshgrid(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Create a 2D meshgrid.

    Args:
        x: x-coordinates in arbitrary units
        y: y-coordinates in arbitrary units

    Returns:
        Tuple of meshgrid arrays (X, Y) in same units as inputs
    """
    xx = np.empty(shape=(x.size, y.size), dtype=x.dtype)
    yy = np.empty(shape=(x.size, y.size), dtype=y.dtype)
    for j in range(y.size):
        for k in range(x.size):
            xx[k, j] = x[k]
            yy[k, j] = y[j]
    return xx, yy

def get_momentum_grid(div_p: float, div_theta: float, laser_field: LaserField, Ip: float) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Generate momentum grid for calculations.

    Args:
        div_p: Momentum grid division factor
        div_theta: Angular grid division factor
        laser_field: LaserField object
        Ip: Ionization potential in atomic units

    Returns:
        Tuple of (p_grid, Theta_grid, window) where:
            p_grid: Momentum values
            Theta_grid: Angular values
            window: Window function values
    """
    tot_energy = laser_field.get_total_energy(Ip)
    tau_injection = np.diff(laser_field.get_time_interval())[0]
    p_phys_max = np.sqrt(2*3.17*tot_energy)

    dcostheta = 1/(2**2*p_phys_max)/div_theta
    density_theta = int(np.log2(2/dcostheta-1))+1
    length_cos = max(15, int(2**(density_theta))+1)
    Theta_grid = np.linspace(0, np.pi, length_cos)
    intA = laser_field.int_A(laser_field.get_tgrid())
    Int_max = max(max(intA)-min(intA), 1)
    dp = min(10*np.pi/(tau_injection), np.pi/abs(4*Int_max))/div_p
    p_grid = np.unique(np.concatenate((np.arange(0, p_phys_max+dp, dp), 
                                     np.arange(p_phys_max+dp, 2*p_phys_max, dp*8))))
    window = soft_window(p_grid, p_phys_max, 2*p_phys_max)
    return p_grid, Theta_grid, window 