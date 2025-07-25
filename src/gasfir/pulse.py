import numpy as np
import hashlib
from abc import ABC, abstractmethod
from scipy.interpolate import interp1d
from scipy.integrate import cumulative_trapezoid
from collections import defaultdict
import bisect

class PulseBase(ABC):
    def __init__(self):
        # Cache structure: {grid_hash: {quantity: array}}
        self._cache = {}
        # For partial grid matching: {quantity: (time_points, values)}
        self._interpolators = {}
    
    # Abstract methods that subclasses can implement analytically
    @abstractmethod
    def _compute_e_field(self, t: np.ndarray) -> np.ndarray:
        """Compute electric field E(t)"""
        pass
    
    def _compute_vector_potential(self, t: np.ndarray) -> np.ndarray:
        """Default numerical integration for A(t) = -∫E(t)dt"""
        E = self._compute_e_field(t)
        return -cumulative_trapezoid(E, t, initial=0.0)
    
    def _compute_integral(self, t: np.ndarray) -> np.ndarray:
        """Default numerical integration for I(t) = ∫A(t)dt"""
        A = self._compute_vector_potential(t)
        return cumulative_trapezoid(A, t, initial=0.0)
    
    def _compute_energy(self, t: np.ndarray) -> np.ndarray:
        """Default numerical integration for W(t) = ∫E(t)²dt"""
        E = self._compute_e_field(t)
        return cumulative_trapezoid(E**2, t, initial=0.0)
