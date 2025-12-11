import numpy as np
import numpy.typing as npt
from numba import njit
import hashlib
from abc import ABC, abstractmethod
from typing import Tuple
from .utils import FourierTransform, AtomicUnits, get_cummulative_integral_spline
from .cosN_envelope_analytical import cosN_int_A, cosN_int_A2, cosN_int_E2
# import matplotlib.pyplot as plt

def _hash_grid(arr: np.ndarray):
    h = hashlib.sha1(arr.shape[0].to_bytes(8,'little'))
    h.update(arr.dtype.str.encode())
    h.update(arr.tobytes())
    return h.hexdigest()

class Pulse(ABC):
    def __init__(self):
        # Structure: {method_name: {grid_hash: result_array}}
        self._cache = {}

    def _get_from_cache(self, method: str, t: np.ndarray):
        key = _hash_grid(np.ascontiguousarray(t))
        if method not in self._cache:
            self._cache[method] = {}
        if key in self._cache[method]:
            return self._cache[method][key], key
        return None, key

    def _update_cache(self, method: str, key: str, value: float | npt.NDArray[np.float64]):
        #print("updated cache")
        self._cache[method][key] = value

    def get_electric_field(self, t: float | npt.NDArray[np.float64]) -> float | npt.NDArray[np.float64]:
        t = np.ascontiguousarray(t)
        val, key = self._get_from_cache('e_field', t)
        if val is not None:
            return val
        val = self._e_field(t)
        self._update_cache('e_field', key, val)
        return val

    def get_vector_potential(self, t: float | npt.NDArray[np.float64]) -> float | npt.NDArray[np.float64]:
        t = np.ascontiguousarray(t)
        val, key = self._get_from_cache('vpot', t)
        if val is not None:
            return val
        val = self._vector_potential(t)
        self._update_cache('vpot', key, val)
        return val

    def get_cummulative_vector_potential(self, t:float | npt.NDArray[np.float64]) -> float | npt.NDArray[np.float64]:
        t = np.ascontiguousarray(t)
        val, key = self._get_from_cache('intA', t)
        if val is not None:
            return val
        val = self._cummulative_vector_potential(t)
        self._update_cache('intA', key, val)
        return val

    def get_cummulative_vector_potential_squared(self, t: float | npt.NDArray[np.float64]) -> float | npt.NDArray[np.float64]:
        t = np.ascontiguousarray(t)
        val, key = self._get_from_cache('intA2', t)
        if val is not None:
            return val
        val = self._cummulative_vector_potential_squared(t)
        self._update_cache('intA2', key, val)
        return val

    def get_cummulative_electric_field_squared(self, t: float | npt.NDArray[np.float64]) -> float | npt.NDArray[np.float64]:
        t = np.ascontiguousarray(t)
        val, key = self._get_from_cache('intE2', t)
        if val is not None:
            return val
        val = self._cummulative_electric_field_squared(t)
        self._update_cache('intE2', key, val)
        return val
    
    def get_tgrid(self, dt:float=0.25) -> npt.NDArray[np.float64]:
        """Get time grid for the pulse.

        Args:
            dt: Time step in atomic units

        Returns:
            Time grid as a numpy array
        """
        t_min, t_max = self.get_time_interval()
        return np.arange(np.floor(t_min), np.ceil(t_max)+dt, dt)

    def get_fft(self, omega: None | npt.NDArray[np.float64] = None, center_of_pulse: float=None) -> npt.NDArray[np.float64] | Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Get the Fourier transform of the pulse.

        Returns:
            if w0=None:
                Tuple of (frequencies, amplitudes) in atomic 
            if w0 is an array:
                Amplitude at frequency(ies) w0 in atomic units
        """
        tgrid = self.get_tgrid(dt=1)
        vpot = self.get_vector_potential(tgrid)
        if omega is None:
            # Return frequencies and amplitudes
            ft_w, w = FourierTransform(t=tgrid, Y=vpot, a0=center_of_pulse)
            return w, np.transpose(ft_w)[0]
        elif isinstance(omega, np.ndarray):
            return FourierTransform(t=tgrid, Y=vpot, a0=center_of_pulse, omega=omega)

    def get_w_max(self, center_of_pulse: float=None) -> float:
        """Get the maximum angular frequency of the pulse.

        Returns:
            float:
            angular frequency in atomic units
            This corresponds to the maximum photon energy.  
        """
        photon_energy = np.linspace(0, 30, 1000) # eV
        w = photon_energy/AtomicUnits.eV
        ft_w = self.get_fft(omega=w, center_of_pulse=center_of_pulse)
        # plt.plot(w*AtomicUnits.eV, np.abs(ft_w))
        # plt.savefig("fft.png")
        return max(w[np.abs(ft_w) > max(abs(ft_w))/20]) if ft_w.size > 0 else 0.0

    def get_ponderomotive_energy(self) -> float:
        """Calculate ponderomotive energy.

        Returns:
            Ponderomotive energy in atomic units
        """
        Up=0.
        vpot = self.get_vector_potential(self.get_tgrid())
        Up = np.max(vpot)**2 / 4
        return float(Up)

    def get_average_initial_KE_energy(self, Ip: float) -> float:
        """Calculate initial kinetic energy.

        Args:
            Ip: Ionization potential in atomic units

        Returns:
            Initial kinetic energy in atomic units
        """
        w0 = self.get_w0()
        return np.ceil(Ip / w0)*w0-Ip
    
    def get_max_initial_KE_energy(self, Ip: float) -> float:
        """Calculate maximum initial kinetic energy.

        Args:
            Ip: Ionization potential in atomic units

        Returns:
            Maximum initial kinetic energy in atomic units
        """
        w = self.get_w_max()
        return np.ceil(Ip/w)*w-Ip

    def get_total_energy(self, Ip: float) -> float:
        """Calculate total energy.

        Args:
            Ip: Ionization potential in atomic units

        Returns:
            Total energy in atomic units
        """
        return self.get_max_initial_KE_energy(Ip) + self.get_ponderomotive_energy()

    def get_central_wavelength(self) -> float:
        """Get the central wavelength of the pulse.

        Returns:
            Central wavelength in nm
        """
        w0 = self.get_w0()
        au = AtomicUnits()
        return 2*np.pi*au.speed_of_light * au.nm / w0
    
    def get_max_field_strength(self) -> float:
        """Get the maximum electric field strength of the pulse.

        Returns:
            Maximum electric field strength in atomic units
        """
        tgrid = self.get_tgrid()
        e_field = self.get_electric_field(tgrid)
        return np.max(np.abs(e_field))
    
    def get_intensity(self) -> float:
        """Calculate the peak intensity of the pulse.

        Returns:
            Peak intensity in W/cm^2
        """
        e_field = self.get_electric_field(self.get_tgrid())
        return np.max(e_field**2) * 1e15 * 0.02849451308 
    
    # --- Abstract "guts" ---
    @abstractmethod
    def _e_field(self, t:  float | npt.NDArray[np.float64]) -> float | npt.NDArray[np.float64]: 
        """Calculate the electric field at time t."""
        pass

    @abstractmethod
    def _vector_potential(self, t: float | npt.NDArray[np.float64])-> float | npt.NDArray[np.float64]:
        """Calculate the vector potential at time t."""
        pass

    @abstractmethod
    def _cummulative_vector_potential(self, t: npt.NDArray[np.float64])-> npt.NDArray[np.float64]:
        """Calculate the cumulative intregral of vector potential up to time t, starting from -inf(pulse begin)"""
        pass

    @abstractmethod
    def _cummulative_vector_potential_squared(self, t: npt.NDArray[np.float64])-> npt.NDArray[np.float64]:
        """Calculate the cumulative integral of squared vector potential up to time t, starting from -inf(pulse begin)"""
        pass

    @abstractmethod
    def _cummulative_electric_field_squared(self, t:  npt.NDArray[np.float64])-> npt.NDArray[np.float64]:
        """Calculate the cumulative integral of squared electric field up to time t, starting from -inf(pulse begin)""" 
        pass

    @abstractmethod
    def get_w0(self) -> float:
        """Get the central wavelength of the pulse.

        Returns:
            Central wavelength in nm
        """
        pass

    @abstractmethod
    def get_time_interval(self) -> Tuple[float, float]:
        """Get time interval containing the pulse.

        Returns:
            Tuple of (start_time, end_time) in atomic units
        """
        pass

    # --- End of abstract methods ---

class CosNPulse(Pulse):
    def __init__(        self,
        central_wavelength: float,
        peak_intensity: float,
        cep: float,
        FWHM: float,
        envelope_N: int = 8,
        t0: float = 0.0
    ) -> None:
        """Add a new pulse to the field.

        Args:
            central_wavelength: Central wavelength in nm
            peak_intensity: Peak intensity in W/cm^2
            CEP: Carrier-envelope phase in radians
            FWHM: Full width at half maximum in au
            envelope_N: Power of cosine envelope (default: 8)
            t0: Time offset (default: 0.0)
        """
        au = AtomicUnits()
        super().__init__()
        self.w0 = 2*np.pi*au.speed_of_light / (central_wavelength / au.nm) # angular frequency
        self.A0 = np.sqrt(peak_intensity/1e15 * 0.02849451308 / self.w0**2) # amplitude
        self.tau = np.pi*FWHM/(4*np.arccos(2**(-1/(2*envelope_N)))) # last non-zero point of the envelope away from zero
        self.t0 = t0  # time offset
        self.N = envelope_N  # Power of cosine envelope
        self.cep = cep
    
    #@njit(fastmath=True, cache=True)
    def _vector_potential(self, t):
        t=t-self.t0
        return np.where(np.abs(t)<=self.tau,-self.A0 * np.cos(0.5*np.pi*t/self.tau)**self.N * np.sin(self.w0*t-self.cep), 0.)
    
    #@njit(fastmath=True, cache=True)
    def _e_field(self, t):
        t=t-self.t0
        x = self.w0 * t - self.cep
        y = 0.5 * np.pi*t / self.tau
        return np.where(np.abs(t)<=self.tau,self.A0*(np.cos(y))**(self.N-1) * (self.w0*np.cos(x)*np.cos(y) - (self.N*np.pi*np.sin(x)*np.sin(y))/(2.*self.tau)), 0.)

    def _cummulative_vector_potential(self, t):
        return cosN_int_A(t - self.t0, self.A0, self.w0, self.tau, self.cep, self.N)

    def _cummulative_vector_potential_squared(self, t):
        return cosN_int_A2(t - self.t0, self.A0, self.w0, self.tau, self.cep, self.N)

    def _cummulative_electric_field_squared(self, t):
        return cosN_int_E2(t - self.t0, self.A0, self.w0, self.tau, self.cep, self.N)
    
    def get_w0(self)-> float:
        return self.w0
    
    def get_time_interval(self) -> Tuple[float, float]:
        tmin=-self.tau+self.t0
        tmax=self.tau+self.t0
        return (tmin, tmax)

class SumOfPulses(Pulse):
    def __init__(self, pulses: list[Pulse]) -> None:
        """Initialize a sum of multiple pulses.

        Args:
            pulses: List of Pulse instances
        """
        super().__init__()
        self.pulses = pulses

    def _vector_potential(self, t):
        vepot_array = np.asarray([pulse.get_vector_potential(t) for pulse in self.pulses])
        return np.sum(vepot_array, axis=0)
    def _e_field(self, t) :
        e_field_array = np.asarray([pulse.get_electric_field(t) for pulse in self.pulses])
        return np.sum(e_field_array, axis=0)
    def _cummulative_vector_potential(self, t) :
        intA_array = np.asarray([pulse.get_cummulative_vector_potential(t) for pulse in self.pulses])
        return np.sum(intA_array, axis=0)
    def _cummulative_vector_potential_squared(self, t) :
        # since the integral of A^2 is not linear, numerically integrate vector potential squared
        timeGrid = self.get_tgrid(dt=0.125)
        return get_cummulative_integral_spline(t=timeGrid,
            Y=self._vector_potential(timeGrid)**2)(t).astype(np.float64)
    def _cummulative_electric_field_squared(self, t) :
        # since the integral of E^2 is not linear, numerically integrate electric field squared
        timeGrid = self.get_tgrid(dt=0.125)
        return get_cummulative_integral_spline(t=timeGrid,
            Y=self._e_field(timeGrid)**2)(t).astype(np.float64)

    def get_w0(self) -> float:
        return 0

    def get_time_interval(self) -> Tuple[float, float]:
        tmin=0
        tmax=0
        for pulse in self.pulses:
            tmin_tmp, tmax_tmp = pulse.get_time_interval()
            tmin+=tmin_tmp
            tmax+=tmax_tmp
        return (tmin, tmax)

class ConstructPulseFromData(Pulse):
    def __init__(self, *, data_t: npt.NDArray[np.float64], data_E: npt.NDArray[np.float64|np.complex128], desired_peak_intensity: None | float= None, cep_shift: float = 0.0, t0: float = 0.0) -> None:
        """Construct a pulse from given data.

        Args:
            data_t: Time data in atomic units
            data_E: Electric field data in atomic units
            desired_peak_intensity: Desired peak intensity in W/cm^2. 
            cep_shift: Carrier-envelope phase shift in radians (default: 0.0)
            t0: Time offset (default: 0.0)
        Note:
            The data should be in atomic units. If desired_peak_intensity is None, it will be extracted from the data.
            t0 is the time offset such that get_electric_field(t) = E(t-t0).
            cep_shift is applied such that get_electric_field(t) = Re[E(t-t0)*exp(i*cep_shift)].

        """
        super().__init__()
        self.data_t = np.ascontiguousarray(data_t)
        self.data_E = np.ascontiguousarray(data_E)
        self.field_spline = get_cummulative_integral_spline(t=self.data_t, Y=self.data_E)
        self.desired_peak_intensity=desired_peak_intensity
        self.cep_shift = cep_shift
        self.t0 = t0
    def _e_field(self, t) :
        """Calculate the electric field at time t."""
        result = self.field_spline(t - self.t0).astype(np.float64)
        if self.desired_peak_intensity is not None:
            E0=np.sqrt(self.desired_peak_intensity / 1e15 * 0.02849451308 )
            result = result * E0 / max(abs(result))
        return np.real(result * np.exp(1j * self.cep_shift))
    def _vector_potential(self, t) :
        """Calculate the vector potential at time t."""
        # time grid with 0.125 au step 
        timeGrid = self.get_tgrid(dt=0.125)
        # calculate cumulative integral of the electric field
        return get_cummulative_integral_spline(t=timeGrid, Y=self._e_field(timeGrid))(t - self.t0).astype(np.float64)
    def _cummulative_vector_potential(self, t: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Calculate the cumulative integral of vector potential up to time t, starting from -inf (pulse begin)."""
        timeGrid = self.get_tgrid(dt=0.125)
        return get_cummulative_integral_spline(t=timeGrid, Y=self._vector_potential(timeGrid))(t - self.t0).astype(np.float64)
    def _cummulative_vector_potential_squared(self, t: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Calculate the cumulative integral of squared vector potential up to time t, starting from -inf (pulse begin)."""
        timeGrid = self.get_tgrid(dt=0.125)
        return get_cummulative_integral_spline(t=timeGrid, Y=self._vector_potential(timeGrid)**2)(t - self.t0).astype(np.float64)
    def _cummulative_electric_field_squared(self, t: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Calculate the cumulative integral of squared electric field up to time t, starting from -inf (pulse begin)."""
        timeGrid = self.get_tgrid(dt=0.125)
        return get_cummulative_integral_spline(t=timeGrid, Y=self._e_field(timeGrid)**2)(t - self.t0).astype(np.float64)
    
def fwhmOC_to_fwhmAU(fwhmOC, wavel):
    return fwhmOC*wavel/299792458/2.418884328*10**8

def create_pulse(wavel, intens, cep, fwhmCyc, N=8):
    """Create a cos8 pulse with specified parameters.

    Args:
        wavel: Central wavelength in nm
        intens: Peak intensity in W/cm^2
        cep: Carrier-envelope phase in radians
        fwhmCyc: Full-width at half-maximum in optical cycles
        N: Envelope parameter for CosNPulse

    Returns:
        Pulse: An instance of the CosNPulse class with the specified parameters.
    """
    fwhmAU = fwhmOC_to_fwhmAU(fwhmCyc, wavel)
    return CosNPulse(wavel, intens, cep, fwhmAU, N)

def ret_pulse_from_pandas_table(data, N=8):
    """Create a list of Pulse objects from a pandas dataframe."""
    pulses=[]
    if "FWHM_OC" in data:
        for dat in data.iterrows():
            dat=dat[1]
            pulses.append(create_pulse(wavel=dat.wavel, intens=dat.intens, cep=dat.cep, fwhmCyc=dat.FWHM_OC, N=N))   
        return pulses
    elif "fwhmau" in data:
        for dat in data.iterrows():
            dat=dat[1]
            pulse = CosNPulse(central_wavelength=dat.wavel, peak_intensity=dat.intens, cep=dat.cep, FWHM=dat.fwhmau, envelope_N=N)
            pulses.append(pulse)   
        return pulses
    else:
        raise ValueError("The dataframe does not contain the required columns. Try modifying dataFrame or ret_pulse_from_pandas_table function to correctly inherit pulse duration")
