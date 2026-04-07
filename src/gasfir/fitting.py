from .kernels import get_diabatic_ionization_probability as get_diabatic_ionization_probabilityunv
from .kernels import get_quasi_static_rate_for_field
from .kernels import KernelParams, get_diabatic_ionization_probability_batch, precompute_pulse_batch
import numpy as np
import numpy.typing as npt
import pandas
import lmfit

def ret_residual_function(
    data_Nadiabatic: pandas.DataFrame,
    uncertainty_Nadiabatic: npt.NDArray[np.float64] | float = 5e-2,
    data_QS: npt.NDArray[np.float64] | bool = None,
    uncertainty_QS: npt.NDArray[np.float64] | float = 5e-2,
    dt: float = 2,
    dT: float = 0.5,
    ret_electron_density: bool = False
    ) -> np.ndarray:
    """
    This function runs once for given dataset
    It pre-computes the heavy math, locks it in memory, and returns the 
    actual residual function that lmfit will call repeateadly.
    """
    print("Initializing Optimization Engine...")
    
    # 1. Run the heavy pre-computation ONCE
    pulse_list = data_Nadiabatic.pulses.tolist()
    precomputed_tuple = precompute_pulse_batch(pulse_list, dt, dT)
    
    # 2. Extract the target Y values so we don't query the DataFrame in the loop
    target_y = data_Nadiabatic["Y"].values

    def residual_P(params):
        param_dict = params.valuesdict()
        # Unpack params safely
        valid_keys = KernelParams._fields
        filtered_dict = {k: v for k, v in param_dict.items() if k in valid_keys}
        kernel_params = KernelParams(**filtered_dict)
        probs = get_diabatic_ionization_probability_batch(kernel_params, precomputed_tuple, ret_electron_density)
        # Return normalized residuals
        return (probs - target_y) / uncertainty_Nadiabatic
    
    print("returning a residual function that only needs params as input")
    if data_QS is None:
        print("just diabatic probabilties used as input ")
        return residual_P
    else:
        print("concatinating diabatic and static residuals")
        field_ar = data_QS["field"].to_numpy()
        QS_y = data_QS["Y"].to_numpy()
        def residuals_concat_NA_QS(params):
            param_dict = params.valuesdict()
            rate_qs = get_quasi_static_rate_for_field(field_ar, param_dict)
            if np.any(rate_qs<=0): res_qs = np.full_like(QS_y, np.inf)/ uncertainty_QS
            else: res_qs = (np.log(rate_qs) - QS_y) / uncertainty_QS
            return np.concatenate((residual_P(params), res_qs))
        return residuals_concat_NA_QS


get_diabatic_ionization_probabilityV=np.vectorize(get_diabatic_ionization_probabilityunv, otypes=[float])
def residual_P(
    params: lmfit.Parameters,
    data_Nadiabatic: pandas.DataFrame,
    uncertainty_Nadiabatic: npt.NDArray[np.float64] | float = 5e-2,
    dt: float = 2,
    dT: float = 0.5
    ) -> np.ndarray:
    """
    Calculate the residuals between the modeled ion probability and the observed data.

    Parameters:
    -----------
    params : dict
        A dictionary of parameters used in the get_diabatic_ionization_probability function.
    data_Nadiabatic : pandas.DataFrame {"Y": ..., "pulses": ...}
        A DataFrame containing the laser field pulses and observed Y values.
    uncertainty_Nadiabatic : float, optional
        The uncertainty associated with the observed data. Can be used to weight datapoints. Default is 5%.
    dt : float, optional
        Time step for the calculation. Default is 2.
    dT : float, optional
        Temperature step for the calculation. Default is 0.5.

    Returns:
    --------
    numpy.ndarray
        The residuals calculated as the difference between the modeled ion probability 
        and the observed Y values, normalized by the uncertainty.
    """
    return (
        get_diabatic_ionization_probabilityV(
            pulse=data_Nadiabatic.pulses,
            param_dict=params.valuesdict(),
            dt=dt,
            dT=dT
        ) - data_Nadiabatic["Y"]
    ) / uncertainty_Nadiabatic

def residual_electronDensity(
    params: lmfit.Parameters,
    data_Nadiabatic: pandas.DataFrame,
    uncertainty_Nadiabatic: npt.NDArray[np.float64] | float = 5e-2,
    dt: float = 2,
    dT: float = 0.5
    ) -> np.ndarray:
    """
    Calculate the residuals between the modeled ion probability and the observed data.

    Parameters:
    -----------
    params : dict
        A dictionary of parameters used in the get_diabatic_ionization_probability function.
    data_Nadiabatic : pandas.DataFrame {"Y": ..., "pulses": ...}
        A DataFrame containing the laser field pulses and observed Y values.
    uncertainty_Nadiabatic : float, optional
        The uncertainty associated with the observed data. Can be used to weight datapoints. Default is 5%.
    dt : float, optional
        Time step for the calculation. Default is 2.
    dT : float, optional
        Temperature step for the calculation. Default is 0.5.

    Returns:
    --------
    numpy.ndarray
        The residuals calculated as the difference between the modeled ion probability 
        and the observed Y values, normalized by the uncertainty.
    """
    return (
        get_diabatic_ionization_probabilityV(
            pulse=data_Nadiabatic.pulses,
            param_dict=params.valuesdict(),
            dt=dt,
            dT=dT, 
            ret_electron_density=True
        ) - data_Nadiabatic["Y"]
    ) / uncertainty_Nadiabatic

def residual_QS(
    params: lmfit.Parameters,
    data_QS: pandas.DataFrame,
    uncertainty_QS: npt.NDArray[np.float64] | float = 5e-2
    ) -> np.ndarray:
    """
    Calculate the residuals between the modeled ionization rates and the observed data.

    Parameters:
    -----------
    params : lmfit.Parameters
        Parameters used in the get_quasi_static_rate_for_field function.
    data_QS : pandas.DataFrame {"field": ..., "Y": ...}
        A DataFrame containing the laser field strengths and observed Y values (log of rate).
    uncertainty_QS : float, optional
        The uncertainty associated with the observed data. Default is 5%.

    Returns:
    --------
    numpy.ndarray
        The residuals calculated as the difference between the modeled ionization rates 
        and the observed Y values, normalized by the uncertainty.
    """
    rate=get_quasi_static_rate_for_field(data_QS["field"].to_numpy(), params.valuesdict())
    if np.any(rate<=0):
        return np.full_like(data_QS["Y"], np.inf)/ uncertainty_QS
    return (
        np.log(rate) 
        - data_QS["Y"]
    ) / uncertainty_QS

def get_residuals_concat_QS_NA(
    params: lmfit.Parameters,
    data_Nadiabatic: pandas.DataFrame,
    uncertainty_Nadiabatic: float,
    data_QS: pandas.DataFrame,
    uncertainty_QS: npt.NDArray[np.float64] | float = 5e-2,
    dt: float = 2,
    dT: float = 0.5
    ) -> np.ndarray:
    """
    Concatenate the residuals from the Nadiabatic and Quasi-Static models.

    Parameters:
    -----------
    params : lmfit.Parameters
        Parameters used in the get_diabatic_ionization_probability function.
    data_Nadiabatic : pandas.DataFrame {"Y": ..., "pulses": ...}
        A DataFrame containing the laser field pulses and observed Y values for the Nadiabatic model.
    uncertainty_Nadiabatic : float
        The uncertainty associated with the observed data for the Nadiabatic model.
    data_QS : pandas.DataFrame {"field": ..., "Y": ...}
        A DataFrame containing the laser field strengths and observed log of rates values for the Quasi-Static
    uncertainty_QS : float
        The uncertainty associated with the observed data for the Quasi-Static model.
    dt : float, optional
        Time step for the calculation. Default is 2.
    dT : float, optional
        Temperature step for the calculation. Default is 0.5.

    Returns:
    --------
    numpy.ndarray
        The concatenated residuals from both models.
    """
    return np.concatenate((
        residual_P(params, data_Nadiabatic, uncertainty_Nadiabatic, dt, dT),
        residual_QS(params, data_QS, uncertainty_QS)
    ))