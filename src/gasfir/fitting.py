from .kernels import get_diabatic_ionization_probability as get_diabatic_ionization_probabilityunv
from gasfir import get_quasi_static_rate_for_field
import numpy as np
get_diabatic_ionization_probabilityV=np.vectorize(get_diabatic_ionization_probabilityunv, otypes=[float])
def residual_P(params, data_Nadiabatic, uncertainty_Nadiabatic=2, dt=2, dT=0.5):
    """
    Calculate the residuals between the modeled ion probability and the observed data.

    Parameters:
    -----------
    params : dict
        A dictionary of parameters used in the get_diabatic_ionization_probability function.
    data_Nadiabatic : pandas.DataFrame, optional
        A DataFrame containing the laser field pulses and observed Y values. 
        Default is None.
    uncertainty_Nadiabatic : float, optional
        The uncertainty associated with the observed data. Default is 1.

    Returns:
    --------
    numpy.ndarray
        The residuals calculated as the difference between the modeled ion probability 
        and the observed Y values, normalized by the uncertainty.
    """
    return(get_diabatic_ionization_probabilityV(laser_field=data_Nadiabatic.pulses, param_dict=params.valuesdict(), dt=dt, dT=dT)-data_Nadiabatic["Y"])/uncertainty_Nadiabatic

def residual_QS(params, data_QS, uncertainty_QS=2):
    """
    Calculate the residuals between the modeled ionization rates and the observed data.

    Parameters:
    -----------
    params : dict
        A dictionary of parameters used in the get_diabatic_ionization_probability function.
    data_QS : pandas.DataFrame
        logaritmic scale of ionization rates at given field strength
    uncertainty_QS : float, optional
        The uncertainty associated with the observed data. Default is 1.

    Returns:
    --------
    numpy.ndarray
        The residuals calculated as the difference between the modeled ionization rates 
        and the observed Y values, normalized by the uncertainty.
    """
    return np.log(get_quasi_static_rate_for_field(data_QS["field"].to_numpy(), params.valuesdict())) - data_QS["Y"] / uncertainty_QS

def get_residuals_concat_QS_NA(params, data_Nadiabatic, uncertainty_Nadiabatic, data_QS, uncertainty_QS, dt=2, dT=0.5):
    """
    Concatenate the residuals from the Nadiabatic and Quasi-Static models.

    Parameters:
    -----------
    params : dict
        A dictionary of parameters used in the get_diabatic_ionization_probability function.
    data_Nadiabatic : pandas.DataFrame
        A DataFrame containing the laser field pulses and observed Y values for the Nadiabatic model.
    uncertainty_Nadiabatic : list[float]
        The uncertainty associated with the observed data for the Nadiabatic model. Default is 1.
    data_QS : pandas.DataFrame
        logaritmic scale of ionization rates at given field strength
    uncertainty_QS : list[float]
        The uncertainty associated with the observed data for the Quasi-Static model    
    Returns:
    --------
    numpy.ndarray
        The concatenated residuals from both models.
    """
    return np.concatenate((residual_P(params, data_Nadiabatic, uncertainty_Nadiabatic), 
                           residual_QS(params, data_QS, uncertainty_QS)))