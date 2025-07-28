from .kernels import get_diabatic_ionization_probability as get_diabatic_ionization_probabilityunv
from .kernels import get_quasi_static_rate_for_field
import numpy as np
import numpy.typing as npt
import pandas
import lmfit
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
            laser_field=data_Nadiabatic.pulses,
            param_dict=params.valuesdict(),
            dt=dt,
            dT=dT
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
    return (
        np.log(get_quasi_static_rate_for_field(data_QS["field"].to_numpy(), params.valuesdict())) 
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