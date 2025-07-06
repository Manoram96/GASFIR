from .kernels import IonProb as IonProbunv
import numpy as np
IonProbV=np.vectorize(IonProbunv, otypes=[float])
def residual_P(params, data_Nadiabatic, uncertainty_Nadiabatic=2, dt=4, dT=0.5):
    """
    Calculate the residuals between the modeled ion probability and the observed data.

    Parameters:
    -----------
    params : dict
        A dictionary of parameters used in the IonProb function.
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
    return(IonProbV(laser_field=data_Nadiabatic.pulses, param_dict=params.valuesdict(), dt=dt, dT=dT)-data_Nadiabatic["Y"])/uncertainty_Nadiabatic
