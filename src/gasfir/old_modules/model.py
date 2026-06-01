import numpy as np
from lmfit import Model

from . import kernels as kern
from .pulse import PulseBase, create_pulse

get_diabatic_ionization_probability = np.vectorize(
    kern.get_diabatic_ionization_probability
)
get_diabatic_ionization_rate = np.vectorize(
    kern.get_diabatic_ionization_rate, otypes=[np.ndarray]
)


def model_unified(params, data, function=None):
    from src.gasfir.field_functions import LaserField

    try:
        params = params.valuesdict()
    except:
        params = params
        # print("params has no valuesdict method")
        # print("assuming it is already a dictionary")
    model = 0  # np.zeros(data.Y.shape)
    if function is None:
        if type(data.Function_to_fit) is not str:
            Function_to_fit = data.Function_to_fit.to_numpy()
            model = np.zeros(Function_to_fit.shape)
    else:
        Function_to_fit = np.repeat(function, len(data))

    if np.any(Function_to_fit == "Log_QSRate"):
        model = np.log(
            kern.get_quasi_static_rate_for_field(
                data.field.to_numpy(), param_dict=params
            )
        )
    elif np.any(Function_to_fit == "QSRate"):
        model = kern.get_quasi_static_rate_for_field(
            data.field.to_numpy(), param_dict=params
        )
    else:
        pulses = data.pulses
        if np.any(Function_to_fit == "Kernel"):
            model = kern.Kernel_jit(data.t, data.T, pulses, param_dict=params)
        if np.any(Function_to_fit == "get_diabatic_ionization_rate"):
            model = get_diabatic_ionization_rate(
                data.t, pulses, param_dict=params, dT=0.25
            )
        if np.any(Function_to_fit == "get_diabatic_ionization_probability"):
            # print(e0, a0, a1, b0, b1, b2, c2, p1, d1, Ip, αPol)
            model = get_diabatic_ionization_probability(
                pulses, param_dict=params, dt=2, dT=0.5, filterTreshold=0.0
            )
    # print(model)
    return np.nan_to_num(model)


def model_calc_diabatic_Probabilty(
    central_wavelength,
    peak_intensity,
    CEP,
    fwhmCyc,
    a0,
    a5,
    a6,
    a4,
    t4,
    t5,
    a2,
    a3,
    a1,
    αPol,
    E_g,
):
    pulse = create_pulse_vec(central_wavelength, peak_intensity, CEP, fwhmCyc)
    params = {
        "a0": a0,
        "a5": a5,
        "a6": a6,
        "a4": a4,
        "t4": t4,
        "t5": t5,
        "a2": a2,
        "a3": a3,
        "a1": a1,
        "αPol": αPol,
        "E_g": E_g,
    }
    return get_diabatic_ionization_probability(
        pulse, param_dict=params, dt=2, dT=0.5, filterTreshold=0.0
    )


Pmodel = Model(
    model_calc_diabatic_Probabilty,
    independent_vars=["central_wavelength", "peak_intensity", "CEP", "fwhmCyc"],
    param_names=["a0", "a5", "a6", "a4", "t4", "t5", "a2", "a3", "a1", "αPol", "E_g"],
)


def model_calc_diabatic_Rate(
    central_wavelength,
    peak_intensity,
    CEP,
    fwhmCyc,
    a0,
    a5,
    a6,
    a4,
    t4,
    t5,
    a2,
    a3,
    a1,
    αPol,
    E_g,
):
    pulse = create_pulse_vec(central_wavelength, peak_intensity, CEP, fwhmCyc)
    params = {
        "a0": a0,
        "a5": a5,
        "a6": a6,
        "a4": a4,
        "t4": t4,
        "t5": t5,
        "a2": a2,
        "a3": a3,
        "a1": a1,
        "αPol": αPol,
        "E_g": E_g,
    }
    return get_diabatic_ionization_rate(pulse, param_dict=params, dT=0.25)


Rmodel = Model(
    model_calc_diabatic_Rate,
    independent_vars=["central_wavelength", "peak_intensity", "CEP", "fwhmCyc"],
    param_names=["a0", "a5", "a6", "a4", "t4", "t5", "a2", "a3", "a1", "αPol", "E_g"],
)


def add_pulses(dat):
    tmpObj = LaserField()
    tmpObj.add_pulse(
        central_wavelength=dat.wavel,
        peak_intensity=dat.intens,
        CEP=dat.cep,
        FWHM=dat.fwhmau,
    )
    return tmpObj


def create_pulse(wavel, intens, cep, fwhmCyc):
    tmpObj = LaserField()
    fwhmAU = fwhmOC_to_fwhmAU(fwhmCyc, wavel)
    tmpObj.add_pulse(
        central_wavelength=wavel, peak_intensity=intens, CEP=cep, FWHM=fwhmAU
    )
    return tmpObj


create_pulse_vec = np.vectorize(create_pulse, otypes=[LaserField])


def fwhmOC_to_fwhmAU(fwhmOC, wavel):
    return fwhmOC * wavel / 299792458 / 2.418884328 * 10**8


def Huber_loss(data, fit, uncertainty, delta=1.0):
    """Huber loss function for robust regression.
    Args:
        data (array): The observed data.
        fit (array): The predicted data.
        delta (float): The threshold parameter.
    Returns:
        float: The Huber loss value.
    """
    residual = (data - fit) / uncertainty
    condition = np.abs(residual) < delta
    loss = np.where(
        condition, 0.5 * residual**2, delta * (np.abs(residual) - 0.5 * delta)
    )
    return loss


def residuals(
    params,
    data_Nadiabatic=None,
    uncertainty_Nadiabatic=None,
    data_QS=None,
    uncertainty_QS=None,
):
    """this function will calculate the residuals automatically providing the right input data for a given function
    prams is a special object that allows manipulation of fit parameters, including fixing them and providing a mathematical expression based on another new parameter

    Args:
        params (lmfit.Parameters()): a dictionary like object containing all information about the fit parameters like bounds, initial guess, fixed mathematical expressions etc.
        x (an array of dictionaryies of lenght(data)): contains all input data relevant for obtaining data given parameters
        data (a 1d array of numbers with corresponding x): the data can combine numbers from different funcitons as long as the corresponding x is the same
        uncertainty (array, len(data)): to be used to weight the dataset according to needs
    """
    res_QS = [0.0]
    res_Nad = [0.0]
    # if data_Nadiabatic is not None:
    #     res_Nad= (model_unified(params, data_Nadiabatic)-data_Nadiabatic.Y.to_numpy())/uncertainty_adiabatic
    # if data_QS is not None:
    #     res_QS= (model_unified(params, data_QS)-data_QS.Y.to_numpy())/uncertainty_QS

    if data_Nadiabatic is not None:
        # res_Nad = Huber_loss(data_Nadiabatic.Y.to_numpy(), model_unified(params, data_Nadiabatic), uncertainty_Nadiabatic)
        res_Nad = (
            model_unified(params, data_Nadiabatic) - data_Nadiabatic.Y.to_numpy()
        ) / uncertainty_Nadiabatic  # /data_Nadiabatic.Y.to_numpy()
    if data_QS is not None:
        # res_QS = Huber_loss(data_QS.Y.to_numpy(), model_unified(params, data_QS), uncertainty_QS)
        res_QS = (
            model_unified(params, data_QS) - data_QS.Y.to_numpy()
        ) / uncertainty_QS  # /data_QS.Y.to_numpy()
    return np.concatenate((res_QS, res_Nad))
