# load dataframes and with their corresponding LaserField objects
%load_ext autoreload
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.rcParams['figure.dpi'] = 600
from gasfir import get_diabatic_ionization_probability, get_parameters
from gasfir import ret_pulse_from_pandas_table
get_dip = np.vectorize(get_diabatic_ionization_probability)

SFA_params= get_parameters("H_SFA")
print("SFA_params", f"{SFA_params['a0']:.2f}  & {SFA_params['a1']:.2f} &{SFA_params['a2']:.2f} &{SFA_params['a3']:.2f} &{SFA_params['a4']:.2f} \\")

tRecX_params = get_parameters("H_diabatic")
print("TDSE_params", f"{tRecX_params['a0']:.2f}  & {tRecX_params['a1']:.2f} &{tRecX_params['a2']:.2f} &{tRecX_params['a3']:.2f} &{tRecX_params['a4']:.2f} \\")

def set_size(width_pt, fraction=1., subplots=(1, 1)):
    """Set figure dimensions to sit nicely in our document.

    Parameters
    ----------
    width_pt: float
            Document width in points
    fraction: float, optional
            Fraction of the width which you wish the figure to occupy
    subplots: array-like, optional
            The number of rows and columns of subplots.
    Returns
    -------
    fig_dim: tuple
            Dimensions of figure in inches
    """
    # Width of figure (in pts)
    fig_width_pt = width_pt * fraction
    # Convert from pt to inches
    inches_per_pt = 1 / 72.27

    # Golden ratio to set aesthetic figure height
    golden_ratio = (5**.5 - 1) / 2

    # Figure width in inches
    fig_width_in = fig_width_pt * inches_per_pt
    # Figure height in inches
    fig_height_in = fig_width_in * golden_ratio * (subplots[0] / subplots[1])

    return (fig_width_in, fig_height_in)

def sci_notation_base_power(number, sig_fig=2):
    ret_string = "{0:.{1:d}e}".format(number, sig_fig)
    a, b = ret_string.split("e")
    # remove leading "+" and strip leading zeros
    a = a.rstrip("0").rstrip(".")
    b = int(b)
    return (a,b)

import matplotlib.pyplot as plt
import scienceplots
from scipy.interpolate import make_interp_spline

plt.style.use(['science', 'ieee', 'bright'])

# Create subplots
fig, axs = plt.subplots(2, 1, sharex=True, figsize=set_size(469.755, fraction=0.5, subplots=(2, 1)))
fig.subplots_adjust(hspace=0.02)
axs[1].set_xlabel(r'central wavelength ({\textmu}m)')
axs[0].set_ylabel(r'$P_\mathrm{SFA}$')
axs[1].set_ylabel(r'$P_\mathrm{TDSE}$')

def plot_data(ax, data, color, label_prefix, params):
    data = data.sort_values(by='wavel')
    data_fit=pd.DataFrame({'wavel': np.arange(data.wavel.min(), min(data.wavel.max(),1200)+10, 10), 'intens': data.intens.iloc[0], 'FWHM_OC': data.FWHM_OC.iloc[0], 'cep': data.cep.iloc[0]})
    data_fit["pulses"] = ret_pulse_from_pandas_table(data_fit)
    data_fit["Y"]= get_dip(data_fit.pulses, params)
    data_fit=data_fit.sort_values(by='wavel')
    X_Y_Spline = make_interp_spline(data_fit.wavel.to_numpy(),data_fit["Y"].to_numpy(), k=3)  # Cubic spline interpolation
    x=np.linspace(data_fit.wavel.min(), data_fit.wavel.max(), 1000)
    a,p=label_prefix
    ax.plot(x/1000, X_Y_Spline(x), color=color, label=rf'$I = {a}\times 10^{{{p}}}\, \mathrm{{W  cm^{{-2}}}}$')#, '-'
    used_for_fit = data[data.Used_for_fit == True]
    data_validation_point=data[(data.wavel%20==0) & (data.Used_for_fit==False)]
    ax.plot(data_validation_point.wavel/1000, data_validation_point.Y, "o", color=color, markersize=1, alpha=0.6)#, label=f'{label_prefix} validation data' , markerfacecolor='white'
    ax.plot(used_for_fit.wavel/1000, used_for_fit.Y, 'D', color=color, markersize=0.7)#, label=f'{label_prefix} used for fit' , markerfacecolor='none'
    return data_fit

SFA_save=pd.read_csv('fig1a.csv')
SFA_GASFIR_pred=[]
for intensity, color in [(0.8e14, 'C0'), (1.e14, 'C1'), (1.5e14, 'C2')]: #, (1.25e14, 'red')
    data = SFA_save[(SFA_save.intens == intensity) & (SFA_save.FWHM_OC == 2) & (SFA_save.cep == 0)].sort_values(by='wavel')
    data.drop_duplicates(inplace=True, subset=['wavel', 'intens', 'FWHM_OC', 'cep'], ignore_index=True)
    SFA_GASFIR_pred.append(plot_data(axs[0], data, color, sci_notation_base_power(intensity), params=SFA_params))
pd.concat(SFA_GASFIR_pred).drop(columns=["pulses"]).to_csv('fig1a_GASFIR.csv')


tRecX_save=pd.read_csv('fig1b.csv')
TDSE_GASFIR_pred=[]
for intensity, color in [(0.8e14, 'C0'), (1.e14, 'C1'), (1.5e14, 'C2')]: #(1.2e14, 'red')]:
    data = tRecX_save[(tRecX_save.intens == intensity) & (tRecX_save.FWHM_OC == 2) & (tRecX_save.cep == 0)].sort_values(by='wavel')
    data.drop_duplicates(inplace=True, subset=['wavel', 'intens', 'FWHM_OC', 'cep'], ignore_index=True)
    TDSE_GASFIR_pred.append(plot_data(axs[1], data, color, sci_notation_base_power(intensity), params=tRecX_params))
pd.concat(TDSE_GASFIR_pred).drop(columns=["pulses"]).to_csv('fig1b_GASFIR.csv')

# Add legends
axs[0].legend(fancybox=True, frameon=True, fontsize=7)#handlelength=0, handletextpad=1,
axs[1].legend(handles=[
                      plt.Line2D([], [], marker='D', color='black', markersize=2, linestyle='None', label='input data'), # , markerfacecolor='none'
                      plt.Line2D([], [], marker='o', color='black', markersize=1.4, alpha=0.6, linestyle='None', label='validation data')], 
               fancybox=True, frameon=True, fontsize=7, loc='right', bbox_to_anchor=(1.0, 0.55))#handlelength=0, handletextpad=1,#, markerfacecolor='white'
# add subplot labels
axs[0].text(0.01, 0.98, '(a)', transform=axs[0].transAxes, fontsize=7, va='top',
            bbox=dict(facecolor='grey', alpha=0.25, edgecolor='none',pad=1.))
axs[1].text(0.01, 0.98, '(b)', transform=axs[1].transAxes, fontsize=7, va='top',
            bbox=dict(facecolor='grey', alpha=0.25, edgecolor='none', pad=1.))
axs[0].set_yscale('log', base=10)
axs[1].set_yscale('log', base=10)
print(axs[0].get_yticks(), axs[1].get_yticks())
plt.savefig("fig1.pdf", format="pdf", bbox_inches="tight")
plt.show()