import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import scienceplots
from scipy.interpolate import make_interp_spline

# Set DPI and plotting style
mpl.rcParams['figure.dpi'] = 600
plt.style.use(['science', 'ieee', 'bright'])

# Helper functions retained from your original code
def set_size(width_pt, fraction=1., subplots=(1, 1)):
    fig_width_pt = width_pt * fraction
    inches_per_pt = 1 / 72.27
    golden_ratio = (5**.5 - 1) / 2
    fig_width_in = fig_width_pt * inches_per_pt
    fig_height_in = fig_width_in * golden_ratio * (subplots[0] / subplots[1])
    return (fig_width_in, fig_height_in)

def sci_notation_base_power(number, sig_fig=2):
    ret_string = "{0:.{1:d}e}".format(number, sig_fig)
    a, b = ret_string.split("e")
    a = a.rstrip("0").rstrip(".")
    b = int(b)
    return (a, b)

# Reusable plotting function that reads purely from the pre-calculated DataFrames
def plot_data_from_csv(ax, raw_data, gasfir_data, color, label_prefix):
    # 1. Plot the continuous line from the pre-calculated GASFIR fit data
    gasfir_data = gasfir_data.sort_values(by='wavel')
    wavel_fit = gasfir_data['wavel'].to_numpy()
    y_fit = gasfir_data['Y'].to_numpy()
    
    # Cubic spline interpolation (matching original 1000 points logic)
    X_Y_Spline = make_interp_spline(wavel_fit, y_fit, k=3)
    x_smooth = np.linspace(wavel_fit.min(), wavel_fit.max(), 1000)
    
    a, p = label_prefix
    ax.plot(x_smooth / 1000, X_Y_Spline(x_smooth), color=color, 
            label=rf'$I = {a}\times 10^{{{p}}}\, \mathrm{{W  cm^{{-2}}}}$')
    
    # 2. Plot the markers from the raw data
    used_for_fit = raw_data[raw_data['Used_for_fit'] == True]
    validation_data = raw_data[(raw_data['wavel'] % 20 == 0) & (raw_data['Used_for_fit'] == False)]
    
    ax.plot(validation_data['wavel'] / 1000, validation_data['Y'], "o", 
            color=color, markersize=1, alpha=0.6)
    ax.plot(used_for_fit['wavel'] / 1000, used_for_fit['Y'], 'D', 
            color=color, markersize=0.7)

# Create subplots
fig, axs = plt.subplots(2, 1, sharex=True, figsize=set_size(469.755, fraction=0.5, subplots=(2, 1)))
fig.subplots_adjust(hspace=0.02)
axs[1].set_xlabel(r'central wavelength ({\textmu}m)')
axs[0].set_ylabel(r'$P_\mathrm{SFA}$')
axs[1].set_ylabel(r'$P_\mathrm{TDSE}$')

# Load dataframes
SFA_raw = pd.read_csv('fig1a.csv')
SFA_gasfir = pd.read_csv('fig1a_GASFIR.csv')

tRecX_raw = pd.read_csv('fig1b.csv')
tRecX_gasfir = pd.read_csv('fig1b_GASFIR.csv')

# Intensities and colors to loop through
intensities = [(0.8e14, 'C0'), (1.0e14, 'C1'), (1.5e14, 'C2')]

# Plot Panel (a) - SFA
for intensity, color in intensities:
    # Filter raw and fit data for the specific intensity
    raw_subset = SFA_raw[(SFA_raw['intens'] == intensity) & (SFA_raw['FWHM_OC'] == 2) & (SFA_raw['cep'] == 0)].copy()
    raw_subset.drop_duplicates(inplace=True, subset=['wavel', 'intens', 'FWHM_OC', 'cep'], ignore_index=True)
    
    gasfir_subset = SFA_gasfir[(SFA_gasfir['intens'] == intensity) & (SFA_gasfir['FWHM_OC'] == 2) & (SFA_gasfir['cep'] == 0)].copy()
    
    if not raw_subset.empty and not gasfir_subset.empty:
        plot_data_from_csv(axs[0], raw_subset, gasfir_subset, color, sci_notation_base_power(intensity))

# Plot Panel (b) - TDSE
for intensity, color in intensities:
    # Filter raw and fit data for the specific intensity
    raw_subset = tRecX_raw[(tRecX_raw['intens'] == intensity) & (tRecX_raw['FWHM_OC'] == 2) & (tRecX_raw['cep'] == 0)].copy()
    raw_subset.drop_duplicates(inplace=True, subset=['wavel', 'intens', 'FWHM_OC', 'cep'], ignore_index=True)
    
    gasfir_subset = tRecX_gasfir[(tRecX_gasfir['intens'] == intensity) & (tRecX_gasfir['FWHM_OC'] == 2) & (tRecX_gasfir['cep'] == 0)].copy()
    
    if not raw_subset.empty and not gasfir_subset.empty:
        plot_data_from_csv(axs[1], raw_subset, gasfir_subset, color, sci_notation_base_power(intensity))

# Add legends
axs[0].legend(fancybox=True, frameon=True, fontsize=7)
axs[1].legend(handles=[
    plt.Line2D([], [], marker='D', color='black', markersize=2, linestyle='None', label='input data'),
    plt.Line2D([], [], marker='o', color='black', markersize=1.4, alpha=0.6, linestyle='None', label='validation data')
], fancybox=True, frameon=True, fontsize=7, loc='right', bbox_to_anchor=(1.0, 0.55))

# Add subplot labels
axs[0].text(0.01, 0.98, '(a)', transform=axs[0].transAxes, fontsize=7, va='top',
            bbox=dict(facecolor='grey', alpha=0.25, edgecolor='none', pad=1.))
axs[1].text(0.01, 0.98, '(b)', transform=axs[1].transAxes, fontsize=7, va='top',
            bbox=dict(facecolor='grey', alpha=0.25, edgecolor='none', pad=1.))

# Set Log scales
axs[0].set_yscale('log', base=10)
axs[1].set_yscale('log', base=10)

# Print Y-ticks (as in your original code)
print(axs[0].get_yticks(), axs[1].get_yticks())

# Save and show
plt.savefig("fig1.pdf", format="pdf", bbox_inches="tight")
plt.show()