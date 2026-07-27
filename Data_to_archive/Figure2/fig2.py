import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import scienceplots
from scipy.interpolate import make_smoothing_spline

# Set DPI and plotting style
mpl.rcParams['figure.dpi'] = 600
plt.style.use(['science', 'ieee'])

# Atomic unit of time to femtoseconds conversion
AU_fs = 0.024188843265857

def set_size(width_pt, fraction=1., subplots=(1, 1)):
    fig_width_pt = width_pt * fraction
    inches_per_pt = 1 / 72.27
    golden_ratio = (5**.5 - 1) / 2
    fig_width_in = fig_width_pt * inches_per_pt
    fig_height_in = fig_width_in * golden_ratio * (subplots[0] / subplots[1])
    return (fig_width_in, fig_height_in)

# Initialize Figure
fig, ax = plt.subplots(1, 1, figsize=set_size(469.755, fraction=0.5))
ax.set_xlabel('time (fs)')
ax.set_ylabel(r'ionization rate (fs$^{-1}$)')

# Load data
# Note: Ensure 'fig2.csv' includes 'E_field_sq' as previously discussed
df = pd.read_csv('fig2.csv', comment='#')

t_au = df['t_au'].to_numpy()
t_fs = t_au * AU_fs
raw_data = df['SFA_data'].to_numpy()
gasfir_data = df['SFA_gasfir'].to_numpy() / AU_fs
E_field_sq = df['E_field_sq'].to_numpy()

# 1. Plot the Electric Field background on a twin axis
ax2_twin = ax.twinx()
ax2_twin.fill_between(t_fs, E_field_sq/max(E_field_sq), facecolor='red', alpha=0.2)
ax2_twin.tick_params(axis='y', which='both', colors='red')
ax2_twin.set_ylabel(r'$(E/E_\mathrm{L})^2$', color='red', alpha=0.7)

# 2. Plot the Raw Data and GASFIR fit using Smoothing Splines
spline_data = make_smoothing_spline(t_au, raw_data)
spline_gasfir = make_smoothing_spline(t_au, gasfir_data)

ax.plot(t_fs, spline_data(t_au) / AU_fs, '-', color='cyan', 
        markerfacecolor='none', markersize=1.5, label='SFA', alpha=1)

x_smooth = np.linspace(min(t_au), max(t_au), 1000)
ax.plot(x_smooth * AU_fs, spline_gasfir(x_smooth), color='black', 
        label="GASFIR", linestyle='--', linewidth=1)

# Formatting & Limits
ax.set_ylim(bottom=0)
ax2_twin.set_ylim(bottom=0)
ax.set_xlim(-2, 2)
ax.set_xticks([-2, -1, 0, 1, 2])

# Legend
ax.legend(fancybox=True, frameon=True, fontsize='small', loc='upper right')
plt.savefig('fig2_SFA.pdf')
plt.show()