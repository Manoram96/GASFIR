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
    """Set figure dimensions to sit nicely in our document."""
    fig_width_pt = width_pt * fraction
    inches_per_pt = 1 / 72.27
    golden_ratio = (5**.5 - 1) / 2
    fig_width_in = fig_width_pt * inches_per_pt
    fig_height_in = fig_width_in * golden_ratio * (subplots[0] / subplots[1])
    return (fig_width_in, fig_height_in)

def main():
    # 1. Load Data
    # Ensure 'fig3.csv' was exported with the 'E_field_sq' column!
    df = pd.read_csv('fig3.csv', comment='#')
    
    t_au = df['t_au'].to_numpy()
    t_fs = t_au * AU_fs
    n_e_TDSE = df['n_e_TDSSE'].to_numpy()
    n_e_gasfir = df['n_e_gasfir'].to_numpy()
    field_df=pd.read_csv('field.csv')
    E_field_sq = field_df['Field_square'].to_numpy()

    # 2. Setup Figure & Axes
    fig, ax1 = plt.subplots(1, 1, figsize=set_size(469.755, fraction=0.5))
    ax2 = ax1.twinx()
    
    ax1.set_xlabel('time (fs)')
    ax1.set_ylabel(r'$P_{r > 21\,\text{\AA}}(t)$')
    
    # 3. Plot Electric Field Background (Red Fill)
    ax2.fill_between(field_df["t_au"] * AU_fs, E_field_sq/max(E_field_sq), facecolor='red', alpha=0.2)
    ax2.tick_params(axis='y', which='both', colors='red')
    ax2.set_ylabel(r'$(E/E_\mathrm{L})^2$', color='red', alpha=0.7)

    # 4. Plot TDSE and GASFIR Data using Smoothing Splines
    spline_tdse = make_smoothing_spline(t_au, n_e_TDSE)
    spline_gasfir = make_smoothing_spline(t_au, n_e_gasfir)

    # TDSE (Green Line)
    ax1.plot(t_fs, spline_tdse(t_au), '-', color='green', 
             markerfacecolor='none', markersize=2, label='TDSE', alpha=1)
    
    # GASFIR (Black Dashed Line)
    x_smooth_au = np.linspace(min(t_au), max(t_au), 1000)
    ax1.plot(x_smooth_au * AU_fs, spline_gasfir(x_smooth_au), color='black', 
             label="GASFIR", linestyle='--', linewidth=1)

    # 5. Formatting & Limits
    ax1.set_xlim(-3, 10)
    
    # Align bottoms to 0
    ax1.set_ylim(bottom=0)
    ax2.set_ylim(bottom=0)

    # Legend Customization
    legend = ax1.legend(fancybox=True, frameon=True, fontsize='small', loc='upper left', framealpha=1)
    legend.get_frame().set_alpha(None)
    legend.get_frame().set_facecolor((0, 0, 0, 0.1))

    # 6. Save & Show
    #fig.savefig("fig3.pdf", format="pdf", bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    main()