import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import scienceplots
from scipy.interpolate import make_interp_spline


# Set DPI and plotting style
mpl.rcParams['figure.dpi'] = 600
plt.style.use(['science', 'ieee'])

# Constants to replace the __init__ physics module imports
AU_Volts_per_Angstrom = 51.4220674763
IpEV_dict = {
    "H": 13.60569, 
    "Ne": 21.5645, 
    "He": 24.5874
} # Adjust these slightly if your exact dictionary values differ

def set_size(width_pt, fraction=1., subplots=(1, 1)):
    """Set figure dimensions to sit nicely in our document."""
    fig_width_pt = width_pt * fraction
    inches_per_pt = 1 / 72.27
    golden_ratio = (5**.5 - 1) / 2
    fig_width_in = fig_width_pt * inches_per_pt
    fig_height_in = fig_width_in * golden_ratio * (subplots[0] / subplots[1])
    return (fig_width_in, fig_height_in)

def plot_gas_from_csv(ax, gas, color, marker):
    # Load your original exported CSV
    df = pd.read_csv(f"fig4_{gas}_QS_data.csv", comment="#")
    df_GASFIR = pd.read_csv(f"fig4_{gas}_GASFIR_data.csv", comment="#")
    
    # Sort just in case, required for splines
    df = df.sort_values(by='field')
    x = df['field'].to_numpy()
    print(x)
    y_Num = df['rate'].to_numpy()
    
    label_name = gas.replace("_Hacc5", "").replace("_Hacc4", "")
    
    # 1. Create a high-res axis for plotting
    x_gasfir = df_GASFIR['field'].to_numpy()
    y_gasfir = df_GASFIR['GASFIR_rate'].to_numpy()
    ax.plot(x_gasfir, y_gasfir, '-', color=color)
    
    # 3. Plot the H diabatic line if it exists
    if gas == "H" and "GASFIR_diabatic_rate" in df_GASFIR.columns:
        y_diab = df_GASFIR['GASFIR_diabatic_rate'].to_numpy()
        ax.plot(x_gasfir, y_diab, '--', color='grey', label=rf'{label_name}$_\mathrm{{diabatic}}$')
        
    # 4. Plot the binned scatter points from numerical data
    ax.plot(x, y_Num, marker, color=color, markersize=3.0, linestyle='None')
    
    # 5. Combined Line+Marker proxy for the legend
    ax.plot(x[0], y_Num[0], linestyle="-", marker=marker, 
            color=color, markersize=3.0, label=f'{label_name}')
    
    # 6. Calculate and plot the OBI marker point
    obi_au = (IpEV_dict[gas] / 27.2114)**2 / 4
    obi_field_VA = obi_au * AU_Volts_per_Angstrom
    
    # Find the theoretical y-value at the OBI field using our log-spline
    spline_gasfir = make_interp_spline(x_gasfir, y_gasfir, k=3)
    y_obi = 1*spline_gasfir(1*(obi_field_VA))
    ax.plot(obi_field_VA, y_obi, 'x', color='black', markersize=3)

def main():
    fig, ax = plt.subplots(1, 1, figsize=set_size(469.755, fraction=0.5))
    
    gases = ["H", "Ne", "He"]
    colors = ['red', 'blue', 'green']
    markers = ['o', 'v', 's']
    
    # Plot each gas
    for gas, color, marker in zip(gases, colors, markers):
        plot_gas_from_csv(ax, gas, color, marker)
        
    # Set scales
    ax.set_yscale('log')
    ax.set_xscale('log')
    
    # Add dummy proxy for OBI legend entry
    ax.plot([], [], 'x', color='black', markersize=3, label=r"$E=I_\mathrm{p}^2/4$")

    # X-Axis Limits & Ticks
    x_min, _ = ax.get_xlim()
    xupper = 10
    ax.set_xlim(x_min, xupper + 1)
    
    ticks = np.round(np.geomspace(x_min, xupper, 4), 0)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{int(tick)}' for tick in ticks])
    ax.minorticks_off()

    # Y-Axis Limits
    _, y_max = ax.get_ylim()
    ax.set_ylim(1e-12, y_max)

    # Labels and Legend
    ax.set_xlabel(r'$E$ $\mathrm{(V/\AA)}$')
    ax.set_ylabel(r'ionization rate $(\mathrm{fs}^{-1}$)')
    
    leg = ax.legend(fancybox=True, frameon=True, alignment='center', loc='lower right')
    leg.get_title().set_fontsize('small')
    leg.get_title().set_fontweight('bold')

    plt.savefig("fig3_diabatic_pars.pdf", format="pdf", bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    main()