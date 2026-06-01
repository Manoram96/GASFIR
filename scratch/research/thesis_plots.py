save_dir = "/home/manoram/Synchronised/PhDThesis/figures/"
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from gasfir import get_diabatic_ionization_rate, create_pulse, get_parameters, get_quasi_static_rate_for_field, AtomicUnits
from tqdm import tqdm
from scipy.optimize import curve_fit

# --- Configuration ---
gases = ["hydrogen", "argon", "helium"] # Ordered to match rows
gas_models = ["hydrogen_diabatic", "Ar_SAE", "He_HaCC5"]
types = ["ADK", "GASFIR"]

# Layout dimensions
latex_textwidth = 469.755 / 72.27
fig, axes = plt.subplots(nrows=3, ncols=2, 
                         figsize=(latex_textwidth*1.2, latex_textwidth * 1.2 * 1.2), 
                         sharex=True, sharey=True)

# Shared colorbar limits (log2 scale: -2 to 2 corresponds to ratios 0.25 to 4.0)
vmin_log2, vmax_log2 = -2.0, 2.0
norm_log2 = mcolors.TwoSlopeNorm(vcenter=0.0, vmin=vmin_log2, vmax=vmax_log2)
strict_levels_log2 = np.linspace(vmin_log2, vmax_log2, 10000)

# Set Column Titles
axes[0, 0].set_title('diabatic vs ADK', fontsize=12)
axes[0, 1].set_title('GASFIR (diabatic vs static limit)', fontsize=12)

# Global variables for the colorbar later
cp = None 

# --- Main Computation and Plotting Loop ---
for row, (gas_title, gas) in enumerate(zip(gases, gas_models)):
    
    # 1. Physics Constants for the specific gas
    if gas == "hydrogen_diabatic":
        L_g, m_g = 0, None  
    elif gas == "He_HaCC5":
        L_g, m_g = 0, None  
    elif gas == "Ar_SAE":
        L_g, m_g = 1, None  
        
    param_dict_diab = get_parameters(gas)
    Ip_H = param_dict_diab['E_g']
    au_to_Wcm2 = 3.509e16 
    omega_au_nm = 45.563  
    F_classic = (Ip_H**2) / 4.0  
    
    # 2. Grid Setup (n_photons is shared, so Y-axis is identical for all)
    gamma_vals = np.linspace(0.2, 1.4, 200)   
    lambda_min_nm = 1240.0 / (Ip_H * 27.2114 / 3)
    lambda_max_nm = 1240.0 / (Ip_H * 27.2114 / 30)
    lambda_vals = np.linspace(lambda_min_nm, lambda_max_nm, 200) 
    
    nphoton_energies = lambda_vals / 1240 * Ip_H * 27.2114 
    Gamma, Lambda = np.meshgrid(gamma_vals, lambda_vals)
    Gamma, nphoton_energies_grid = np.meshgrid(gamma_vals, nphoton_energies)

    Omega_au = omega_au_nm / Lambda
    F_au = (Omega_au * np.sqrt(2 * Ip_H)) / Gamma
    Intensity_Wcm2 = (F_au**2) * au_to_Wcm2

    # Arrays
    diabatic_rates = np.zeros_like(Gamma)
    quasistatic_rates = {t: np.zeros_like(Gamma) for t in types}

    # 3. Calculate Diabatic Rates (Only need to do this once per gas)
    print(f"\nCalculating rates for {gas_title}...")
    tqdm_iterator = tqdm(total=Gamma.size, desc=f"{gas_title} grid", unit="pt")
    
    for i in range(Gamma.shape[0]):
        for j in range(Gamma.shape[1]):
            lam = Lambda[i, j]
            intensity = Intensity_Wcm2[i, j]
            field_au = F_au[i, j]
            
            pulse = create_pulse(lam, intensity, 0, 3)
            diabatic_rates[i, j] = get_diabatic_ionization_rate(
                np.asarray([-1., 0., 1.]), pulse, param_dict=param_dict_diab, dT=0.125
            ).max()
            
            # Calculate Quasistatic for both models
            for TYPe in types:
                quasistatic_rates[TYPe][i, j] = get_quasi_static_rate_for_field(
                    field_au, param_dict_diab, type=TYPe, l=L_g, m=m_g
                )
            tqdm_iterator.update(1)
    tqdm_iterator.close()

    # 4. Plotting across columns (ADK vs GASFIR)
    for col, TYPe in enumerate(types):
        ax = axes[row, col]
        
        ratio = quasistatic_rates[TYPe] / diabatic_rates
        log2_ratio = np.log2(ratio + 1e-10)
        
        # Contour plot
        cp = ax.contourf(Gamma, nphoton_energies_grid, log2_ratio, 
                         levels=strict_levels_log2, norm=norm_log2, 
                         cmap='RdBu_r', extend='both')
        
        # Boundary Extraction and Fitting
        for threshold_log2_ratio in [np.log2(1-0.2), 0., np.log2(1+0.2)]:
            temp_fig, temp_ax = plt.subplots()
            cs = temp_ax.contour(Gamma, nphoton_energies_grid, log2_ratio, levels=[threshold_log2_ratio])
            plt.close(temp_fig)
            
            try:
                path = cs.collections[0].get_paths()[0]
                gamma_fit_data = path.vertices[:, 0]
                n_fit_data = path.vertices[:, 1]
            except IndexError:
                gamma_fit_data, n_fit_data = None, None

            if gamma_fit_data is not None:
                def power_law(g, A, beta): return A / (g ** beta)
                
                if threshold_log2_ratio == np.log2(1-0.2):
                    power_law_beta_fixed = lambda g, A: power_law(g, A, 1.5)
                    beta_opt = 1.5 
                    popt, _ = curve_fit(power_law_beta_fixed, gamma_fit_data, n_fit_data, p0=[5.0])
                    A_opt = popt[0]
                    
                    gamma_line = np.linspace(np.min(Gamma), np.max(Gamma), 200)
                    n_fitted_line = power_law(gamma_line, A_opt, beta_opt)
                    
                    # Custom legend label containing the atom name
                    legend_label = fr'$\gamma=({A_opt:.1f} / \mathrm{{n}}_\mathrm{{p}} )^{{2/3}}$'
                    ax.plot(gamma_line, n_fitted_line, linestyle=':', color='cyan', 
                            linewidth=2.5, label=legend_label)
                elif threshold_log2_ratio == np.log2(1+0.2):
                    continue
                    # ax.plot(gamma_line, n_fitted_line, linestyle=':', color='black', linewidth=2.5, 
                    #         label=fr'Perfect Agreement Boundary ($n = {A_opt:.1f} / \gamma^{{{beta_opt:.1f}}}$)')  # Label with the fitted parameters
                else:
                    E_const_au = np.sqrt(2*Ip_H**3) / A_opt
                    I_const_Wcm2 = (E_const_au**2) * au_to_Wcm2
                    field_ratio = E_const_au / F_classic

                    gamma_line = np.linspace(np.min(Gamma), np.max(Gamma), 200)
                    beta_opt = 1.0
                    power_law_beta_fixed = lambda g, A: power_law(g, A, beta_opt)
                    popt, _ = curve_fit(power_law_beta_fixed, gamma_fit_data, n_fit_data, p0=[5.0])
                    A_opt = popt[0]
                    n_fitted_line = power_law(gamma_line, A_opt, beta_opt)
                    linechange = '\n'
                    ax.plot(gamma_line, n_fitted_line, linestyle=':', color='magenta', linewidth=2.5, 
                            label=fr'$E_\mathrm{{L}}={field_ratio:.1f} E_\mathrm{{OBI}}${linechange}({I_const_Wcm2:.1e} W/cm$^2$)')  # Label with the corresponding field strength
        
        ax.legend(loc='upper right', framealpha=0.9, fontsize=9, title=f'{gas_title.capitalize()}')
        
        # 5. Right-hand side Twin Axis for Wavelength
        if col == 1:
            # We must use default arguments in the lambda to bind the current row's Ip_H
            secax = ax.secondary_yaxis('right', functions=(
                lambda n, ip=Ip_H: n * 1240.0 / (ip * 27.2114),
                lambda lam, ip=Ip_H: lam / 1240.0 * (ip * 27.2114)
            ))
            secax.set_ylabel(fr'central wavelength, $\lambda$ ($\mu$m)', fontsize=11)#{gas_title.capitalize()} 
            
            # Smart ticks
            lambda_ticks = np.arange(250, 6000, 500)
            lambda_ticks = lambda_ticks[(lambda_ticks >= lambda_min_nm) & (lambda_ticks <= lambda_max_nm)]
            secax.set_yticks(lambda_ticks)
            secax.set_yticklabels([f'{lam/1000:.1f}' for lam in lambda_ticks])

# --- Final Layout Adjustments ---

# Axis Labels (Only on outer edges)
for ax in axes[-1, :]:
    ax.set_xlabel(r'Keldysh parameter, $\gamma$', fontsize=12)
for ax in axes[:, 0]:
    ax.set_ylabel(r'$\mathrm{n}_\mathrm{photons}$ ($I_\mathrm{p}/\hbar \omega$)', fontsize=12)
    ax.set_ylim(np.min(nphoton_energies), np.max(nphoton_energies))

# Shared Colorbar attached to the figure, making room on the right
fig.subplots_adjust(right=0.85, wspace=0.075, hspace=0.075)
cbar_ax = fig.add_axes([0.93, 0.15, 0.02, 0.7]) # [left, bottom, width, height]
cbar = fig.colorbar(cp, cax=cbar_ax)
cbar.set_label(r'${\Gamma_\mathrm{QS}}/{\Gamma_\mathrm{diabatic}}$', fontsize=12, labelpad=-15)
cbar.set_ticks([vmin_log2, -1, 0, 1, vmax_log2])
cbar.set_ticklabels([rf'$\leq {2**vmin_log2:.2f}$', '0.5', '1', '2', rf'$\geq {2**vmax_log2:.1f}$'])

# Save and show
plt.savefig(f'{save_dir}/combined_diabatic_vs_quasistatic.pdf', dpi=600)#, bbox_inches='tight')
# plt.show()