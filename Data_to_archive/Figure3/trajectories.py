import numpy as np
import pandas as pd
import json
from scipy.integrate import solve_ivp
from scipy.interpolate import make_interp_spline, make_smoothing_spline
import matplotlib.pyplot as plt
from gasfir import LaserField, get_diabatic_ionization_rate, get_parameters, AtomicUnits as AU

def dr_dt_3D(t, r, E_inj, E_drive, beta, coul_fact=1):
    """Integration of the governing vector differential equation.
    Assuming that the electric field along y is zero, the y component is completely ignored
    E = External Electric field vector at time t
    d2r_dt2 = -Electric_field -1/(R^3+beta)*r with d2r_dt2 and r as vecotors.
    Initial position and velocitz are given.
    r[0:1] = position components
    r[2:] = velocity components
    beta: soft_core coulomb potential set to 0.2 such that the coulomb potential truncates at -5 au (GS H at -0.5 au)"""
    x=r[0, :]
    y=r[1, :]
    z=r[2, :]
    v_x=r[3, :]
    v_y=r[4, :]
    v_z=r[5, :]
    r_ab=np.sqrt(x**2+z**2+(beta)**2+y**2)
    #coul_fact=coul_fact*1/(1+np.exp(2*(r_ab-55)))
    #k=40
    dx=v_x
    dy=v_y 
    dz=v_z
    #if r_ab<60: 
    dvx=-E_drive(t)-x*coul_fact/(r_ab**3)#*logistic.cdf(-2*k*r_ab)
    dvz=-E_inj(t)-z*coul_fact/(r_ab**3)#*logistic.cdf(-2*k*r_ab)
    dvy=-1*y*coul_fact/(r_ab**3)
    # else:
    #     dvx=-E_drive(t)
    #     dvz=-E_inj(t)
    return [dx, dy, dz, dvx, dvy, dvz]

def Z_birth(Field_inj, Field_drive, beta, GS):
    """predict the initial startig point of the electron trajectory for a given injection pulse
        Field : field strength (and direction) at time t_birth
        if Field>= <GS>^2/4 i.e. field is so strong that the ground state is in continuum, 
            z(t_birth) is equal to the the distance at which the total potential has a local minimum
        else
            z(t_birth)= sign(Field)*(<GS>+sqrt(<GS>^2-4*abs(Field)))/(2*abs(Field))"""
    Field=np.sqrt(Field_inj**2+Field_drive**2)
    root=np.sqrt(abs(Field))
    cos=Field_inj/Field
    sin=Field_drive/Field
    if Field==0:
        return (0, 0, 0, 0) # e not free
    elif abs(GS)<2*root:
        print(f"ABI triggered, Field={Field}")
        z_shift=-1/root
        v_shift=0#-1*np.sqrt(2*abs(GS+2*root))
        return (z_shift*sin, z_shift*cos, v_shift*sin, v_shift*cos)    
    else:
        z_shift=-1*(abs(GS)+np.sqrt(GS**2-4*abs(Field)))/(2*Field)# beta correction (Field+abs(GS))*beta
        v_shift=0#-1*np.sqrt(2*abs(GS+2*root))
        return (z_shift*sin, z_shift*cos, v_shift*sin, v_shift*cos)   

def jacobian(t, r, E_inj, E_drive, beta, coul_fact=1, t_b=0):
    x=r[0]
    y=r[1]
    z=r[2]
    v_x=r[3]
    v_y=r[4]
    v_z=r[5]
    r_ab=np.sqrt(x**2+z**2+(beta)**2+y**2)
    #k=40
    dx=v_x
    dy=v_y 
    dz=v_z
    f_0=[0 ,0, 0, 1, 0, 0]
    f_1=[0 ,0, 0, 0, 1, 0]
    f_2=[0 ,0, 0, 0, 0, 1]
    f_3=[-1*coul_fact*(z**2+beta**2+y**2-2*x**2)/r_ab**5, 3*coul_fact*x*y/r_ab**5, 3*coul_fact*x*z/r_ab**5, 0, 0,0]
    f_4=[3*coul_fact*y*x/r_ab**5 ,-1*coul_fact*(x**2+beta**2+z**2-2*y**2)/r_ab**5, 3*coul_fact*y*z/r_ab**5, 0, 0,0]
    f_5=[3*coul_fact*x*z/r_ab**5 ,3*coul_fact*y*z/r_ab**5 ,-1*coul_fact*(x**2+beta**2+y**2-2*z**2)/r_ab**5, 0, 0,0]
    return [f_0,f_1,f_2,f_3, f_4, f_5]

def fwhmOC_to_fwhmAU(fwhmOC, wavel):
    return fwhmOC*wavel/299792458/2.418884328*10**8

def semi_classical_exit_probability( pulse, gas="H_diabatic",exit_radius=40):
    """Main function to calculate the ionization dynamics for a given gas."""
    params = get_parameters(gas)
    E_probe=lambda t: 0
    E_probe=np.vectorize(E_probe)
    beta=0
    y_b=0
    v_y=0.5
    coul_fact=1
    t_pulse_begin, t_pulse_end=pulse.get_time_interval()
    Time=np.arange(int(t_pulse_begin), t_pulse_end+500,  1)  
    Rate=get_diabatic_ionization_rate(Time, pulse, param_dict=params, dT=0.125)
    n_e=np.zeros_like(Time)
    for i_t, t_b in enumerate(Time):
        #break
        if abs(Rate[i_t])<1e-10:
            continue
        x_b,z_b,v_x, v_z=Z_birth(pulse.Electric_Field(t_b)[0], E_probe(t_b)+1e-3, beta, -0.5)
        solution=solve_ivp(dr_dt_3D, [t_b, t_pulse_end+500], (x_b,y_b,z_b,v_x,v_y,v_z), args=(pulse.Electric_Field, E_probe, beta, coul_fact), method='LSODA', vectorized=True, jac=jacobian, t_eval=np.arange(t_b, t_pulse_end+500, 1) , max_step=5)
        r_ab=np.sqrt(solution.y[0,:]**2+solution.y[1,:]**2+beta**2+solution.y[2,:]**2)  
        #r_ab=abs(solution.y[2,:])   
        e_present=(r_ab>=exit_radius)*Rate[i_t]
        n_e[np.isin(Time, solution.t)]+=e_present
    return Time, n_e
def align_yaxis(ax1, ax2):
    """Align zeros of the two axes, zooming them out by same ratio"""
    axes = (ax1, ax2)
    extrema = [ax.get_ylim() for ax in axes]
    tops = [extr[1] / (extr[1] - extr[0]) for extr in extrema]
    # Ensure that plots (intervals) are ordered bottom to top:
    if tops[0] > tops[1]:
        axes, extrema, tops = [list(reversed(l)) for l in (axes, extrema, tops)]

    # How much would the plot overflow if we kept current zoom levels?
    tot_span = tops[1] + 1 - tops[0]

    b_new_t = extrema[0][0] + tot_span * (extrema[0][1] - extrema[0][0])
    t_new_b = extrema[1][1] - tot_span * (extrema[1][1] - extrema[1][0])
    axes[0].set_ylim(extrema[0][0], b_new_t)
    axes[1].set_ylim(t_new_b, extrema[1][1])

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

def get_data_point(data, wave_length, intensity, FWHM_OC, cep):
    return data[(data.wavel == wave_length) & (data.intens == intensity) & (data.FWHM_OC == FWHM_OC) & np.isclose(data.cep ,cep)].iloc[0]#.to_dict()

def main():
    """Main function to run the semi-classical exit probability calculation."""
    gas = "H_diabatic"
    wave_length = 1000  # in nm
    intensity = 1e14  # in W/cm^2
    FWHM_OC = 3  # in cycles
    cep = 0  # in radians

    fwhm_au= fwhmOC_to_fwhmAU(FWHM_OC, wave_length)
    pulse= LaserField()
    pulse.add_pulse(central_wavelength=wave_length, peak_intensity=intensity, CEP=cep, FWHM=fwhm_au)
    

    tRecX_rate_data=pd.read_csv('./tRecX_data_with_rate.csv')
    tRecX_rate_data["t"]=tRecX_rate_data.apply(lambda x: json.loads(x.t), axis=1)
    tRecX_rate_data["n_e"]=tRecX_rate_data.apply(lambda x: json.loads(x.rate), axis=1) 
    data_point=get_data_point(tRecX_rate_data, wave_length, intensity, FWHM_OC, cep)
    if data_point.empty:
        return None
    field_values=pulse.Electric_Field(data_point["t"])
    twinYvalues=(field_values/max(abs(field_values)))**2

    exit_radius = 40  # in atomic units

    Time, n_e = semi_classical_exit_probability(pulse, gas, exit_radius)

    
    

    # Create subplots
    fig1, ax1 = plt.subplots(1, 1, sharex=True, figsize=set_size(469.755, fraction=0.5, subplots=(1, 1)))
    ax2= ax1.twinx()
    axs=[ax1, ax2]
    axs[0].set_xlabel('time (fs)')
    axs[0].set_ylabel(r'$P_{r > 21\,\text{\AA}}(t)$')


   

    
    ax2.fill_between(np.asarray(data_point["t"])*AU.fs, twinYvalues, facecolor='red', alpha=0.2)
    ax2.tick_params(axis='y', which='both', colors='red')
    ax2.set_ylabel(r'$(E/E_\mathrm{L})^2$', color='red', alpha=0.7)


    
    spline=make_smoothing_spline(Time, n_e)
    with open("fig3.csv", "w") as f:
        f.write("# This file contains data for GASFIR image code\n")
        f.write("# Columns: t_au, n_e\n")
        f.write(f'# pulse parameters: wavel={wave_length}, intens={intensity:.2e}, FWHM_OC={FWHM_OC}, cep={cep}\n')
        df=pd.DataFrame({"t_au": data_point["t"], "n_e_TDSSE": data_point["n_e"], "n_e_gasfir": spline(data_point["t"])})
        df.to_csv(f, index=False)

    spline_data=make_smoothing_spline(data_point["t"], data_point["n_e"])
    ax1.plot(np.asarray(data_point["t"])*AU.fs, spline_data(data_point["t"]), '-', color='green', markerfacecolor='none', markersize=2, label=rf'TDSE', alpha=1)
    x=np.linspace(min(data_point["t"]), max(data_point["t"]), 1000)
    ax1.plot(x*AU.fs, spline(x), color='black', label="GASFIR", linestyle='--', linewidth=1)

    
    
    align_yaxis(ax1, ax2)


    axs[0].set_xlim(-3,10)
    ymin, ymax= axs[0].get_ylim()
    axs[0].set_ylim(0, ymax)
    ymin, ymax= ax2.get_ylim()
    ax2.set_ylim(0, ymax)
    legend=axs[0].legend(fancybox=True, frameon=True, fontsize='small', loc='upper left', framealpha=1)
    legend.get_frame().set_alpha(None)
    legend.get_frame().set_facecolor((0, 0, 0, 0.1))
    fig1.savefig("fig3.pdf", format="pdf", bbox_inches="tight")

if __name__ == "__main__":
    main() 