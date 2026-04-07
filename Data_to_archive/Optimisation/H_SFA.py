import pandas as pd
import lmfit
from gasfir.pulse import ret_pulse_from_pandas_table
from gasfir import residual_P, get_diabatic_ionization_probability, get_parameters
from tqdm import tqdm
import numpy as np
import numpy as np

get_diabatic_ionization_probability_vec= np.vectorize(get_diabatic_ionization_probability, otypes=[float])

IpEV_dict = {
    "H": 0.5*27.2114, "He": 24.587, "He_Hacc5": 24.59, "Ne": 21.564, "Kr": 14.0, "Xe": 12.13,
    "Ar": 15.7596, "H2_Hacc5": 15.439, "CO_Hacc5": 14.3, "N2_Hacc5": 14.531, "Rb": 4.1771,
    "Cs": 3.8939, "Fr": 4.0727, "K": 4.3407, 'SiO2': 8.96
}

αPol_dict = {
    "H": 4.51, "He": 1.38, "Ne": 2.66, "Kr": 16.8, "Xe": 27.3, "Ar": 11.1,
    "He_Hacc5": 1.38, "H2_Hacc5": 0, "CO_Hacc5": 13.08, "N2_Hacc5": 11.5, "Rb": 320,
    "Cs": 401, "Fr": 318, "K": 290, "SiO2": 6.16
}
Gas="H"
Modifiers="_SFA"
Gas_data = pd.read_csv(f'Data/Unprocessed/{Gas}{Modifiers}.csv')
Gas_data.drop_duplicates(inplace=True, subset=["intens", "wavel", "cep", "FWHM_OC"], keep='first')
Gas_data["pulses"]=ret_pulse_from_pandas_table(Gas_data)
Gas_data["Used_for_fit"]=False
data_filter_for_fit=(((Gas_data["intens"]==0.8e14)|(Gas_data["intens"]==0.8e14))    & (Gas_data["wavel"]<=1250)  & (Gas_data["wavel"]%20==0) & (Gas_data["wavel"]>=150) & (Gas_data["cep"]==0) & (Gas_data["FWHM_OC"]==2))
if len(Gas_data[data_filter_for_fit])>200:
    selected_indices = Gas_data.index[data_filter_for_fit].to_series().sample(n=200).index # , random_state=42
else:
    selected_indices = Gas_data.index[data_filter_for_fit].to_series().index

# Set Used_for_fit to False for all rows first
Gas_data["Used_for_fit"] = False

# Set Used_for_fit to True only for the selected indices
Gas_data.loc[selected_indices, "Used_for_fit"] = True

# create filter to use for plotting 
data_filter_for_plot=(((Gas_data["intens"]==0.8e14)| (Gas_data["intens"]==1e14) | (Gas_data["intens"]==1.5e14)) & (Gas_data["intens"]%1e13==0)   & (Gas_data["wavel"]<=1250)  & (Gas_data["wavel"]%20==0) & (Gas_data["Used_for_fit"]!=True) & (Gas_data["wavel"]>=150) & (Gas_data["cep"]==0) & (Gas_data["FWHM_OC"]==2) & (Gas_data["Used_for_fit"]!=True))
indices_for_plot = Gas_data.index[data_filter_for_plot].to_series().index
dataPlot=Gas_data.loc[indices_for_plot].copy()
print(dataPlot.intens.unique(),", number of points used for plot=", len(dataPlot))
uncertaintyPlot=1e-2*dataPlot.Y.to_numpy()
# Gas_data.loc[data_filter_for_fit, ["Used_for_fit"]]=True #& (Gas_data["intens"]==1e14)
Gas_P_data=Gas_data.copy()
Gas_P_data["Function_to_fit"]="get_diabatic_ionization_probability"
dataNA=Gas_P_data
dataNA=dataNA[dataNA["Used_for_fit"]==True]
uncertaintyNA=1e-2*dataNA.Y.to_numpy()
print(dataNA.intens.unique(),", number of points used fo fit=", len(dataNA))

static_data = [
    dataPlot,
    dataNA,
    Gas_P_data.loc[
        (Gas_P_data["intens"] == 1e14) &
        (Gas_P_data["FWHM_OC"] == 2) &
        # (Gas_P_data["wavel"]%50==0) &
        (Gas_P_data["cep"] == 0)],
    Gas_P_data.loc[
        (Gas_P_data["intens"] == 8e13) &
        (Gas_P_data["FWHM_OC"] == 2) &
        (Gas_P_data["cep"] == 0)&
        (Gas_P_data["wavel"]%50==0)]
] # used for plotting to check quality of fit

import matplotlib.pyplot as plt # show the data points used for fit, 
# different colors for different intensities
# probabilty vs wavelength
intensities=dataNA.intens.unique()
# Create a figure
plt.figure(figsize=(10,6))

# Plot data points for each intensity
for intensity in intensities:
    mask = dataNA.intens == intensity
    plt.plot(dataNA[mask].wavel, dataNA[mask].Y, 'o', label=f'I = {intensity/1e14:.2f}e14 W/cm²')

plt.xlabel('Wavelength (nm)')
plt.ylabel('Ionization Probability') 
plt.yscale('log', base=2)
plt.title('Ionization Probability vs Wavelength')
plt.legend()
plt.grid(True)
plt.show()



from plotly.subplots import make_subplots
import plotly.graph_objects as go
import numpy as np

fig = make_subplots(rows=1, cols=len(static_data))
fig_widget = go.FigureWidget(fig)
#display(fig_widget)
# Add initial traces for numerical data and fit
for i in range(len(static_data)):
        fig_widget.add_trace(go.Scatter(mode="markers",name='numerical data', line=dict(color='red')), row=1, col=i+1)
        fig_widget.add_trace(go.Scatter(mode="markers",name='fit', line=dict(color='blue')), row=1, col=i+1)
# Display the figure widget
# scale y-axis logarithmically (base 2)
fig_widget.update_layout(title=rf'Gas={Gas}{Modifiers}',
                         xaxis_title='wavelengths',
                         yaxis_title='ionization probability')
# Apply log2 scaling to ALL subplots
# We use update_yaxes instead of update_layout to ensure it hits every subplot column
fig_widget.update_yaxes(
    type="log",
    dtick=np.log10(2)  # This forces ticks at 2^0, 2^1, 2^2, etc.
)

fig_widget.write_html("Data/withFit/Gas_P_fit_initial_guess_int.html")
# Plot numerical data only once
for i, data in enumerate(static_data):
        fig_widget.data[i * 2].x = data.wavel
        fig_widget.data[i * 2].y = data.Y

def plot_fit(params):
    # Update traces for the fit
    with fig_widget.batch_update():
        for i, data in enumerate(static_data):
                fig_widget.data[i * 2 + 1].x = data.wavel
                fig_widget.data[i * 2 + 1].y = get_diabatic_ionization_probability_vec(data.pulses, params)
    #fig_widget.write_html("GASFIR/Data/WithFit/Gas_P_fit.html")
    fig_widget.write_html("Data/withFit/Gas_P_fit_training_fin_SFA.html")

res_par_array = []
current_min_residual_index = 1
pbar=tqdm(total=20000)
def iterator(params, iter, resid, dummy1, dummy2, dummy3=None, dummy4=None):
    global current_min_residual_index
    pbar.update(1)
    residual=np.sum((resid)**2)/len(resid)
    res_par_array.append([residual, params.valuesdict()])
    if iter%50==0:
        argminresidual=np.argmin(np.asarray(res_par_array)[:,0])
        if argminresidual==current_min_residual_index:
            print(f"current minimum residual after {iter} iterations is, {argminresidual}th=", res_par_array[argminresidual][0], "params=", res_par_array[argminresidual][1])
            pass
        else:
            current_min_residual_index=argminresidual
            print(f"current minimum residual after {iter} iterations is, {argminresidual}th=", res_par_array[argminresidual][0], "params=", res_par_array[argminresidual][1])
            plot_fit(res_par_array[argminresidual][1])


        
#, dataQS, uncertaintyQS

params = lmfit.Parameters()
# add  tuples: (NAME,     VALUE,        VARY,  MIN,  MAX,  EXPR, BRUTE_STEP)                                                      
# add  tuples: (NAME,     VALUE,VARY,  MIN,  MAX,   EXPR,  BRUTE_STEP)  
from gasfir import get_parameters
get_parameters(("H_QS"))
params_init_guess = get_parameters(("H_QS")) 
params_init_guess = {'E_g': 0.5, 'a1': 3.5, 'a2': 2.007281619623859, 'a3': 1.017945062709316, 'a0': 3.2911833610790473, 'a5': 1, 'a4': 0}#
params = lmfit.Parameters()
params.add_many(('E_g', 0.5, False, 0.03, 1, None, None),
                ('a0', params_init_guess['a0'], True, 1, 15, None, None),
                ('a1', params_init_guess['a1'], False, 1, 10, None, None),
                ('a2', params_init_guess['a2'], True, 0, 5, None, None),
                ('a3', params_init_guess['a3'], True, 0, 5, None, None),
                ('a4', params_init_guess['a4'], False, -2, 0, None, None),
                ('a5', params_init_guess['a5'], False, -20,  20, None, None))   
print(f"Initial guess parameters={params.valuesdict()}")
plot_fit(params.valuesdict())
# save the plot with initial guess
fig_widget.write_html("Data/withFit/Gas_P_fit_initial_guess_int_SFA.html")
out1 = lmfit.minimize(residual_P, params, args=(dataNA, uncertaintyNA), nan_policy='omit', iter_cb=iterator, calc_covar=True, method='differential_evolution')#, method='dual_annealing')#, reduce_fcn='neglogcauchy', method='shgo')#, method='dual_annealing', calc_covar=True) # speed ’leastsq' >  'dual_annealing' > 'ampgo'
print(lmfit.fit_report(out1.params))
print(out1.chisqr, out1.redchi, out1.aic, out1.bic)
print(out1.params.valuesdict())
params1=out1.params.valuesdict()
plot_fit(params1)
# # save the plot with fit
fig_widget.write_html("Data/withFit/Gas_P_fit_training_fin_SFA.html")


tmp = lmfit.Parameters()
params_init_guess = out1.params.valuesdict() # SFA best fit
tmp.add_many(('E_g', 0.5, False, 0.03, 1, None, None),
                ('a0', params_init_guess['a0'], True, 1, 15, None, None),
                ('a1', params_init_guess['a1'], True, 1, 10, None, None),
                ('a2', params_init_guess['a2'], True, 0, 5, None, None),
                ('a3', params_init_guess['a3'], True, 0, 5, None, None),
                ('a4', params_init_guess['a4'], True, -2, 0, None, None),
                ('a5', params_init_guess['a5'], False, -20,  20, None, None))   
#tmp.add('__lnsigma', value=np.log(0.1), min=np.log(0.001), max=np.log(2))
res = lmfit.minimize(residual_P, args=(dataNA, uncertaintyNA), method='emcee', nan_policy='omit', burn=0, steps=50, thin=1,
                     params=tmp, is_weighted=True, progress=True)

plt.plot(res.acceptance_fraction, 'o')
plt.xlabel('walker')
plt.ylabel('acceptance fraction')
plt.savefig('emcee_SFA_acceptance_fraction.png')
plt.close()
print('median of posterior probability distribution')
print('--------------------------------------------')
lmfit.report_fit(res.params)
import corner
emcee_plot = corner.corner(res.flatchain, labels=res.var_names,
                           truths=list(res.params.valuesdict().values()))
plt.savefig('emcee_SFA_corner.png')

# out2 = lmfit.minimize(residual_P, params, args=(dataPlot, uncertaintyPlot), nan_policy='omit', iter_cb=iterator, calc_covar=True, method='differential_evolution')#, method='dual_annealing')#, reduce_fcn='neglogcauchy', method='shgo')#, method='dual_annealing', calc_covar=True) # speed ’leastsq' >  'dual_annealing' > 'ampgo'
# print(lmfit.fit_report(out2.params))
# print(out2.chisqr, out2.redchi, out2.aic, out2.bic)
# print(out2.params.valuesdict())
# params2=out2.params.valuesdict()
# plot_fit(params2)
# # save the plot with fit
# fig_widget.write_html("Data/withFit/Gas_P_fit_validation_fin_SFA.html")