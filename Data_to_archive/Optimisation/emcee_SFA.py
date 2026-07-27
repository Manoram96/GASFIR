import lmfit
from gasfir.fitting import residual_P
from gasfir.pulse import ret_pulse_from_pandas_table
import numpy as np
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt


# import TDSE data 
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

dataNA=Gas_data
dataNA=dataNA[dataNA["Used_for_fit"]==True]
uncertaintyNA=1e-2*dataNA.Y.to_numpy()
print(dataNA.intens.unique(),", number of points used fo fit=", len(dataNA))
# Set Used_for_fit to False for all rows first
Gas_data["Used_for_fit"] = False

# Set Used_for_fit to True only for the selected indices
Gas_data.loc[selected_indices, "Used_for_fit"] = True

tmp = lmfit.Parameters()
# params_init_guess = {'E_g': 0.5, 'a0': 5.0, 'a1': 3.5, 'a2': 1.6185346272627554, 'a3': 0.5026315367030665, 'a4': 0.0, 'a5': 1}# SFA best fit
params_init_guess = {'E_g': 0.5, 'a0': 3.376633520215513, 'a1': 3.5, 'a2': 2.035789354025642, 'a3': 0.27574597131861167, 'a4': 0, 'a5': 1}
tmp.add_many(('E_g', 0.5, False, 0.03, 1, None, None),
                ('a0', params_init_guess['a0'], True, 1, 5, None, None),
                ('a1', params_init_guess['a1'], True, 1, 5, None, None),
                ('a2', params_init_guess['a2'], True, 0, 5, None, None),
                ('a3', params_init_guess['a3'], True, 0, 5, None, None),
                ('a4', params_init_guess['a4'], False, -2, 0, None, None),
                ('a5', params_init_guess['a5'], False, -20,  20, None, None))   
#tmp.add('__lnsigma', value=np.log(0.1), min=np.log(0.001), max=np.log(2))
res = lmfit.minimize(residual_P, args=(dataNA, uncertaintyNA), method='emcee', nan_policy='omit', burn=0, steps=100, thin=1,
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

# --------------------------------------------
# [[Variables]]
#     E_g:  0.5 (fixed)
#     a0:   3.43882191 +/- 0.11358396 (3.30%) (init = 3.376634)
#     a1:   3.61789414 +/- 0.17984276 (4.97%) (init = 3.5)
#     a2:   1.96383517 +/- 0.10671161 (5.43%) (init = 2.035789)
#     a3:   0.27598060 +/- 0.02215866 (8.03%) (init = 0.275746)
#     a4:   0 (fixed)
#     a5:   1 (fixed)
# [[Correlations]] (unreported correlations are < 0.100)
#     C(a1, a2) = -0.9976
#     C(a0, a2) = -0.9866
#     C(a0, a1) = +0.9794
#     C(a1, a3) = +0.6080
#     C(a0, a3) = +0.6025
#     C(a2, a3) = -0.5851