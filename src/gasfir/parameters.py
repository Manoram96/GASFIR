medium_parameters = {
        'hydrogen_SFA': {
            'E_g': 0.5,
            'αPol': 0,
            'tau': 3.4538586435213667,
            'e1': 2.021418071036015,
            'e2': 0.6307711596454734,
            't0': 6,
            't1': 0.5,
            't2': 1.6256603186480567,
            't3': 0,
            't4': 1,
            't5': 1,
        },
        # Add more medium parameters as needed
        'helium': {
    }
def get_medium_parameters(medium_name=None):
    if medium_name is None:
        print(f"Available mediums: {list(medium_parameters.keys())}")
        pass
    elif medium_name not in medium_parameters:
        raise ValueError(f"medium name '{medium_name}' not recognized. Mediums available so far: {list(medium_parameters.keys())}")
    else:
        return medium_parameters[medium_name]