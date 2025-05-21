# GASFIR: Ionization Rate Retrieval Tool

GasFIR is a Python-based tool designed to retrieve ionization rates from probabilities. It provides a framework for calculating ionization probabilities and rates based on user-defined electric fields. Once the ionization parameters are retrieved, they are saved and packaged into a pip-installable Python package, allowing users to easily compute ionization rates without needing to recompute the underlying parameters.

## Features

- **Ionization Rate Retrieval**:
  - Retrieve ionization rates directly from probabilities.
  - Save retrieved parameters for reuse in a pip package.

- **Electric Field Input**:
  - Accept user-defined electric fields as input for ionization calculations.
  - Compute ionization probabilities and rates based on the provided fields.

- **Precomputed Parameters**:
  - Access ionization rates directly from the pip package using retrieved parameters.

- **User-Friendly API**:
  - Functions like `IonProb`, `IonRate`, `QSProb`, and `QSRate` allow users to compute ionization probabilities and rates with minimal setup.

## Installation

1. Clone the repository:
   ```bash
   git clone https://gitlab.mpcdf.mpg.de/gaf/gasfir.git
   cd gasfir

## Usage
1. Example: Computing Ionization Rates
    ```python
    # Create a laser pulse
    laser_field = create_pulse(
        wavel=600,  # Wavelength in nm
        intens=1e14,  # Intensity in W/cm^2
        fwhmCyc=2,  # Full-width at half-maximum in optical cycles
        cep=0  # Carrier-envelope phase
    )

    # Compute the ionization rate for hydrogen gas
    gas_name = "H"
    rate = IonRate(laser_field, gas_name)
    print(f"Ionization Rate: {rate}") 

2. Example: Computing Ionization Probabilities
    ```python
    from gasfir import IonProb

    # Use the same laser field as above
    probability = IonProb(laser_field, gas_name)
    print(f"Ionization Probability: {probability}")'''


## API Reference
### `IonProb(medium_name=None, laser_field=None)`
- **Description**: Computes the ionization probability for a given gas and laser field. If no parameters are provided, the function prompts the user for input.
- **Parameters**:
  - `laser_field`: A laser field object created using `create_pulse`. If not provided, the function prompts the user to create a laser pulse.
  - `gas_name` (str): The name of the gas (e.g., `"H"` for hydrogen). If not provided, the function prompts the user for the medium's name from a list of available mediums
- **Returns**: A float representing the ionization probability.

---

### `IonRate(medium_name=None, laser_field=None, t_grid=None)`
- **Description**: Computes the ionization rate for a given gas and laser field. If no parameters are provided, the function prompts the user for input.
- **Parameters**:
  - `laser_field`: A laser field object created using `create_pulse`. If not provided, the function prompts the user to create a laser pulse.
  - `gas_name` (str): The name of the gas (e.g., `"H"` for hydrogen). If not provided, the function prompts the user for the medium's name from a list of available mediums.
  - `t_grid` (float): Time grid in atomic units. If not provided, it returns a tuple with `t_grid` and `rate`; else, it returns just the `rate`.
- **Returns**: A float representing the ionization rate or a tuple with `t_grid` and `rate`.

---

### `QSProb(medium_name=None, laser_field=None)`
- **Description**: Computes the quasi-static ionization probability for a given gas and laser field. If no parameters are provided, the function prompts the user for input.
- **Parameters**:
  - `laser_field`: A laser field object created using `create_pulse`. If not provided, the function prompts the user to create a laser pulse.
  - `gas_name` (str): The name of the gas (e.g., `"H"` for hydrogen). If not provided, the function prompts the user for the medium's name from a list of available mediums
- **Returns**: A float representing the quasi-static ionization probability.

---

### `QSRate(medium_name=None, laser_field=None)`
- **Description**: Computes the quasi-static ionization rate for a given gas and laser field. If no parameters are provided, the function prompts the user for input.
- **Parameters**:
  - `laser_field`: A laser field object created using `create_pulse`. If not provided, the function prompts the user to create a laser pulse.
  - `gas_name` (str): The name of the gas (e.g., `"H"` for hydrogen). If not provided, the function prompts the user for the medium's name from a list of available mediums
- **Returns**: A float representing the quasi-static ionization rate.

---

### `create_pulse(wavel, intens, fwhmCyc, cep)`
- **Description**: Creates a laser pulse object to be used as input for ionization calculations.
- **Parameters**:
  - `wavel` (float): Wavelength of the laser in nm.
  - `intens` (float): Intensity of the laser in W/cm².
  - `fwhmCyc` (float): Full-width at half-maximum in optical cycles.
  - `cep` (float): Carrier-envelope phase.
- **Returns**: A laser field object.    

## Testing
1. Run the test suite:
   ```bash
   pytest tests/
   ```
## Contributing
Contributions are welcome! Please open an issue or submit a pull request for any bugs, features, or improvements.

## License
This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## Acknowledgments
- This project is inspired by the need for correct diabatic ionization rate calculations in high-intensity laser physics.