import unittest
from gasfir import IonProb, IonRate, QSProb, QSRate
from gasfir.field_functions import create_pulse

class TestGasFIRFunctions(unittest.TestCase):
    def setUp(self):
        # Create a laser pulse with the given parameters
        self.laser_field = create_pulse(
            wavel=600,  # 600 nm in meters
            intens=1e14,    # 1e14 W/cm^2
            fwhmCyc=2,         # Full-width at half-maximum in optical cycles
            cep=0              # Carrier-envelope phase
        )
        self.gas_name = "H"  # Hydrogen gas

    def test_ion_prob(self):
        # Test the ionization probability
        result = IonProb(self.laser_field, self.gas_name)
        self.assertIsInstance(result, float, "IonProb should return a float")
        self.assertGreaterEqual(result, 0, "IonProb should be non-negative")
        self.assertLessEqual(result, 1, "IonProb should not exceed 1")

    def test_ion_rate(self):
        # Test the ionization rate
        result = IonRate(self.laser_field, self.gas_name)
        self.assertIsInstance(result, float, "IonRate should return a float")
        self.assertGreaterEqual(result, 0, "IonRate should be non-negative")

    def test_qs_prob(self):
        # Test the quasi-static ionization probability
        result = QSProb(self.laser_field, self.gas_name)
        self.assertIsInstance(result, float, "QSProb should return a float")
        self.assertGreaterEqual(result, 0, "QSProb should be non-negative")
        self.assertLessEqual(result, 1, "QSProb should not exceed 1")

    def test_qs_rate(self):
        # Test the quasi-static ionization rate
        result = QSRate(self.laser_field, self.gas_name)
        self.assertIsInstance(result, float, "QSRate should return a float")
        self.assertGreaterEqual(result, 0, "QSRate should be non-negative")

if __name__ == "__main__":
    unittest.main()
