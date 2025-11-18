
import unittest
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from localization.tdoa import TDOACalculator
from localization.multilateration import MultilaterationCalculator
from localization.doa import DOACalculator
from config.config import SAMPLE_RATE, SPEED_OF_SOUND, MIC_POSITIONS, MIC_ORDER, REFERENCE_MIC_INDEX

class TestSyntheticTDOA(unittest.TestCase):
    def setUp(self):
        self.mic_positions = np.array([MIC_POSITIONS[label] for label in MIC_ORDER])
        self.ref_idx = REFERENCE_MIC_INDEX
        self.ref_pos = self.mic_positions[self.ref_idx]
        self.speed_of_sound = SPEED_OF_SOUND
        self.sample_rate = SAMPLE_RATE

    def test_doa_ideal(self):
        """Test DOA calculation with perfect theoretical TDOAs"""
        # Source far away at East (100, 0, 0) relative to array center?
        # Array is 0,0 to 3,3. Center 1.5, 1.5.
        # Let's put source at (101.5, 1.5, 0). East of center.
        source_pos = np.array([101.5, 1.5, 0.0])
        
        # Calculate true distances
        distances = np.linalg.norm(self.mic_positions - source_pos, axis=1)
        ref_dist = distances[self.ref_idx]
        true_tdoas = (distances - ref_dist) / self.speed_of_sound
        
        # Filter reference
        tdoas_input = np.delete(true_tdoas, self.ref_idx)
        
        doa_calc = DOACalculator(self.mic_positions, self.ref_idx)
        direction, azimuth, elevation = doa_calc.calculate_direction(tdoas_input)
        
        print(f"\nDOA Ideal Test:")
        print(f"  Source: {source_pos}")
        print(f"  Direction: {direction}")
        print(f"  Azimuth: {azimuth}")
        
        # Should be roughly East (1, 0, 0) -> Azimuth 0
        # Wait, source is (101.5, 1.5). Array center (1.5, 1.5).
        # Vector is (100, 0). East.
        
        np.testing.assert_allclose(direction[:2], [1, 0], atol=0.1)
        self.assertAlmostEqual(azimuth, 0, delta=5)

    def test_multilateration_ideal(self):
        """Test multilateration with perfect theoretical TDOAs"""
        # Define a source position inside the array (e.g., 1m, 1m)
        source_pos = np.array([1.0, 1.0, 0.0])
        
        # Calculate true distances
        distances = np.linalg.norm(self.mic_positions - source_pos, axis=1)
        
        # Calculate true TDOAs relative to reference mic
        # TDOA_i = (dist_i - dist_ref) / speed_of_sound
        ref_dist = distances[self.ref_idx]
        true_tdoas = (distances - ref_dist) / self.speed_of_sound
        
        # Run multilateration
        mlat = MultilaterationCalculator(
            mic_positions=self.mic_positions,
            reference_mic=self.ref_idx,
            speed_of_sound=self.speed_of_sound
        )
        
        x, y, info = mlat.calculate_position_2d(true_tdoas)
        
        print(f"\nMultilateration Ideal Test:")
        print(f"  True Pos: {source_pos[:2]}")
        print(f"  Calc Pos: {x:.4f}, {y:.4f}")
        print(f"  Cost: {info['cost']}")
        
        np.testing.assert_allclose([x, y], source_pos[:2], atol=0.01)

    def test_tdoa_calculation_ideal(self):
        """Test TDOA calculation with synthesized delayed signals"""
        # Define a source position
        source_pos = np.array([1.0, 1.0, 0.0])
        
        # Calculate delays
        distances = np.linalg.norm(self.mic_positions - source_pos, axis=1)
        ref_dist = distances[self.ref_idx]
        true_tdoas = (distances - ref_dist) / self.speed_of_sound
        
        # Generate signal (white noise)
        duration = 0.1 # seconds
        n_samples = int(duration * self.sample_rate)
        base_signal = np.random.randn(n_samples)
        
        # Create signals for each mic with appropriate delay
        signals = []
        
        # Find max delay to ensure we don't shift out of bounds
        # We need positive shifts for later arrivals
        # Delay relative to what? 
        # Let's say t=0 is when sound leaves source.
        # Arrival at mic i is at t = dist_i / c.
        # Sample index = (dist_i / c) * sr.
        
        arrival_samples = (distances / self.speed_of_sound) * self.sample_rate
        min_arrival = np.min(arrival_samples)
        
        # Normalize so earliest arrival is at some offset (e.g. 1000 samples) to avoid negative indices
        offset = 1000
        relative_arrival_samples = arrival_samples - min_arrival + offset
        
        # Create a longer buffer to hold delayed signals
        buffer_len = n_samples + int(np.max(relative_arrival_samples)) + 1000
        
        mic_signals = np.zeros((buffer_len, 4))
        
        for i in range(4):
            start_idx = int(relative_arrival_samples[i])
            end_idx = start_idx + n_samples
            mic_signals[start_idx:end_idx, i] = base_signal
            
            # Add some noise
            mic_signals[:, i] += np.random.randn(buffer_len) * 0.01

        # Calculate TDOA
        tdoa_calc = TDOACalculator(
            sample_rate=self.sample_rate,
            reference_mic=self.ref_idx,
            use_gcc_phat=True
        )
        
        calc_tdoas = tdoa_calc.calculate_tdoa(mic_signals)
        
        # Filter true TDOAs to remove reference mic (which is 0)
        true_tdoas_filtered = np.delete(true_tdoas, self.ref_idx)
        
        print(f"\nTDOA Calculation Ideal Test:")
        print(f"  True TDOAs: {true_tdoas_filtered}")
        print(f"  Calc TDOAs: {calc_tdoas}")
        print(f"  Diff: {calc_tdoas - true_tdoas_filtered}")
        
        # Check if correlation is reliable
        is_reliable = tdoa_calc.is_correlation_reliable()
        print(f"  Reliable: {is_reliable}")
        
        # Tolerance: 1 sample = 1/16000 = 62.5 microseconds
        # We allow a few samples of error
        np.testing.assert_allclose(calc_tdoas, true_tdoas_filtered, atol=5/self.sample_rate)

if __name__ == '__main__':
    unittest.main()

