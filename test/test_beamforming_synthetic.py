import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import numpy as np

from localization.beamforming import BeamformingDOACalculator, BeamformingLocalizer2D
from config.config import SAMPLE_RATE, MIC_POSITIONS, MIC_ORDER, SPEED_OF_SOUND


class TestBeamformingSynthetic(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)  # Fixed seed for reproducibility
        self.mic_positions = np.array([MIC_POSITIONS[label] for label in MIC_ORDER])
        self.sample_rate = SAMPLE_RATE
        self.speed_of_sound = SPEED_OF_SOUND
        self.array_center = np.mean(self.mic_positions[:, :2], axis=0)

    def _simulate_far_field_plane_wave(self, azimuth_deg: float, duration: float = 0.25):
        az_rad = np.radians(azimuth_deg)
        direction = np.array([np.cos(az_rad), np.sin(az_rad)])

        num_samples = int(self.sample_rate * duration)
        t = np.arange(num_samples) / float(self.sample_rate)

        base_freq = 400.0
        base_signal = np.sin(2 * np.pi * base_freq * t)
        base_signal += 0.5 * np.sin(2 * np.pi * 2 * base_freq * t)
        base_signal += 0.25 * np.sin(2 * np.pi * 3 * base_freq * t)

        base_signal *= np.hanning(num_samples)

        signals = np.zeros((num_samples, self.mic_positions.shape[0]), dtype=float)

        ref_pos = self.array_center
        ref_delay = 0.0
        delays = []
        for pos in self.mic_positions[:, :2]:
            rel = pos - ref_pos
            projection = np.dot(rel, direction)
            tau = -projection / self.speed_of_sound
            delays.append(tau)
            if tau < ref_delay:
                ref_delay = tau

        delays = np.array(delays) - ref_delay

        for i, tau in enumerate(delays):
            shift_samples = int(round(tau * self.sample_rate))
            if shift_samples >= 0:
                signals[shift_samples:, i] = base_signal[: num_samples - shift_samples]
            else:
                shift = -shift_samples
                signals[: num_samples - shift, i] = base_signal[shift:]

            signals[:, i] += 0.01 * np.random.randn(num_samples)

        return signals

    def test_beamforming_doa_east(self):
        azimuth_true = 0.0
        signals = self._simulate_far_field_plane_wave(azimuth_true)

        doa_calc = BeamformingDOACalculator(
            mic_positions=self.mic_positions,
            sample_rate=self.sample_rate,
            drone_mode=True,
        )

        _, azimuth_est, _, _ = doa_calc.estimate_direction(
            signals,
            azimuth_resolution=1.0,
        )

        self.assertAlmostEqual(azimuth_est, azimuth_true, delta=10.0)

    def test_beamforming_doa_northwest(self):
        azimuth_true = 135.0
        signals = self._simulate_far_field_plane_wave(azimuth_true)

        doa_calc = BeamformingDOACalculator(
            mic_positions=self.mic_positions,
            sample_rate=self.sample_rate,
            drone_mode=True,
        )

        _, azimuth_est, _, _ = doa_calc.estimate_direction(
            signals,
            azimuth_resolution=1.0,
        )

        diff = (azimuth_est - azimuth_true + 180.0) % 360.0 - 180.0
        self.assertLessEqual(abs(diff), 15.0)

    def test_beamforming_position_consistency(self):
        true_pos = np.array([1.0, 1.0])

        num_samples = int(self.sample_rate * 0.25)
        t = np.arange(num_samples) / float(self.sample_rate)
        base_freq = 400.0
        base_signal = np.sin(2 * np.pi * base_freq * t) * np.hanning(num_samples)

        mic_xy = self.mic_positions[:, :2]
        distances = np.linalg.norm(mic_xy - true_pos, axis=1)
        arrival_times = distances / self.speed_of_sound

        min_arrival = np.min(arrival_times)
        arrival_times = arrival_times - min_arrival

        signals = np.zeros((num_samples + int(np.max(arrival_times) * self.sample_rate) + 10,
                            self.mic_positions.shape[0]),
                           dtype=float)

        for i, tau in enumerate(arrival_times):
            shift_samples = int(round(tau * self.sample_rate))
            start = shift_samples
            end = start + num_samples
            signals[start:end, i] = base_signal
            signals[:, i] += 0.01 * np.random.randn(signals.shape[0])

        localizer = BeamformingLocalizer2D(
            mic_positions=self.mic_positions,
            sample_rate=self.sample_rate,
            drone_mode=True,
        )

        x_est, y_est, _ = localizer.estimate_position_2d(
            signals,
            grid_resolution=0.5,
            enforce_inside=True,
        )

        self.assertAlmostEqual(x_est, true_pos[0], delta=1.0)
        self.assertAlmostEqual(y_est, true_pos[1], delta=1.0)


if __name__ == "__main__":
    unittest.main()


