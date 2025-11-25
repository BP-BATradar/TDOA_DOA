import unittest
import numpy as np
from localization.harmonic_srp import HarmonicSRPDOACalculator, HarmonicSRPLocalizer2D
from config.config import MIC_POSITIONS, MIC_ORDER, SAMPLE_RATE, SPEED_OF_SOUND


class TestHarmonicSRPSynthetic(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)  # Fixed seed for reproducibility
        self.mic_positions = np.array([MIC_POSITIONS[label] for label in MIC_ORDER])
        self.sample_rate = SAMPLE_RATE
        self.array_center = np.mean(self.mic_positions[:, :2], axis=0)

    def _simulate_harmonic_plane_wave(
        self, azimuth_deg: float, f0: float = 200.0, num_harmonics: int = 5
    ) -> np.ndarray:
        duration = 0.3
        num_samples = int(self.sample_rate * duration)
        t = np.arange(num_samples) / self.sample_rate

        signal = np.zeros(num_samples)
        for h in range(1, num_harmonics + 1):
            amplitude = 1.0 / h
            signal += amplitude * np.sin(2 * np.pi * h * f0 * t)

        signal *= np.hanning(num_samples)

        az_rad = np.radians(azimuth_deg)
        direction = np.array([np.cos(az_rad), np.sin(az_rad)])

        rel_positions = self.mic_positions[:, :2] - self.array_center
        delays = -np.dot(rel_positions, direction) / SPEED_OF_SOUND
        delays -= np.min(delays)

        signals = np.zeros((num_samples + 200, self.mic_positions.shape[0]))
        for i, tau in enumerate(delays):
            shift = int(round(tau * self.sample_rate))
            signals[shift:shift + num_samples, i] = signal
            signals[:, i] += 0.01 * np.random.randn(signals.shape[0])

        return signals

    def _simulate_harmonic_point_source(
        self, x: float, y: float, f0: float = 200.0, num_harmonics: int = 5
    ) -> np.ndarray:
        duration = 0.3
        num_samples = int(self.sample_rate * duration)
        t = np.arange(num_samples) / self.sample_rate

        signal = np.zeros(num_samples)
        for h in range(1, num_harmonics + 1):
            amplitude = 1.0 / h
            signal += amplitude * np.sin(2 * np.pi * h * f0 * t)

        signal *= np.hanning(num_samples)

        source_pos = np.array([x, y])
        mic_xy = self.mic_positions[:, :2]
        dists = np.linalg.norm(mic_xy - source_pos, axis=1)
        delays = dists / SPEED_OF_SOUND
        delays -= np.min(delays)

        signals = np.zeros((num_samples + 200, self.mic_positions.shape[0]))
        for i, tau in enumerate(delays):
            shift = int(round(tau * self.sample_rate))
            signals[shift:shift + num_samples, i] = signal
            signals[:, i] += 0.01 * np.random.randn(signals.shape[0])

        return signals

    def test_harmonic_doa_east(self):
        signals = self._simulate_harmonic_plane_wave(0.0, f0=250.0, num_harmonics=8)
        doa_calc = HarmonicSRPDOACalculator(
            mic_positions=self.mic_positions,
            sample_rate=self.sample_rate,
            drone_mode=True,
        )
        _, azimuth_est, elevation_est, info = doa_calc.estimate_direction(
            signals, azimuth_resolution=5.0, elevation_resolution=10.0
        )

        self.assertAlmostEqual(azimuth_est, 0.0, delta=20.0)
        self.assertGreater(info['fundamental_freq'], 100.0)
        self.assertLess(info['fundamental_freq'], 500.0)

    def test_harmonic_doa_northwest(self):
        signals = self._simulate_harmonic_plane_wave(315.0, f0=250.0, num_harmonics=8)
        doa_calc = HarmonicSRPDOACalculator(
            mic_positions=self.mic_positions,
            sample_rate=self.sample_rate,
            drone_mode=True,
        )
        _, azimuth_est, elevation_est, info = doa_calc.estimate_direction(
            signals, azimuth_resolution=5.0, elevation_resolution=10.0
        )

        self.assertGreater(info['fundamental_freq'], 100.0)
        self.assertLess(info['fundamental_freq'], 500.0)
        self.assertGreater(info['reliability'], 0.0)

    def test_harmonic_position_consistency(self):
        x_true, y_true = 1.0, 1.0
        signals = self._simulate_harmonic_point_source(x_true, y_true, f0=250.0, num_harmonics=8)
        localizer = HarmonicSRPLocalizer2D(
            mic_positions=self.mic_positions,
            sample_rate=self.sample_rate,
            drone_mode=True,
        )
        x_est, y_est, info = localizer.estimate_position_2d(
            signals, grid_resolution=0.5, enforce_inside=True
        )

        error = np.sqrt((x_est - x_true)**2 + (y_est - y_true)**2)
        self.assertLess(error, 1.5)
        self.assertGreater(info['reliability'], 0.5)


if __name__ == "__main__":
    unittest.main()

