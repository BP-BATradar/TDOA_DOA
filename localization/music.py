import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as scipy_signal

from config.config import SPEED_OF_SOUND, SAMPLE_RATE


class MusicBase:
    def __init__(
        self,
        mic_positions: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        num_sources: int = 1,
        drone_mode: bool = True,
        snr_threshold: float = 3.0,
    ):
        self.mic_positions = np.asarray(mic_positions, dtype=float)
        self.sample_rate = int(sample_rate)
        self.num_sources = max(1, int(num_sources))
        self.drone_mode = bool(drone_mode)
        self.snr_threshold = float(snr_threshold)

        if self.mic_positions.ndim != 2 or self.mic_positions.shape[1] != 3:
            raise ValueError("mic_positions must have shape (N, 3)")

        self.num_mics = self.mic_positions.shape[0]
        if self.num_mics < 3:
            raise ValueError("Need at least 3 microphones for MUSIC")

        self.array_center = np.mean(self.mic_positions[:, :2], axis=0)
        self.xy_min = np.min(self.mic_positions[:, :2], axis=0)
        self.xy_max = np.max(self.mic_positions[:, :2], axis=0)

        # Drone-specific frequency bands based on typical propeller harmonics
        # Drones typically have fundamental at 100-300 Hz with many harmonics
        if self.drone_mode:
            self.frequency_bands = [
                (100, 250, 1.0),    # Fundamental range
                (250, 500, 0.9),    # First harmonic range
                (500, 1000, 0.7),   # Higher harmonics
                (1000, 2000, 0.5),  # Even higher harmonics
                (2000, 4000, 0.3),  # Upper range
            ]
        else:
            self.frequency_bands = [(200, 4000, 1.0)]

        self.last_band_results: List[Dict] = []
        self.last_detected_frequencies: List[float] = []

    def _preprocess_channel(self, sig: np.ndarray) -> np.ndarray:
        sig = np.asarray(sig, dtype=float).flatten()
        if sig.size == 0:
            return sig

        if not self.drone_mode:
            return sig - np.mean(sig)

        nyquist = self.sample_rate / 2.0
        
        # Gentler highpass - keep the fundamental (typically 100-300 Hz)
        hp_cutoff = 60.0 / nyquist
        hp_cutoff = min(max(hp_cutoff, 0.001), 0.99)
        sos_highpass = scipy_signal.butter(2, hp_cutoff, btype="highpass", output="sos")
        sig = scipy_signal.sosfiltfilt(sos_highpass, sig)

        sig = sig - np.mean(sig)
        
        # Tukey window to reduce edge effects
        window = scipy_signal.windows.tukey(len(sig), alpha=0.1)
        sig = sig * window

        # Notch filters for power line interference
        for notch_freq in [50.0, 60.0]:
            if notch_freq < nyquist * 0.9:
                Q = 30.0
                b, a = scipy_signal.iirnotch(notch_freq, Q, self.sample_rate)
                sig = scipy_signal.filtfilt(b, a, sig)

        return sig

    def _apply_bandpass_filter(
        self, sig: np.ndarray, lowcut: float, highcut: float
    ) -> np.ndarray:
        nyquist = self.sample_rate / 2.0
        low = max(0.01, min(lowcut / nyquist, 0.99))
        high = max(0.01, min(highcut / nyquist, 0.99))

        if low >= high:
            return sig

        sos = scipy_signal.butter(4, [low, high], btype="band", output="sos")
        return scipy_signal.sosfiltfilt(sos, sig)

    @staticmethod
    def _estimate_snr(sig: np.ndarray, noise_percentile: float = 20.0) -> float:
        energy = sig ** 2
        noise_energy = np.percentile(energy, noise_percentile)
        signal_energy = np.mean(energy)

        if noise_energy <= 1e-12:
            return 100.0

        snr_linear = signal_energy / noise_energy
        return 10.0 * np.log10(max(snr_linear, 1e-12))

    def _detect_dominant_frequencies(self, sig: np.ndarray, num_peaks: int = 5) -> List[float]:
        n_fft = min(len(sig), 8192)
        windowed = sig[:n_fft] * np.hanning(n_fft)
        spectrum = np.abs(np.fft.rfft(windowed, n=n_fft))
        freqs = np.fft.rfftfreq(n_fft, 1.0 / self.sample_rate)
        
        # Find peaks in spectrum (only in relevant range 80-5000 Hz)
        min_idx = int(80 * n_fft / self.sample_rate)
        max_idx = int(min(5000, self.sample_rate/2 - 100) * n_fft / self.sample_rate)
        
        search_spectrum = spectrum[min_idx:max_idx]
        search_freqs = freqs[min_idx:max_idx]
        
        if len(search_spectrum) < 10:
            return [400.0]
        
        # Find local maxima
        peaks, properties = scipy_signal.find_peaks(search_spectrum, height=np.max(search_spectrum) * 0.1, distance=5)
        
        if len(peaks) == 0:
            return [400.0]
        
        # Sort by height and take top peaks
        heights = properties['peak_heights']
        sorted_idx = np.argsort(heights)[::-1][:num_peaks]
        peak_indices = peaks[sorted_idx]
        
        dominant_freqs = [float(search_freqs[idx]) for idx in peak_indices]
        self.last_detected_frequencies = dominant_freqs
        return dominant_freqs

    def _prepare_signals(self, audio_signals: np.ndarray) -> np.ndarray:
        audio_signals = np.asarray(audio_signals, dtype=float)
        if audio_signals.ndim != 2:
            raise ValueError("audio_signals must have shape (num_samples, num_mics)")
        if audio_signals.shape[1] != self.num_mics:
            raise ValueError(
                f"Expected {self.num_mics} microphones, got {audio_signals.shape[1]}"
            )

        processed = np.zeros_like(audio_signals, dtype=float)
        for i in range(self.num_mics):
            processed[:, i] = self._preprocess_channel(audio_signals[:, i])
        return processed

    def _compute_covariance_matrix(self, signals: np.ndarray) -> np.ndarray:
        # Use analytic signal (Hilbert transform) for narrowband sources
        analytic = scipy_signal.hilbert(signals, axis=0)
        
        # Compute sample covariance matrix
        n_samples = analytic.shape[0]
        R = np.dot(analytic.conj().T, analytic) / n_samples
        
        # Ensure Hermitian
        R = 0.5 * (R + R.conj().T)
        
        # Diagonal loading for numerical stability
        trace_R = np.trace(R)
        if np.abs(trace_R) > 1e-10:
            loading = 0.01 * trace_R / self.num_mics
            R = R + loading * np.eye(self.num_mics)
        
        return R

    def _compute_band_subspaces(
        self, audio_signals: np.ndarray
    ) -> List[Dict]:
        signals = self._prepare_signals(audio_signals)
        band_info: List[Dict] = []
        self.last_band_results = []

        for band_idx, (lowcut, highcut, base_weight) in enumerate(self.frequency_bands):
            band_signals = np.zeros_like(signals)
            snr_values = []

            for mic_idx in range(self.num_mics):
                filtered = self._apply_bandpass_filter(
                    signals[:, mic_idx], lowcut, highcut
                )
                band_signals[:, mic_idx] = filtered
                snr_values.append(self._estimate_snr(filtered))

            avg_snr = float(np.mean(snr_values)) if snr_values else 0.0
            if avg_snr < self.snr_threshold:
                continue

            # Compute covariance matrix
            R = self._compute_covariance_matrix(band_signals)

            # Eigendecomposition
            eigenvalues, eigenvectors = np.linalg.eigh(R)
            sort_idx = np.argsort(eigenvalues)
            eigenvalues = eigenvalues[sort_idx]
            eigenvectors = eigenvectors[:, sort_idx]

            # Noise subspace: eigenvectors corresponding to smallest eigenvalues
            noise_dim = max(self.num_mics - self.num_sources, 1)
            noise_subspace = eigenvectors[:, :noise_dim]

            # Quality metric
            noise_power = np.mean(np.abs(eigenvalues[:noise_dim]))
            signal_power = np.mean(np.abs(eigenvalues[noise_dim:]))
            quality = signal_power / (noise_power + 1e-12)

            adaptive_weight = base_weight * (1.0 + avg_snr / 20.0) * min(quality / 10.0, 2.0)
            adaptive_weight = max(0.0, adaptive_weight)

            central_freq = np.sqrt(lowcut * highcut)

            info = {
                "band": (lowcut, highcut),
                "band_idx": band_idx,
                "snr": avg_snr,
                "quality": quality,
                "weight": adaptive_weight,
                "noise_subspace": noise_subspace,
                "frequency": central_freq,
                "eigenvalues": eigenvalues,
            }
            band_info.append(info)
            self.last_band_results.append(info)

        return band_info

    def _steering_vector_plane_wave(
        self, azimuth_deg: float, frequency_hz: float
    ) -> np.ndarray:
        az_rad = np.radians(azimuth_deg)
        # Direction FROM which the wave arrives (towards array)
        direction = np.array([np.cos(az_rad), np.sin(az_rad)])
        
        # Positions relative to array center
        rel_positions = self.mic_positions[:, :2] - self.array_center
        
        # For plane wave arriving FROM direction:
        # Mics further along 'direction' are CLOSER to the source, receive signal FIRST
        # So delay = -dot(rel_pos, direction) / c (negative for mics in direction of source)
        tau = -np.dot(rel_positions, direction) / SPEED_OF_SOUND
        
        # Phase = -2*pi*f*tau (negative because delay causes phase lag)
        phase = -2j * np.pi * frequency_hz * tau
        steering = np.exp(phase)
        
        # Normalize
        return steering / np.sqrt(self.num_mics)

    def _steering_vector_position(
        self, position: Tuple[float, float], frequency_hz: float
    ) -> np.ndarray:
        x, y = position
        pos = np.array([x, y])
        mic_xy = self.mic_positions[:, :2]
        
        # Distance from source to each mic
        dists = np.linalg.norm(mic_xy - pos, axis=1)
        
        # Time of arrival at each mic
        tau = dists / SPEED_OF_SOUND
        
        # Reference to earliest arrival (closest mic)
        tau = tau - np.min(tau)
        
        # Phase delay
        phase = -2j * np.pi * frequency_hz * tau
        steering = np.exp(phase)
        
        return steering / np.sqrt(self.num_mics)

    @staticmethod
    def _music_spectrum_value(
        steering: np.ndarray, noise_subspace: np.ndarray
    ) -> float:
        # MUSIC spectrum: P(theta) = 1 / |a^H * En * En^H * a|
        # where a is steering vector and En is noise subspace
        projection = np.dot(noise_subspace.conj().T, steering)
        denom = np.dot(projection.conj(), projection)
        denom_mag = np.abs(denom)
        
        if denom_mag <= 1e-12:
            return 1e12
        return 1.0 / denom_mag


class MusicLocalizer2D(MusicBase):
    def estimate_position_2d(
        self,
        audio_signals: np.ndarray,
        grid_resolution: float = 0.5,
        enforce_inside: bool = True,
    ) -> Tuple[float, float, Dict]:
        band_info = self._compute_band_subspaces(audio_signals)
        
        if not band_info:
            # Fallback: use full bandwidth
            signals = self._prepare_signals(audio_signals)
            R = self._compute_covariance_matrix(signals)
            eigenvalues, eigenvectors = np.linalg.eigh(R)
            sort_idx = np.argsort(eigenvalues)
            eigenvectors = eigenvectors[:, sort_idx]
            noise_dim = max(self.num_mics - self.num_sources, 1)
            noise_subspace = eigenvectors[:, :noise_dim]
            
            band_info = [{
                "band": (100, 4000),
                "snr": 10.0,
                "quality": 1.0,
                "weight": 1.0,
                "noise_subspace": noise_subspace,
                "frequency": 800.0,
            }]

        xy_min = self.xy_min
        xy_max = self.xy_max
        span = float(np.max(xy_max - xy_min))
        margin = 0.0 if enforce_inside else 0.5 * span

        x_vals = np.arange(xy_min[0] - margin, xy_max[0] + margin + grid_resolution, grid_resolution)
        y_vals = np.arange(xy_min[1] - margin, xy_max[1] + margin + grid_resolution, grid_resolution)

        if x_vals.size == 0 or y_vals.size == 0:
            raise RuntimeError("Empty search grid for MUSIC localization")

        spectrum_grid = np.zeros((y_vals.size, x_vals.size), dtype=float)
        total_weight = sum(info["weight"] for info in band_info) or 1.0

        for info in band_info:
            weight = info["weight"] / total_weight
            noise_subspace = info["noise_subspace"]
            freq = info["frequency"]

            for yi, y in enumerate(y_vals):
                for xi, x in enumerate(x_vals):
                    steering = self._steering_vector_position((x, y), freq)
                    value = self._music_spectrum_value(steering, noise_subspace)
                    spectrum_grid[yi, xi] += weight * value

        max_idx = int(np.argmax(spectrum_grid))
        best_y_idx, best_x_idx = np.unravel_index(max_idx, spectrum_grid.shape)
        best_x = float(x_vals[best_x_idx])
        best_y = float(y_vals[best_y_idx])

        peak_value = float(spectrum_grid[best_y_idx, best_x_idx])
        mean_value = float(np.mean(spectrum_grid))
        std_value = float(np.std(spectrum_grid))
        reliability = (
            (peak_value - mean_value) / std_value if std_value > 1e-9 else 0.0
        )

        info = {
            "success": True,
            "x_grid": x_vals,
            "y_grid": y_vals,
            "spectrum_grid": spectrum_grid,
            "peak_value": peak_value,
            "mean_value": mean_value,
            "std_value": std_value,
            "reliability": reliability,
            "band_results": self.last_band_results,
        }

        return best_x, best_y, info


class MusicDOACalculator(MusicBase):
    def __init__(
        self,
        mic_positions: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        num_sources: int = 1,
        drone_mode: bool = True,
    ):
        super().__init__(
            mic_positions=mic_positions,
            sample_rate=sample_rate,
            num_sources=num_sources,
            drone_mode=drone_mode,
        )

    def estimate_direction(
        self,
        audio_signals: np.ndarray,
        azimuth_resolution: float = 1.0,
        grid_resolution: float = 0.5,
        enforce_inside: bool = True,
    ) -> Tuple[np.ndarray, float, float, Dict]:
        band_info = self._compute_band_subspaces(audio_signals)
        
        if not band_info:
            signals = self._prepare_signals(audio_signals)
            R = self._compute_covariance_matrix(signals)
            eigenvalues, eigenvectors = np.linalg.eigh(R)
            sort_idx = np.argsort(eigenvalues)
            eigenvectors = eigenvectors[:, sort_idx]
            noise_dim = max(self.num_mics - self.num_sources, 1)
            noise_subspace = eigenvectors[:, :noise_dim]
            
            band_info = [{
                "band": (100, 4000),
                "snr": 10.0,
                "quality": 1.0,
                "weight": 1.0,
                "noise_subspace": noise_subspace,
                "frequency": 800.0,
            }]

        # Search over azimuth angles
        azimuths = np.arange(0, 360, azimuth_resolution)
        spectrum = np.zeros(len(azimuths), dtype=float)
        total_weight = sum(info["weight"] for info in band_info) or 1.0

        for info in band_info:
            weight = info["weight"] / total_weight
            noise_subspace = info["noise_subspace"]
            freq = info["frequency"]

            for az_idx, az in enumerate(azimuths):
                steering = self._steering_vector_plane_wave(az, freq)
                value = self._music_spectrum_value(steering, noise_subspace)
                spectrum[az_idx] += weight * value

        # Find peak
        best_idx = int(np.argmax(spectrum))
        best_azimuth = float(azimuths[best_idx])
        elevation = 0.0

        az_rad = np.radians(best_azimuth)
        direction_vector = np.array(
            [np.cos(az_rad), np.sin(az_rad), 0.0], dtype=float
        )

        peak_value = float(spectrum[best_idx])
        mean_value = float(np.mean(spectrum))
        std_value = float(np.std(spectrum))
        reliability = (
            (peak_value - mean_value) / std_value if std_value > 1e-9 else 0.0
        )

        info_dict = {
            "success": True,
            "azimuths": azimuths,
            "spectrum": spectrum,
            "peak_value": peak_value,
            "mean_value": mean_value,
            "std_value": std_value,
            "reliability": reliability,
            "band_results": self.last_band_results,
        }

        return direction_vector, best_azimuth, elevation, info_dict


__all__ = ["MusicDOACalculator", "MusicLocalizer2D"]
