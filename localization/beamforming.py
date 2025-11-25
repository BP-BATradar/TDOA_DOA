import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from typing import Tuple, Dict, List, Optional
from scipy import signal as scipy_signal

from config.config import SPEED_OF_SOUND, MAX_TDOA


class BeamformingLocalizer2D:
    def __init__(
        self,
        mic_positions: np.ndarray,
        sample_rate: int,
        speed_of_sound: float = SPEED_OF_SOUND,
        search_margin_factor: float = 3.0,
        max_lag_seconds: Optional[float] = None,
        drone_mode: bool = True,
    ):
        self.mic_positions = np.asarray(mic_positions, dtype=float)
        self.sample_rate = int(sample_rate)
        self.speed_of_sound = float(speed_of_sound)
        self.search_margin_factor = float(search_margin_factor)
        self.max_lag_seconds = max_lag_seconds
        self.drone_mode = bool(drone_mode)

        if self.mic_positions.ndim != 2 or self.mic_positions.shape[1] != 3:
            raise ValueError("mic_positions must be an array of shape (N, 3)")

        self.num_mics = self.mic_positions.shape[0]
        if self.num_mics < 3:
            raise ValueError("Need at least 3 microphones for 2D localization")

        self.xy_min = np.min(self.mic_positions[:, :2], axis=0)
        self.xy_max = np.max(self.mic_positions[:, :2], axis=0)
        self.array_center = np.mean(self.mic_positions[:, :2], axis=0)

        # Drone-specific frequency bands - designed for propeller harmonics
        # Typical drone fundamental: 100-300 Hz with harmonics
        if self.drone_mode:
            self.frequency_bands = [
                (80, 200, 1.0),      # Fundamental range  
                (200, 400, 0.9),     # First harmonic
                (400, 800, 0.8),     # Second harmonic
                (800, 1600, 0.6),    # Higher harmonics
                (1600, 3200, 0.4),   # Upper range
            ]
        else:
            self.frequency_bands = [(200, 4000, 1.0)]

        # Cache for diagnostics
        self.last_pair_correlations: Dict[Tuple[int, int], np.ndarray] = {}
        self.last_band_correlations: Dict[Tuple[int, int, int], np.ndarray] = {}
        self.last_band_weights: Dict[int, float] = {}
        self.last_lag_indices: Optional[np.ndarray] = None
        self.last_grid_x: Optional[np.ndarray] = None
        self.last_grid_y: Optional[np.ndarray] = None
        self.last_response_grid: Optional[np.ndarray] = None
        self.last_band_results: List[Dict] = []

    def _preprocess_channel(self, sig: np.ndarray) -> np.ndarray:
        sig = np.asarray(sig, dtype=float).flatten()
        if sig.size == 0:
            return sig

        if not self.drone_mode:
            sig = sig - np.mean(sig)
            return sig

        nyquist = self.sample_rate / 2.0

        # Gentle highpass at 60 Hz to remove wind rumble but keep fundamental
        hp_cutoff_norm = 60.0 / nyquist
        hp_cutoff_norm = min(max(hp_cutoff_norm, 0.001), 0.99)
        sos_highpass = scipy_signal.butter(2, hp_cutoff_norm, btype="highpass", output="sos")
        sig = scipy_signal.sosfiltfilt(sos_highpass, sig)

        # Detrend and window
        sig = sig - np.mean(sig)
        window = scipy_signal.windows.tukey(len(sig), alpha=0.1)
        sig = sig * window

        # Notch filters for power line interference
        for notch_freq in [50.0, 60.0]:
            if notch_freq < nyquist * 0.9:
                Q = 30.0
                b, a = scipy_signal.iirnotch(notch_freq, Q, self.sample_rate)
                sig = scipy_signal.filtfilt(b, a, sig)

        return sig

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

    def _apply_bandpass_filter(self, sig: np.ndarray, lowcut: float, highcut: float) -> np.ndarray:
        nyquist = self.sample_rate / 2.0
        low = lowcut / nyquist
        high = highcut / nyquist

        low = max(0.01, min(low, 0.99))
        high = max(0.01, min(high, 0.99))

        if low >= high:
            return sig

        sos = scipy_signal.butter(4, [low, high], btype="band", output="sos")
        filtered = scipy_signal.sosfiltfilt(sos, sig)
        return filtered

    def _estimate_snr(self, sig: np.ndarray, noise_percentile: float = 20) -> float:
        energy = sig ** 2
        noise_energy = np.percentile(energy, noise_percentile)
        signal_energy = np.mean(energy)

        if noise_energy < 1e-10:
            return 100.0

        snr_linear = signal_energy / noise_energy
        snr_db = 10 * np.log10(snr_linear) if snr_linear > 0 else 0.0
        return snr_db

    def _compute_gcc_phat(
        self, sig1: np.ndarray, sig2: np.ndarray, 
        band_limits: Optional[Tuple[float, float]] = None
    ) -> np.ndarray:
        n = len(sig1) + len(sig2) - 1
        n_fft = 1 << int(np.ceil(np.log2(n)))
        
        fft1 = np.fft.fft(sig1, n=n_fft)
        fft2 = np.fft.fft(sig2, n=n_fft)
        
        cross_spectrum = fft1 * np.conj(fft2)
        
        if band_limits is not None:
            low, high = band_limits
            freqs = np.fft.fftfreq(n_fft, d=1.0/self.sample_rate)
            abs_freqs = np.abs(freqs)
            
            # Create mask for passband
            mask = (abs_freqs >= low) & (abs_freqs <= high)
            
            # Only whiten within band
            cross_phat = np.zeros_like(cross_spectrum)
            mag = np.abs(cross_spectrum)
            valid = mask & (mag > 1e-10)
            cross_phat[valid] = cross_spectrum[valid] / mag[valid]
        else:
            mag = np.abs(cross_spectrum)
            cross_phat = np.where(mag > 1e-10, cross_spectrum / mag, 0)
        
        correlation = np.fft.ifft(cross_phat).real
        correlation = np.fft.fftshift(correlation)
        
        return correlation

    def _compute_pairwise_correlations(self, audio_signals: np.ndarray) -> None:
        signals = self._prepare_signals(audio_signals)
        num_samples = signals.shape[0]

        # Calculate max lag based on array geometry
        max_dist = np.max([np.linalg.norm(self.mic_positions[i] - self.mic_positions[j])
                          for i in range(self.num_mics) for j in range(i+1, self.num_mics)])
        
        if self.max_lag_seconds is not None:
            max_lag_samples = int(self.max_lag_seconds * self.sample_rate)
        else:
            max_lag_samples = int(max_dist / self.speed_of_sound * self.sample_rate * 1.5)

        n = 2 * num_samples - 1
        n_fft = 1 << int(np.ceil(np.log2(n)))
        max_lag_samples = max(1, min(max_lag_samples, n_fft // 2))

        lag_indices = np.arange(-max_lag_samples, max_lag_samples + 1, dtype=int)
        
        # Multi-band processing
        band_correlations: Dict[Tuple[int, int, int], np.ndarray] = {}
        band_weights: Dict[int, float] = {}
        band_results: List[Dict] = []

        for band_idx, (lowcut, highcut, band_weight) in enumerate(self.frequency_bands):
            # Filter signals for this band
            band_signals = np.zeros_like(signals, dtype=float)
            band_snrs = []
            
            for mic_idx in range(self.num_mics):
                band_sig = self._apply_bandpass_filter(signals[:, mic_idx], lowcut, highcut)
                band_signals[:, mic_idx] = band_sig
                snr = self._estimate_snr(band_sig)
                band_snrs.append(snr)
            
            avg_snr = np.mean(band_snrs) if band_snrs else 0.0
            
            # Skip bands with very low SNR
            if avg_snr < 3.0:
                continue
            
            # Compute pairwise correlations for this band
            peak_qualities = []
            for i in range(self.num_mics):
                for j in range(i + 1, self.num_mics):
                    correlation = self._compute_gcc_phat(
                        band_signals[:, i], band_signals[:, j],
                        band_limits=(lowcut, highcut)
                    )
                    
                    center = len(correlation) // 2
                    start = center - max_lag_samples
                    end = center + max_lag_samples + 1
                    corr_window = correlation[start:end]
                    
                    # Store correlation for this band and pair
                    band_correlations[(i, j, band_idx)] = corr_window
                    
                    # Compute quality
                    peak_val = np.max(np.abs(corr_window))
                    mean_val = np.mean(np.abs(corr_window))
                    if mean_val > 1e-10:
                        quality = peak_val / mean_val
                        peak_qualities.append(quality)
            
            avg_quality = np.mean(peak_qualities) if peak_qualities else 1.0
            adaptive_weight = band_weight * (1.0 + avg_snr / 20.0) * min(avg_quality / 5.0, 2.0)
            adaptive_weight = max(0.0, adaptive_weight)
            
            band_weights[band_idx] = adaptive_weight
            band_results.append({
                'band': (lowcut, highcut),
                'band_idx': band_idx,
                'snr': avg_snr,
                'weight': adaptive_weight,
                'quality': avg_quality,
            })
        
        # If no bands produced valid results, fall back to full-bandwidth processing
        if not band_correlations:
            pair_correlations: Dict[Tuple[int, int], np.ndarray] = {}
            for i in range(self.num_mics):
                for j in range(i + 1, self.num_mics):
                    correlation = self._compute_gcc_phat(signals[:, i], signals[:, j])
                    center = len(correlation) // 2
                    start = center - max_lag_samples
                    end = center + max_lag_samples + 1
                    corr_window = correlation[start:end]
                    pair_correlations[(i, j)] = corr_window
            
            self.last_pair_correlations = pair_correlations
            self.last_band_correlations = {}
            self.last_band_weights = {}
        else:
            self.last_pair_correlations = {}
            self.last_band_correlations = band_correlations
            self.last_band_weights = band_weights
        
        self.last_lag_indices = lag_indices
        self.last_band_results = band_results

    @staticmethod
    def _interpolate_correlation(
        corr_window: np.ndarray,
        lag_samples: float,
        max_lag_samples: int,
    ) -> float:
        if not np.isfinite(lag_samples):
            return 0.0

        center = len(corr_window) // 2
        position = center + lag_samples

        if position <= 0:
            return float(corr_window[0])
        if position >= len(corr_window) - 1:
            return float(corr_window[-1])

        i0 = int(np.floor(position))
        i1 = i0 + 1
        alpha = position - i0

        if i0 < 0:
            i0 = 0
            i1 = 1
            alpha = 0.0
        if i1 >= len(corr_window):
            i1 = len(corr_window) - 1
            i0 = i1 - 1
            alpha = 1.0

        v0 = corr_window[i0]
        v1 = corr_window[i1]
        return float((1.0 - alpha) * v0 + alpha * v1)

    def estimate_position_2d(
        self,
        audio_signals: np.ndarray,
        grid_resolution: float = 0.5,
        enforce_inside: bool = True,
    ) -> Tuple[float, float, Dict]:
        audio_signals = np.asarray(audio_signals, dtype=float)
        if audio_signals.ndim != 2:
            raise ValueError("audio_signals must have shape (num_samples, num_mics)")

        self._compute_pairwise_correlations(audio_signals)
        if self.last_lag_indices is None:
            raise RuntimeError("Failed to compute pairwise correlations")

        max_lag_samples = int(self.last_lag_indices[-1])

        xy_min = self.xy_min
        xy_max = self.xy_max
        span = float(np.max(xy_max - xy_min))

        if enforce_inside:
            margin = 0.0
        else:
            margin = self.search_margin_factor * (span if span > 0 else 1.0)

        x_min = float(xy_min[0] - margin)
        x_max = float(xy_max[0] + margin)
        y_min = float(xy_min[1] - margin)
        y_max = float(xy_max[1] + margin)

        grid_resolution = float(grid_resolution)
        if grid_resolution <= 0:
            raise ValueError("grid_resolution must be positive")

        x_vals = np.arange(x_min, x_max + grid_resolution, grid_resolution)
        y_vals = np.arange(y_min, y_max + grid_resolution, grid_resolution)

        if x_vals.size == 0 or y_vals.size == 0:
            raise RuntimeError("Empty search grid for beamforming localization")

        response_grid = np.zeros((y_vals.size, x_vals.size), dtype=float)
        mic_xy = self.mic_positions[:, :2]

        # Check if we're using multi-band or full-bandwidth mode
        use_multiband = len(self.last_band_correlations) > 0

        if use_multiband:
            total_weight = sum(self.last_band_weights.values()) or 1.0

            for band_idx, weight in self.last_band_weights.items():
                if weight <= 0:
                    continue

                band_response = np.zeros((y_vals.size, x_vals.size), dtype=float)
                band_pairs = 0

                for (i, j, bidx), corr in self.last_band_correlations.items():
                    if bidx != band_idx:
                        continue

                    band_pairs += 1

                    for yi, y in enumerate(y_vals):
                        for xi, x in enumerate(x_vals):
                            pos = np.array([x, y], dtype=float)
                            dists = np.linalg.norm(mic_xy - pos, axis=1)

                            # TDOA = (d_i - d_j) / c
                            # Positive TDOA means mic i hears sound later
                            tau = (dists[i] - dists[j]) / self.speed_of_sound
                            lag = tau * self.sample_rate
                            val = self._interpolate_correlation(corr, lag, max_lag_samples)
                            band_response[yi, xi] += val

                if band_pairs > 0:
                    band_response /= float(band_pairs)
                    response_grid += band_response * (weight / total_weight)
        else:
            num_pairs = len(self.last_pair_correlations)

            for yi, y in enumerate(y_vals):
                for xi, x in enumerate(x_vals):
                    pos = np.array([x, y], dtype=float)
                    dists = np.linalg.norm(mic_xy - pos, axis=1)

                    score = 0.0
                    for (i, j), corr in self.last_pair_correlations.items():
                        tau = (dists[i] - dists[j]) / self.speed_of_sound
                        lag = tau * self.sample_rate
                        val = self._interpolate_correlation(corr, lag, max_lag_samples)
                        score += val

                    if num_pairs > 0:
                        score /= float(num_pairs)

                    response_grid[yi, xi] = score

        max_idx = int(np.argmax(response_grid))
        best_y_idx, best_x_idx = np.unravel_index(max_idx, response_grid.shape)
        best_x = float(x_vals[best_x_idx])
        best_y = float(y_vals[best_y_idx])

        self.last_grid_x = x_vals
        self.last_grid_y = y_vals
        self.last_response_grid = response_grid

        peak_value = float(response_grid[best_y_idx, best_x_idx])
        mean_value = float(np.mean(response_grid))
        std_value = float(np.std(response_grid))

        reliability = 0.0
        if std_value > 1e-9:
            reliability = (peak_value - mean_value) / std_value

        info = {
            "success": True,
            "x_grid": x_vals,
            "y_grid": y_vals,
            "response_grid": response_grid,
            "peak_value": peak_value,
            "mean_value": mean_value,
            "std_value": std_value,
            "reliability": reliability,
            "band_results": self.last_band_results,
            "multiband_mode": use_multiband,
        }

        return best_x, best_y, info


class BeamformingDOACalculator:
    def __init__(
        self,
        mic_positions: np.ndarray,
        sample_rate: int,
        speed_of_sound: float = SPEED_OF_SOUND,
        search_margin_factor: float = 3.0,
        max_lag_seconds: Optional[float] = None,
        drone_mode: bool = True,
    ):
        self.mic_positions = np.asarray(mic_positions, dtype=float)
        self.sample_rate = int(sample_rate)
        self.speed_of_sound = float(speed_of_sound)

        self.localizer = BeamformingLocalizer2D(
            mic_positions=self.mic_positions,
            sample_rate=self.sample_rate,
            speed_of_sound=self.speed_of_sound,
            search_margin_factor=search_margin_factor,
            max_lag_seconds=max_lag_seconds,
            drone_mode=drone_mode,
        )

    def estimate_direction(
        self,
        audio_signals: np.ndarray,
        azimuth_resolution: float = 1.0,
    ) -> Tuple[np.ndarray, float, float, Dict]:
        # Compute pairwise correlations
        self.localizer._compute_pairwise_correlations(audio_signals)

        if self.localizer.last_lag_indices is None:
            raise RuntimeError("Failed to compute pairwise correlations")

        max_lag_samples = int(self.localizer.last_lag_indices[-1])
        mic_xy = self.localizer.mic_positions[:, :2]
        array_center = self.localizer.array_center

        # Search over azimuth angles
        azimuths = np.arange(0, 360, azimuth_resolution)
        response = np.zeros(len(azimuths), dtype=float)

        # Check if we're using multi-band or full-bandwidth mode
        use_multiband = len(self.localizer.last_band_correlations) > 0

        if use_multiband:
            total_weight = sum(self.localizer.last_band_weights.values()) or 1.0

            for band_idx, weight in self.localizer.last_band_weights.items():
                if weight <= 0:
                    continue

                band_response = np.zeros(len(azimuths), dtype=float)
                band_pairs = 0

                for (i, j, bidx), corr in self.localizer.last_band_correlations.items():
                    if bidx != band_idx:
                        continue

                    band_pairs += 1

                    for az_idx, azimuth in enumerate(azimuths):
                        az_rad = np.radians(azimuth)
                        # Direction FROM which sound arrives (towards array center)
                        direction_unit = np.array([np.cos(az_rad), np.sin(az_rad)])

                        # For plane wave from direction_unit:
                        # Mics further along direction_unit receive signal FIRST
                        mic_diff = mic_xy[i] - mic_xy[j]
                        tau = -np.dot(mic_diff, direction_unit) / self.speed_of_sound
                        lag = tau * self.sample_rate
                        val = self.localizer._interpolate_correlation(corr, lag, max_lag_samples)
                        band_response[az_idx] += val

                if band_pairs > 0:
                    band_response /= float(band_pairs)
                    response += band_response * (weight / total_weight)
        else:
            num_pairs = len(self.localizer.last_pair_correlations)

            for az_idx, azimuth in enumerate(azimuths):
                az_rad = np.radians(azimuth)
                direction_unit = np.array([np.cos(az_rad), np.sin(az_rad)])

                score = 0.0
                for (i, j), corr in self.localizer.last_pair_correlations.items():
                    mic_diff = mic_xy[i] - mic_xy[j]
                    tau = -np.dot(mic_diff, direction_unit) / self.speed_of_sound
                    lag = tau * self.sample_rate
                    val = self.localizer._interpolate_correlation(corr, lag, max_lag_samples)
                    score += val

                if num_pairs > 0:
                    score /= float(num_pairs)

                response[az_idx] = score

        # Find best azimuth
        best_idx = int(np.argmax(response))
        best_azimuth = float(azimuths[best_idx])

        elevation = 0.0

        az_rad = np.radians(best_azimuth)
        direction_vector = np.array(
            [np.cos(az_rad), np.sin(az_rad), 0.0], dtype=float
        )

        peak_value = float(response[best_idx])
        mean_value = float(np.mean(response))
        std_value = float(np.std(response))

        reliability = 0.0
        if std_value > 1e-9:
            reliability = (peak_value - mean_value) / std_value

        info = {
            "success": True,
            "azimuths_searched": azimuths,
            "response": response,
            "peak_value": peak_value,
            "mean_value": mean_value,
            "std_value": std_value,
            "reliability": reliability,
            "multiband_mode": use_multiband,
            "band_results": self.localizer.last_band_results,
        }

        return direction_vector, best_azimuth, elevation, info


__all__ = ["BeamformingLocalizer2D", "BeamformingDOACalculator"]
