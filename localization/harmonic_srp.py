import numpy as np
import scipy.signal as scipy_signal
from typing import Tuple, Dict, List, Optional
from config.config import SPEED_OF_SOUND


class HarmonicSRPLocalizer:
    def __init__(
        self,
        mic_positions: np.ndarray,
        sample_rate: int,
        drone_mode: bool = True,
        speed_of_sound: float = SPEED_OF_SOUND,
    ):
        self.mic_positions = mic_positions.astype(float)
        self.sample_rate = sample_rate
        self.drone_mode = drone_mode
        self.speed_of_sound = speed_of_sound
        self.num_mics = mic_positions.shape[0]

        if self.mic_positions.shape[1] == 2:
            self.mic_positions = np.column_stack([self.mic_positions, np.zeros(self.num_mics)])

        self.array_center = np.mean(self.mic_positions, axis=0)
        self.xy_min = np.min(self.mic_positions[:, :2], axis=0)
        self.xy_max = np.max(self.mic_positions[:, :2], axis=0)
        
        self.last_detected_f0 = None
        self.last_harmonic_frequencies = None

    def _preprocess_channel(self, sig: np.ndarray) -> np.ndarray:
        sig = sig.astype(float).flatten()
        if not self.drone_mode:
            return sig - np.mean(sig)

        nyquist = self.sample_rate / 2
        
        # Use 80 Hz highpass to keep drone fundamentals (typically 100-300 Hz)
        # but remove very low frequency wind noise
        hp_cutoff = 80.0 / nyquist
        if hp_cutoff >= 0.99:
            hp_cutoff = 0.95
        sos_highpass = scipy_signal.butter(2, hp_cutoff, btype='highpass', output='sos')
        sig = scipy_signal.sosfiltfilt(sos_highpass, sig)

        sig = sig - np.mean(sig)
        
        # Use Tukey window to reduce edge effects
        window = scipy_signal.windows.tukey(len(sig), alpha=0.1)
        sig = sig * window

        # Notch filter for power line interference (50/60 Hz)
        for notch_freq in [50.0, 60.0]:
            if notch_freq < nyquist * 0.95:
                # Design a narrow notch filter
                Q = 30.0  # Quality factor
                b, a = scipy_signal.iirnotch(notch_freq, Q, self.sample_rate)
                sig = scipy_signal.filtfilt(b, a, sig)

        return sig

    def _estimate_fundamental_autocorr(self, signal: np.ndarray, f_min: float = 80.0, f_max: float = 400.0) -> float:
        # Use autocorrelation-based pitch detection for continuous drone sound
        # This is more robust than HPS for real drone recordings
        
        min_period = int(self.sample_rate / f_max)
        max_period = int(self.sample_rate / f_min)
        
        # Normalize signal
        sig = signal - np.mean(signal)
        if np.std(sig) > 1e-10:
            sig = sig / np.std(sig)
        
        # Compute autocorrelation using FFT for efficiency
        n = len(sig)
        n_fft = 1 << int(np.ceil(np.log2(2 * n - 1)))
        fft_sig = np.fft.fft(sig, n=n_fft)
        autocorr = np.fft.ifft(fft_sig * np.conj(fft_sig)).real[:n]
        autocorr = autocorr / autocorr[0]  # Normalize
        
        # Find peaks in autocorrelation within valid period range
        search_region = autocorr[min_period:max_period]
        if len(search_region) == 0:
            return 200.0  # Default fallback
        
        # Find the highest peak
        peak_idx = np.argmax(search_region) + min_period
        
        # Parabolic interpolation for sub-sample accuracy
        if 1 <= peak_idx - min_period < len(search_region) - 1:
            y0 = autocorr[peak_idx - 1]
            y1 = autocorr[peak_idx]
            y2 = autocorr[peak_idx + 1]
            denom = y0 - 2 * y1 + y2
            if abs(denom) > 1e-10:
                delta = 0.5 * (y0 - y2) / denom
                peak_idx = peak_idx + delta
        
        f0 = self.sample_rate / peak_idx
        return float(f0)

    def _estimate_fundamental_hps(
        self, signal: np.ndarray, f_min: float = 80.0, f_max: float = 400.0
    ) -> float:
        # Harmonic Product Spectrum method
        n_fft = len(signal)
        if n_fft < 512:
            n_fft = 512
        
        # Apply window before FFT
        windowed = signal[:n_fft] * np.hanning(min(len(signal), n_fft))
        spectrum = np.abs(np.fft.rfft(windowed, n=n_fft))
        freqs = np.fft.rfftfreq(n_fft, 1.0 / self.sample_rate)

        min_idx = max(1, int(np.ceil(f_min * n_fft / self.sample_rate)))
        max_idx = min(len(spectrum) - 1, int(np.floor(f_max * n_fft / self.sample_rate)))
        
        if min_idx >= max_idx:
            return 200.0

        hps = spectrum[min_idx:max_idx].copy()
        
        # Apply harmonic product spectrum
        num_harmonics = 5
        for h in range(2, num_harmonics + 1):
            downsampled = np.zeros_like(hps)
            for i in range(len(hps)):
                orig_idx = (min_idx + i) * h
                if orig_idx < len(spectrum):
                    downsampled[i] = spectrum[orig_idx]
                else:
                    downsampled[i] = 1e-10
            hps *= downsampled

        best_idx = int(np.argmax(hps))
        f0 = freqs[min_idx + best_idx]

        return float(f0)

    def _estimate_fundamental_combined(self, signal: np.ndarray) -> float:
        # Use multiple methods and take consensus
        f0_autocorr = self._estimate_fundamental_autocorr(signal)
        f0_hps = self._estimate_fundamental_hps(signal)
        
        # If they agree within 20%, use autocorr (more robust for real signals)
        if abs(f0_autocorr - f0_hps) / max(f0_autocorr, f0_hps) < 0.2:
            return f0_autocorr
        
        # Otherwise prefer autocorrelation as it's more robust to noise
        return f0_autocorr

    def _create_harmonic_mask(
        self,
        n_fft: int,
        f0: float,
        num_harmonics: int = 12,
        bandwidth_hz: float = 15.0,
    ) -> np.ndarray:
        freqs = np.fft.fftfreq(n_fft, 1.0 / self.sample_rate)
        mask = np.ones(n_fft, dtype=float) * 1e-6

        harmonics_used = []
        for h in range(1, num_harmonics + 1):
            harmonic_freq = h * f0
            if harmonic_freq > self.sample_rate / 2 - bandwidth_hz:
                break
            
            # Adaptive bandwidth: wider for lower harmonics
            bw = bandwidth_hz * (1.0 + 0.1 * h)
            lower = harmonic_freq - bw
            upper = harmonic_freq + bw

            in_band = (np.abs(freqs) >= lower) & (np.abs(freqs) <= upper)
            mask[in_band] = 1.0
            harmonics_used.append(harmonic_freq)

        self.last_harmonic_frequencies = harmonics_used
        return mask

    def _compute_masked_gcc_phat(
        self, signals: np.ndarray, f0: float
    ) -> Tuple[Dict[Tuple[int, int], np.ndarray], int]:
        n_samples = signals.shape[0]
        
        # Use power of 2 for FFT efficiency
        n_fft = 1 << int(np.ceil(np.log2(2 * n_samples - 1)))
        
        mask = self._create_harmonic_mask(n_fft, f0, num_harmonics=12, bandwidth_hz=15.0)

        # Compute FFTs for all channels
        ffts = []
        for i in range(self.num_mics):
            fft_i = np.fft.fft(signals[:, i], n=n_fft)
            ffts.append(fft_i)

        # Calculate max lag based on array geometry
        max_dist = np.max([np.linalg.norm(self.mic_positions[i] - self.mic_positions[j])
                          for i in range(self.num_mics) for j in range(i+1, self.num_mics)])
        max_lag = int(np.ceil(max_dist / self.speed_of_sound * self.sample_rate * 1.5))
        max_lag = min(max_lag, n_fft // 2)

        pair_correlations = {}
        for i in range(self.num_mics):
            for j in range(i + 1, self.num_mics):
                # Cross-spectrum with harmonic mask
                cross_spectrum = ffts[i] * np.conj(ffts[j])
                
                # Apply harmonic mask
                cross_spectrum_masked = cross_spectrum * mask
                
                # GCC-PHAT: normalize by magnitude only where mask is active
                mag = np.abs(cross_spectrum_masked)
                # Avoid division by zero, keep phase information
                cross_spectrum_phat = np.zeros_like(cross_spectrum_masked)
                valid = mag > 1e-10
                cross_spectrum_phat[valid] = cross_spectrum_masked[valid] / mag[valid]

                # IFFT and extract correlation window
                correlation = np.fft.ifft(cross_spectrum_phat).real
                correlation = np.fft.fftshift(correlation)
                center = len(correlation) // 2

                start = max(0, center - max_lag)
                end = min(len(correlation), center + max_lag + 1)
                corr_window = correlation[start:end]
                pair_correlations[(i, j)] = corr_window

        return pair_correlations, max_lag

    def _interpolate_correlation(
        self, corr: np.ndarray, lag: float, max_lag: int
    ) -> float:
        center = len(corr) // 2
        idx = center + lag

        if idx < 0 or idx >= len(corr):
            return 0.0

        idx_floor = int(np.floor(idx))
        idx_ceil = int(np.ceil(idx))

        if idx_floor == idx_ceil or idx_ceil >= len(corr):
            if idx_floor < len(corr):
                return float(corr[idx_floor])
            return 0.0

        alpha = idx - idx_floor
        return float((1.0 - alpha) * corr[idx_floor] + alpha * corr[idx_ceil])

    def estimate_3d_direction(
        self,
        audio_signals: np.ndarray,
        azimuth_resolution: float = 2.0,
        elevation_resolution: float = 5.0,
        restrict_to_2d: bool = None,
    ) -> Tuple[np.ndarray, float, float, Dict]:
        # Preprocess signals
        signals = np.zeros_like(audio_signals, dtype=float)
        for i in range(self.num_mics):
            signals[:, i] = self._preprocess_channel(audio_signals[:, i])

        # Estimate fundamental frequency using combined method
        # Use the channel with highest energy
        energies = [np.sum(signals[:, i]**2) for i in range(self.num_mics)]
        best_ch = np.argmax(energies)
        f0 = self._estimate_fundamental_combined(signals[:, best_ch])
        self.last_detected_f0 = f0

        # Compute harmonic-masked GCC-PHAT correlations
        pair_correlations, max_lag = self._compute_masked_gcc_phat(signals, f0)

        # Check if array is planar (all mics at same z)
        z_coords = self.mic_positions[:, 2]
        is_planar = np.max(z_coords) - np.min(z_coords) < 0.1
        
        # For planar arrays, restrict to elevation=0 to avoid cone-of-confusion ambiguity
        if restrict_to_2d is None:
            restrict_to_2d = is_planar
        
        # Search over azimuth and elevation
        azimuths = np.arange(0.0, 360.0, azimuth_resolution)
        if restrict_to_2d:
            elevations = np.array([0.0])  # Only horizontal plane
        else:
            elevations = np.arange(0.0, 90.0 + elevation_resolution, elevation_resolution)

        best_value = -np.inf
        best_az = 0.0
        best_el = 0.0

        response_grid = np.zeros((len(elevations), len(azimuths)), dtype=float)

        for el_idx, el in enumerate(elevations):
            for az_idx, az in enumerate(azimuths):
                az_rad = np.radians(az)
                el_rad = np.radians(el)

                # Direction vector pointing FROM array TO source
                direction_unit = np.array([
                    np.cos(el_rad) * np.cos(az_rad),
                    np.cos(el_rad) * np.sin(az_rad),
                    np.sin(el_rad)
                ], dtype=float)

                total_response = 0.0
                num_pairs = 0

                for (i, j), corr in pair_correlations.items():
                    # Vector from mic j to mic i
                    mic_diff = self.mic_positions[i] - self.mic_positions[j]
                    
                    # For far-field plane wave arriving FROM direction_unit:
                    # Mics further along direction_unit receive signal FIRST
                    # Correlation(i,j) peaks at positive lag when sig_i delayed vs sig_j
                    # Expected lag = -(mic_i - mic_j) . direction / c
                    tau = -np.dot(mic_diff, direction_unit) / self.speed_of_sound
                    lag = tau * self.sample_rate

                    val = self._interpolate_correlation(corr, lag, max_lag)
                    total_response += val
                    num_pairs += 1

                if num_pairs > 0:
                    avg_response = total_response / num_pairs
                    response_grid[el_idx, az_idx] = avg_response

                    if avg_response > best_value:
                        best_value = avg_response
                        best_az = az
                        best_el = el

        az_rad = np.radians(best_az)
        el_rad = np.radians(best_el)
        direction_vector = np.array([
            np.cos(el_rad) * np.cos(az_rad),
            np.cos(el_rad) * np.sin(az_rad),
            np.sin(el_rad)
        ], dtype=float)

        mean_value = float(np.mean(response_grid))
        std_value = float(np.std(response_grid))
        reliability = (
            (best_value - mean_value) / std_value if std_value > 1e-9 else 0.0
        )

        info = {
            "success": True,
            "fundamental_freq": f0,
            "harmonic_frequencies": self.last_harmonic_frequencies,
            "azimuths": azimuths,
            "elevations": elevations,
            "response_grid": response_grid,
            "peak_value": best_value,
            "mean_value": mean_value,
            "std_value": std_value,
            "reliability": reliability,
        }

        return direction_vector, best_az, best_el, info


class HarmonicSRPDOACalculator:
    def __init__(
        self,
        mic_positions: np.ndarray,
        sample_rate: int,
        drone_mode: bool = True,
    ):
        self.localizer = HarmonicSRPLocalizer(
            mic_positions=mic_positions,
            sample_rate=sample_rate,
            drone_mode=drone_mode,
        )

    def estimate_direction(
        self,
        audio_signals: np.ndarray,
        azimuth_resolution: float = 2.0,
        elevation_resolution: float = 5.0,
    ) -> Tuple[np.ndarray, float, float, Dict]:
        return self.localizer.estimate_3d_direction(
            audio_signals,
            azimuth_resolution=azimuth_resolution,
            elevation_resolution=elevation_resolution,
        )


class HarmonicSRPLocalizer2D:
    def __init__(
        self,
        mic_positions: np.ndarray,
        sample_rate: int,
        drone_mode: bool = True,
        speed_of_sound: float = SPEED_OF_SOUND,
    ):
        self.mic_positions = mic_positions.astype(float)
        self.sample_rate = sample_rate
        self.drone_mode = drone_mode
        self.speed_of_sound = speed_of_sound
        self.num_mics = mic_positions.shape[0]

        self.array_center = np.mean(self.mic_positions[:, :2], axis=0)
        self.xy_min = np.min(self.mic_positions[:, :2], axis=0)
        self.xy_max = np.max(self.mic_positions[:, :2], axis=0)

        self.base_localizer = HarmonicSRPLocalizer(
            mic_positions=mic_positions,
            sample_rate=sample_rate,
            drone_mode=drone_mode,
            speed_of_sound=speed_of_sound,
        )

    def estimate_position_2d(
        self,
        audio_signals: np.ndarray,
        grid_resolution: float = 0.5,
        enforce_inside: bool = True,
    ) -> Tuple[float, float, Dict]:
        signals = np.zeros_like(audio_signals, dtype=float)
        for i in range(self.num_mics):
            signals[:, i] = self.base_localizer._preprocess_channel(audio_signals[:, i])

        # Estimate fundamental from best channel
        energies = [np.sum(signals[:, i]**2) for i in range(self.num_mics)]
        best_ch = np.argmax(energies)
        f0 = self.base_localizer._estimate_fundamental_combined(signals[:, best_ch])

        pair_correlations, max_lag = self.base_localizer._compute_masked_gcc_phat(signals, f0)

        xy_min = self.xy_min
        xy_max = self.xy_max
        span = float(np.max(xy_max - xy_min))
        margin = 0.0 if enforce_inside else span

        x_vals = np.arange(xy_min[0] - margin, xy_max[0] + margin + grid_resolution, grid_resolution)
        y_vals = np.arange(xy_min[1] - margin, xy_max[1] + margin + grid_resolution, grid_resolution)

        if x_vals.size == 0 or y_vals.size == 0:
            raise RuntimeError("Empty search grid for Harmonic SRP localization")

        mic_xy = self.mic_positions[:, :2]

        response_grid = np.zeros((y_vals.size, x_vals.size), dtype=float)

        for yi, y in enumerate(y_vals):
            for xi, x in enumerate(x_vals):
                pos = np.array([x, y], dtype=float)
                dists = np.linalg.norm(mic_xy - pos, axis=1)

                total_response = 0.0
                num_pairs = 0

                for (i, j), corr in pair_correlations.items():
                    # For near-field point source:
                    # TDOA = (dist_i - dist_j) / c
                    tau = (dists[i] - dists[j]) / self.speed_of_sound
                    lag = tau * self.sample_rate

                    val = self.base_localizer._interpolate_correlation(corr, lag, max_lag)
                    total_response += val
                    num_pairs += 1

                if num_pairs > 0:
                    response_grid[yi, xi] = total_response / num_pairs

        max_idx = int(np.argmax(response_grid))
        best_y_idx, best_x_idx = np.unravel_index(max_idx, response_grid.shape)
        best_x = float(x_vals[best_x_idx])
        best_y = float(y_vals[best_y_idx])

        peak_value = float(response_grid[best_y_idx, best_x_idx])
        mean_value = float(np.mean(response_grid))
        std_value = float(np.std(response_grid))
        reliability = (
            (peak_value - mean_value) / std_value if std_value > 1e-9 else 0.0
        )

        info = {
            "success": True,
            "fundamental_freq": f0,
            "x_grid": x_vals,
            "y_grid": y_vals,
            "response_grid": response_grid,
            "peak_value": peak_value,
            "mean_value": mean_value,
            "std_value": std_value,
            "reliability": reliability,
        }

        return best_x, best_y, info


__all__ = ["HarmonicSRPDOACalculator", "HarmonicSRPLocalizer2D"]
