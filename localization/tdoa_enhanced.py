import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from typing import Dict, List, Mapping, Optional, Tuple
from scipy import signal as scipy_signal
from config.config import SAMPLE_RATE, SPEED_OF_SOUND, USE_GCC_PHAT, CORRELATION_MAX_LAG, REFERENCE_MIC_INDEX, ARRAY_SIZE, MAX_TDOA


class EnhancedTDOACalculator:
    def __init__(self, sample_rate: int = SAMPLE_RATE, reference_mic: int = REFERENCE_MIC_INDEX,
                 use_gcc_phat: bool = USE_GCC_PHAT, max_lag_seconds: float = None,
                 calibration_bias_seconds: Optional[Mapping[int, float]] = None,
                 drone_mode: bool = True):
        self.sample_rate = sample_rate
        self.reference_mic = reference_mic
        self.use_gcc_phat = use_gcc_phat
        self.max_lag_seconds = max_lag_seconds
        self.calibration_bias_seconds: Dict[int, float] = (
            dict(calibration_bias_seconds) if calibration_bias_seconds is not None else {}
        )
        self.drone_mode = drone_mode
        self.last_correlation_peaks = []
        self.last_snr_values = []
        self.last_band_results = []
        self.last_detected_f0 = None
        
        # Drone-specific frequency bands based on propeller acoustics
        # Typical drones have fundamental at 100-300 Hz with strong harmonics
        if drone_mode:
            self.frequency_bands = [
                (80, 200, 1.0),      # Fundamental frequency range
                (200, 400, 0.9),     # First harmonic
                (400, 800, 0.8),     # Second harmonic  
                (800, 1600, 0.6),    # Higher harmonics
                (1600, 3200, 0.4),   # Upper range
            ]
        else:
            self.frequency_bands = [(200, 4000, 1.0)]
    
    def set_calibration_bias(self, bias_seconds: Mapping[int, float]) -> None:
        self.calibration_bias_seconds = dict(bias_seconds)
    
    def clear_calibration_bias(self) -> None:
        self.calibration_bias_seconds = {}
    
    def _estimate_fundamental_autocorr(self, signal: np.ndarray, f_min: float = 80.0, f_max: float = 400.0) -> float:
        min_period = int(self.sample_rate / f_max)
        max_period = int(self.sample_rate / f_min)
        
        sig = signal - np.mean(signal)
        if np.std(sig) > 1e-10:
            sig = sig / np.std(sig)
        
        n = len(sig)
        n_fft = 1 << int(np.ceil(np.log2(2 * n - 1)))
        fft_sig = np.fft.fft(sig, n=n_fft)
        autocorr = np.fft.ifft(fft_sig * np.conj(fft_sig)).real[:n]
        autocorr = autocorr / (autocorr[0] + 1e-10)
        
        search_region = autocorr[min_period:max_period]
        if len(search_region) == 0:
            return 200.0
        
        peak_idx = np.argmax(search_region) + min_period
        
        # Parabolic interpolation
        if 1 <= peak_idx - min_period < len(search_region) - 1:
            y0 = autocorr[peak_idx - 1]
            y1 = autocorr[peak_idx]
            y2 = autocorr[peak_idx + 1]
            denom = y0 - 2 * y1 + y2
            if abs(denom) > 1e-10:
                delta = 0.5 * (y0 - y2) / denom
                if -1 <= delta <= 1:
                    peak_idx = peak_idx + delta
        
        f0 = self.sample_rate / peak_idx
        return float(f0)
    
    def preprocess_for_drone(self, sig: np.ndarray) -> np.ndarray:
        # Gentler highpass at 60 Hz to preserve drone fundamental (typically 100-300 Hz)
        nyquist = self.sample_rate / 2
        hp_cutoff_norm = 60.0 / nyquist
        if hp_cutoff_norm >= 0.99:
            hp_cutoff_norm = 0.95
        sos_highpass = scipy_signal.butter(2, hp_cutoff_norm, btype='highpass', output='sos')
        sig = scipy_signal.sosfiltfilt(sos_highpass, sig)

        sig_detrended = sig - np.mean(sig)
        
        window = scipy_signal.windows.tukey(len(sig), alpha=0.1)
        sig_windowed = sig_detrended * window
        
        # Notch filters for power line interference
        for notch_freq in [50.0, 60.0]:
            if notch_freq < nyquist * 0.9:
                Q = 30.0
                b, a = scipy_signal.iirnotch(notch_freq, Q, self.sample_rate)
                sig_windowed = scipy_signal.filtfilt(b, a, sig_windowed)
        
        return sig_windowed
    
    def apply_bandpass_filter(self, sig: np.ndarray, lowcut: float, highcut: float) -> np.ndarray:
        nyquist = self.sample_rate / 2.0
        low = lowcut / nyquist
        high = highcut / nyquist
        
        low = max(0.01, min(low, 0.99))
        high = max(0.01, min(high, 0.99))
        
        if low >= high:
            return sig
        
        sos = scipy_signal.butter(4, [low, high], btype='band', output='sos')
        filtered = scipy_signal.sosfiltfilt(sos, sig)
        return filtered
    
    def estimate_snr(self, sig: np.ndarray, noise_percentile: float = 20) -> float:
        energy = sig ** 2
        noise_energy = np.percentile(energy, noise_percentile)
        signal_energy = np.mean(energy)
        
        if noise_energy < 1e-10:
            return 100.0
        
        snr_linear = signal_energy / noise_energy
        snr_db = 10 * np.log10(snr_linear) if snr_linear > 0 else 0.0
        return snr_db
    
    def _find_robust_peak(self, correlation: np.ndarray, search_region: np.ndarray, 
                          search_start: int, center: int, period_samples: Optional[int] = None) -> Tuple[float, float]:
        if len(search_region) == 0:
            return 0.0, 0.0
        
        # Find all local maxima
        peak_indices, properties = scipy_signal.find_peaks(search_region, height=0, distance=3)
        
        if len(peak_indices) == 0:
            peak_idx = int(np.argmax(search_region))
            peak_value = search_region[peak_idx]
            lag_samples = peak_idx + search_start - center
        else:
            heights = properties['peak_heights']
            
            # For periodic signals, the GCC-PHAT correlation has peaks at intervals of the period
            # The highest peak should correspond to the true TDOA
            # Taking the highest peak is the standard GCC-PHAT approach
            best_peak_idx = np.argmax(heights)
            peak_idx = peak_indices[best_peak_idx]
            peak_value = heights[best_peak_idx]
            lag_samples = peak_idx + search_start - center
        
        # Parabolic interpolation for sub-sample accuracy
        if 1 <= peak_idx < (len(search_region) - 1):
            y0 = search_region[peak_idx - 1]
            y1 = search_region[peak_idx]
            y2 = search_region[peak_idx + 1]
            denom = (y0 - 2 * y1 + y2)
            if abs(denom) > 1e-12:
                delta = 0.5 * (y0 - y2) / denom
                if -1.0 <= delta <= 1.0:
                    lag_samples = lag_samples + delta
        
        # Quality metric
        mean_value = np.mean(np.abs(search_region))
        quality = peak_value / (mean_value + 1e-10) if mean_value > 0 else 0
        
        return float(lag_samples), float(quality)
    
    def gcc_phat_multiband(self, sig1: np.ndarray, sig2: np.ndarray) -> Tuple[float, float, List[Dict]]:
        sig1 = sig1.flatten()
        sig2 = sig2.flatten()
        
        if self.drone_mode:
            sig1 = self.preprocess_for_drone(sig1)
            sig2 = self.preprocess_for_drone(sig2)
            
            # Estimate fundamental frequency for periodic signal handling
            f0 = self._estimate_fundamental_autocorr(sig1)
            self.last_detected_f0 = f0
            period_samples = int(self.sample_rate / f0) if f0 > 0 else None
        else:
            period_samples = None
        
        band_results = []
        weighted_tdoa = 0.0
        total_weight = 0.0
        
        for lowcut, highcut, band_weight in self.frequency_bands:
            sig1_band = self.apply_bandpass_filter(sig1.copy(), lowcut, highcut)
            sig2_band = self.apply_bandpass_filter(sig2.copy(), lowcut, highcut)
            
            snr1 = self.estimate_snr(sig1_band)
            snr2 = self.estimate_snr(sig2_band)
            avg_snr = (snr1 + snr2) / 2.0
            
            if avg_snr < 3.0:
                continue
            
            tdoa, quality = self._compute_gcc_phat_tdoa_band(
                sig1_band, sig2_band, self.sample_rate, 
                band_limits=(lowcut, highcut),
                period_samples=period_samples
            )
            
            adaptive_weight = band_weight * (1.0 + avg_snr / 20.0) * min(quality / 5.0, 2.0)
            adaptive_weight = max(0.0, adaptive_weight)
            
            band_results.append({
                'band': (lowcut, highcut),
                'tdoa': tdoa,
                'quality': quality,
                'snr': avg_snr,
                'weight': adaptive_weight
            })
            
            weighted_tdoa += tdoa * adaptive_weight
            total_weight += adaptive_weight
        
        if total_weight > 0:
            final_tdoa = weighted_tdoa / total_weight
        else:
            final_tdoa, quality = self._gcc_phat_single(sig1, sig2)
            band_results.append({
                'band': 'full',
                'tdoa': final_tdoa,
                'quality': quality,
                'snr': 0.0,
                'weight': 1.0
            })
        
        if band_results:
            avg_quality = np.mean([b['quality'] for b in band_results])
            max_quality = np.max([b['quality'] for b in band_results])
            final_quality = (avg_quality + max_quality) / 2.0
        else:
            final_quality = 0.0
        
        return final_tdoa, final_quality, band_results
    
    def _compute_gcc_phat_tdoa_band(self, sig1: np.ndarray, sig2: np.ndarray, fs: int,
                                     band_limits: Optional[Tuple[float, float]] = None,
                                     period_samples: Optional[int] = None) -> Tuple[float, float]:
        n = len(sig1) + len(sig2) - 1
        n_fft = 1 << int(np.ceil(np.log2(n)))
        
        fft1 = np.fft.fft(sig1, n=n_fft)
        fft2 = np.fft.fft(sig2, n=n_fft)
        
        cross_spectrum = fft1 * np.conj(fft2)
        
        # GCC-PHAT with band limiting
        if band_limits is not None:
            low, high = band_limits
            freqs = np.fft.fftfreq(n_fft, d=1.0/fs)
            abs_freqs = np.abs(freqs)
            
            mask = (abs_freqs >= low) & (abs_freqs <= high)
            
            cross_phat = np.zeros_like(cross_spectrum)
            mag = np.abs(cross_spectrum)
            valid = mask & (mag > 1e-10)
            cross_phat[valid] = cross_spectrum[valid] / mag[valid]
        else:
            mag = np.abs(cross_spectrum)
            cross_phat = np.where(mag > 1e-10, cross_spectrum / mag, 0)
        
        correlation = np.fft.ifft(cross_phat).real
        
        if self.max_lag_seconds is not None:
            max_lag_samples = int(self.max_lag_seconds * fs)
        else:
            max_lag_samples = int(MAX_TDOA * fs * 1.5)
        
        max_lag = min(max_lag_samples, len(correlation) // 2)
        
        correlation = np.fft.fftshift(correlation)
        center = len(correlation) // 2
        
        search_start = max(0, center - max_lag)
        search_end = min(len(correlation), center + max_lag)
        search_region = correlation[search_start:search_end]
        
        if len(search_region) == 0:
            return 0.0, 0.0
        
        # Use robust peak finding for periodic signals
        lag_samples, quality = self._find_robust_peak(
            correlation, search_region, search_start, center, period_samples
        )
        
        time_delay = lag_samples / fs
        return time_delay, quality
    
    def _gcc_phat_single(self, sig1: np.ndarray, sig2: np.ndarray) -> Tuple[float, float]:
        return EnhancedTDOACalculator.compute_gcc_phat_tdoa(sig1, sig2, self.sample_rate, self.max_lag_seconds)

    @staticmethod
    def estimate_tdoa(signal_a: np.ndarray, signal_b: np.ndarray, fs: int) -> float:
        tdoa, _ = EnhancedTDOACalculator.compute_gcc_phat_tdoa(signal_a, signal_b, fs)
        return tdoa

    @staticmethod
    def compute_gcc_phat_tdoa(sig1: np.ndarray, sig2: np.ndarray, fs: int, 
                              max_lag_seconds: float = None,
                              band_limits: Optional[Tuple[float, float]] = None) -> Tuple[float, float]:
        n = len(sig1) + len(sig2) - 1
        n_fft = 1 << int(np.ceil(np.log2(n)))
        
        fft1 = np.fft.fft(sig1, n=n_fft)
        fft2 = np.fft.fft(sig2, n=n_fft)
        
        cross_spectrum = fft1 * np.conj(fft2)
        
        if band_limits is not None:
            low, high = band_limits
            freqs = np.fft.fftfreq(n_fft, d=1.0/fs)
            abs_freqs = np.abs(freqs)
            
            mask = (abs_freqs >= low) & (abs_freqs <= high)
            
            cross_spectrum[~mask] = 0
            
            mag = np.abs(cross_spectrum[mask])
            cross_spectrum[mask] = cross_spectrum[mask] / (mag + 1e-10)
        else:
            cross_spectrum = cross_spectrum / (np.abs(cross_spectrum) + 1e-10)
        
        correlation = np.fft.ifft(cross_spectrum).real
        
        if max_lag_seconds is not None:
            max_lag_samples = int(max_lag_seconds * fs)
        else:
            max_lag_samples = int(MAX_TDOA * fs * 1.5)
        
        max_lag = min(max_lag_samples, len(correlation) // 2)
        
        correlation = np.fft.fftshift(correlation)
        center = len(correlation) // 2
        
        search_start = max(0, center - max_lag)
        search_end = min(len(correlation), center + max_lag)
        search_region = correlation[search_start:search_end]
        
        if len(search_region) == 0:
            return 0.0, 0.0

        peak_idx = int(np.argmax(search_region))
        lag_samples = peak_idx + search_start - center
        
        peak_value = search_region[peak_idx]
        mean_value = np.mean(np.abs(search_region))
        correlation_quality = peak_value / (mean_value + 1e-10) if mean_value > 0 else 0
        
        if 1 <= peak_idx < (len(search_region) - 1):
            y0 = search_region[peak_idx - 1]
            y1 = search_region[peak_idx]
            y2 = search_region[peak_idx + 1]
            denom = (y0 - 2 * y1 + y2)
            if abs(denom) > 1e-12:
                delta = 0.5 * (y0 - y2) / denom
                if -1.0 <= delta <= 1.0:
                    lag_samples = lag_samples + delta
        
        time_delay = lag_samples / fs
        
        return time_delay, correlation_quality
    
    def calculate_tdoa(
        self,
        audio_signals: np.ndarray,
        bias_override: Optional[Mapping[int, float]] = None,
    ) -> np.ndarray:
        
        num_mics = audio_signals.shape[1]
        
        if num_mics < 2:
            raise ValueError("Need at least 2 microphones")
        
        ref_signal = audio_signals[:, self.reference_mic]
        
        tdoas = []
        self.last_correlation_peaks = []
        self.last_snr_values = []
        self.last_band_results = []
        
        bias_map = dict(bias_override) if bias_override is not None else self.calibration_bias_seconds
        
        for i in range(num_mics):
            if i == self.reference_mic:
                continue
            
            if self.drone_mode:
                time_delay, quality, band_results = self.gcc_phat_multiband(audio_signals[:, i], ref_signal)
                self.last_band_results.append(band_results)
            else:
                time_delay, quality = self._gcc_phat_single(audio_signals[:, i], ref_signal)
                self.last_band_results.append([])
            
            if bias_map:
                time_delay -= bias_map.get(i, 0.0)
            
            tdoas.append(time_delay)
            self.last_correlation_peaks.append(quality)
        
        return np.array(tdoas, dtype=float)
    
    def tdoa_to_distance_differences(self, tdoas: np.ndarray) -> np.ndarray:
        return tdoas * SPEED_OF_SOUND
    
    def get_correlation_quality(self) -> List[float]:
        return self.last_correlation_peaks
    
    def get_band_results(self) -> List[List[Dict]]:
        return self.last_band_results
    
    def is_correlation_reliable(self, min_quality: float = 3.0) -> bool:
        if not self.last_correlation_peaks:
            return False
        return all(q >= min_quality for q in self.last_correlation_peaks)
    
    def get_detailed_report(self) -> str:
        report = "Enhanced TDOA Analysis Report\n"
        report += "=" * 80 + "\n\n"
        
        if self.last_detected_f0 is not None:
            report += f"Detected Fundamental Frequency: {self.last_detected_f0:.1f} Hz\n\n"
        
        if not self.last_band_results:
            report += "No analysis data available.\n"
            return report
        
        for mic_idx, (quality, band_results) in enumerate(zip(self.last_correlation_peaks, self.last_band_results)):
            report += f"Microphone {mic_idx} vs Reference:\n"
            report += f"  Overall Quality: {quality:.2f}\n"
            
            if band_results:
                report += f"  Frequency Band Analysis:\n"
                for band_info in band_results:
                    if isinstance(band_info['band'], tuple):
                        band_str = f"{band_info['band'][0]}-{band_info['band'][1]} Hz"
                    else:
                        band_str = str(band_info['band'])
                    
                    report += f"    {band_str:20s}: TDOA={band_info['tdoa']*1e6:+8.2f} us, "
                    report += f"Quality={band_info['quality']:6.2f}, SNR={band_info['snr']:6.2f} dB, "
                    report += f"Weight={band_info['weight']:6.2f}\n"
            report += "\n"
        
        return report
    
    def __repr__(self):
        mode = "Drone-Enhanced" if self.drone_mode else "Standard"
        return f"{mode} TDOA Calculator: {self.sample_rate}Hz, ref mic #{self.reference_mic}, GCC-PHAT: {self.use_gcc_phat}"
