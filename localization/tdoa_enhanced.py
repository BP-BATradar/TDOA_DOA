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
        
        if drone_mode:
            self.frequency_bands = [
                (300, 600, 0.5),
                (600, 1200, 1.0),
                (1200, 2400, 0.8),
                (2400, 4800, 0.4),
            ]
        else:
            self.frequency_bands = [(200, 4000, 1.0)]
    
    def set_calibration_bias(self, bias_seconds: Mapping[int, float]) -> None:
        self.calibration_bias_seconds = dict(bias_seconds)
    
    def clear_calibration_bias(self) -> None:
        self.calibration_bias_seconds = {}
    
    def preprocess_for_drone(self, sig: np.ndarray) -> np.ndarray:
        # 1. High-pass filter (300Hz cutoff, 4th order Butterworth)
        # This removes wind buffeting and low-end prop wash
        nyquist = self.sample_rate / 2
        hp_cutoff_norm = 300.0 / nyquist
        sos_highpass = scipy_signal.butter(4, hp_cutoff_norm, btype='highpass', output='sos')
        # Use sosfiltfilt for zero-phase filtering to avoid phase distortion
        sig = scipy_signal.sosfiltfilt(sos_highpass, sig)

        sig_detrended = sig - np.mean(sig)
        
        window = scipy_signal.windows.tukey(len(sig), alpha=0.1)
        sig_windowed = sig_detrended * window
        
        # Notch filters
        sos_notch_50 = scipy_signal.butter(4, [48/(self.sample_rate/2), 52/(self.sample_rate/2)], btype='bandstop', output='sos')
        sig_filtered = scipy_signal.sosfiltfilt(sos_notch_50, sig_windowed)
        
        if self.sample_rate >= 120:
            sos_notch_60 = scipy_signal.butter(4, [58/(self.sample_rate/2), 62/(self.sample_rate/2)], btype='bandstop', output='sos')
            sig_filtered = scipy_signal.sosfiltfilt(sos_notch_60, sig_filtered)
        
        return sig_filtered
    
    def apply_bandpass_filter(self, sig: np.ndarray, lowcut: float, highcut: float) -> np.ndarray:
        nyquist = self.sample_rate / 2.0
        low = lowcut / nyquist
        high = highcut / nyquist
        
        low = max(0.01, min(low, 0.99))
        high = max(0.01, min(high, 0.99))
        
        if low >= high:
            return sig
        
        sos = scipy_signal.butter(4, [low, high], btype='band', output='sos')
        # Use sosfiltfilt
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
    
    def gcc_phat_multiband(self, sig1: np.ndarray, sig2: np.ndarray) -> Tuple[float, float, List[Dict]]:
        sig1 = sig1.flatten()
        sig2 = sig2.flatten()
        
        if self.drone_mode:
            sig1 = self.preprocess_for_drone(sig1)
            sig2 = self.preprocess_for_drone(sig2)
        
        band_results = []
        weighted_tdoa = 0.0
        total_weight = 0.0
        
        for lowcut, highcut, band_weight in self.frequency_bands:
            sig1_band = self.apply_bandpass_filter(sig1.copy(), lowcut, highcut)
            sig2_band = self.apply_bandpass_filter(sig2.copy(), lowcut, highcut)
            
            snr1 = self.estimate_snr(sig1_band)
            snr2 = self.estimate_snr(sig2_band)
            avg_snr = (snr1 + snr2) / 2.0
            
            if avg_snr < 5.0:
                continue
            
            # Pass band limits to avoid whitening out-of-band noise
            tdoa, quality = EnhancedTDOACalculator.compute_gcc_phat_tdoa(
                sig1_band, sig2_band, self.sample_rate, 
                band_limits=(lowcut, highcut)
            )
            
            adaptive_weight = band_weight * (1.0 + avg_snr / 20.0) * (quality / 10.0)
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
    
    def _gcc_phat_single(self, sig1: np.ndarray, sig2: np.ndarray) -> Tuple[float, float]:
        return EnhancedTDOACalculator.compute_gcc_phat_tdoa(sig1, sig2, self.sample_rate, self.max_lag_seconds)

    @staticmethod
    def estimate_tdoa(signal_a: np.ndarray, signal_b: np.ndarray, fs: int) -> float:
        """
        Main function to estimate TDOA between two signals.
        Returns time delay in seconds.
        """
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
        
        # GCC-PHAT: Normalize by magnitude
        # If band_limits provided, only normalize/keep within band to avoid boosting stopband noise
        if band_limits is not None:
            low, high = band_limits
            freqs = np.fft.fftfreq(n_fft, d=1.0/fs)
            abs_freqs = np.abs(freqs)
            
            # Create mask
            mask = (abs_freqs >= low) & (abs_freqs <= high)
            
            # Zero out stopband
            cross_spectrum[~mask] = 0
            
            # Whiten passband
            # Avoid division by zero or very small numbers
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
        
        # Parabolic Interpolation for sub-sample precision
        if 1 <= peak_idx < (len(search_region) - 1):
            y0 = search_region[peak_idx - 1]
            y1 = search_region[peak_idx]
            y2 = search_region[peak_idx + 1]
            denom = (y0 - 2 * y1 + y2)
            if abs(denom) > 1e-12:
                delta = 0.5 * (y0 - y2) / denom
                # Limit delta to [-1, 1] to avoid wild jumps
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
                    
                    report += f"    {band_str:20s}: TDOA={band_info['tdoa']*1e6:+8.2f} μs, "
                    report += f"Quality={band_info['quality']:6.2f}, SNR={band_info['snr']:6.2f} dB, "
                    report += f"Weight={band_info['weight']:6.2f}\n"
            report += "\n"
        
        return report
    
    def __repr__(self):
        mode = "Drone-Enhanced" if self.drone_mode else "Standard"
        return f"{mode} TDOA Calculator: {self.sample_rate}Hz, ref mic #{self.reference_mic}, GCC-PHAT: {self.use_gcc_phat}"

