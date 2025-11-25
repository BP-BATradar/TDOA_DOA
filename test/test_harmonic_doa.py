import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import scipy.io.wavfile as wav
from localization.harmonic_srp import HarmonicSRPDOACalculator
from config.config import MIC_POSITIONS, MIC_ORDER, SAMPLE_RATE


def main():
    if len(sys.argv) != 5:
        print("Usage: python -m test.test_harmonic_doa BL.wav BR.wav TL.wav TR.wav")
        sys.exit(1)

    wav_files = sys.argv[1:5]

    print("Loading WAV files...")
    signals = []
    for label, wav_path in zip(MIC_ORDER, wav_files):
        sr, data = wav.read(wav_path)
        if sr != SAMPLE_RATE:
            print(f"Warning: {wav_path} has sample rate {sr}, expected {SAMPLE_RATE}")
        if data.ndim > 1:
            data = data[:, 0]
        data = data.astype(np.float64)
        signals.append(data)
        print(f"  {label}: {wav_path} -> {len(data)} samples")

    min_len = min(len(s) for s in signals)
    audio_signals = np.column_stack([s[:min_len] for s in signals])

    mic_positions = np.array([MIC_POSITIONS[label] for label in MIC_ORDER])

    print("\nRunning Harmonic SRP-PHAT DOA estimation (drone mode)...")
    doa_calc = HarmonicSRPDOACalculator(
        mic_positions=mic_positions,
        sample_rate=SAMPLE_RATE,
        drone_mode=True,
    )

    direction_vector, azimuth, elevation, info = doa_calc.estimate_direction(
        audio_signals,
        azimuth_resolution=2.0,
        elevation_resolution=5.0,
    )

    print("\n=== Harmonic SRP-PHAT DOA Results ===")
    print(f"Fundamental Frequency: {info['fundamental_freq']:.1f} Hz")
    print(f"Direction Vector: [{direction_vector[0]:.3f}, {direction_vector[1]:.3f}, {direction_vector[2]:.3f}]")
    print(f"Azimuth:   {azimuth:.1f}°")
    print(f"Elevation: {elevation:.1f}°")
    print(f"Peak Value:   {info['peak_value']:.4f}")
    print(f"Mean Value:   {info['mean_value']:.4f}")
    print(f"Reliability:  {info['reliability']:.2f}")


if __name__ == "__main__":
    main()

