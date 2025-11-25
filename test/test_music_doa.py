import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import struct
from pathlib import Path

from localization.music import MusicDOACalculator
from config.config import MIC_POSITIONS, MIC_ORDER


def read_wav(filename):
    with open(filename, "rb") as f:
        f.read(4)
        f.read(4)
        f.read(4)

        while True:
            chunk_id = f.read(4)
            if not chunk_id:
                break
            chunk_size = struct.unpack("<I", f.read(4))[0]

            if chunk_id == b"fmt ":
                fmt_data = f.read(chunk_size)
                audio_format = struct.unpack("<H", fmt_data[0:2])[0]
                channels = struct.unpack("<H", fmt_data[2:4])[0]
                sample_rate = struct.unpack("<I", fmt_data[4:8])[0]
                bits_per_sample = struct.unpack("<H", fmt_data[14:16])[0]
            elif chunk_id == b"data":
                data = f.read(chunk_size)
                break
            else:
                f.read(chunk_size)

        if audio_format == 3 and bits_per_sample == 32:
            samples = np.frombuffer(data, dtype=np.float32)
        elif audio_format == 1 and bits_per_sample == 16:
            samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            raise ValueError("Unsupported WAV format")

        if channels == 2:
            samples = samples.reshape(-1, 2)[:, 0]

        return samples, sample_rate


def test_music_doa_from_files(audio_files):
    if len(audio_files) != 4:
        print("Error: Need exactly 4 audio files (bottom_left, bottom_right, top_left, top_right)")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("MUSIC-BASED DOA ESTIMATION (DRONE-OPTIMIZED)")
    print("=" * 80)

    print("\nLoading audio files...")
    signals = []
    original_sr = None
    positions = ["Bottom-Left", "Bottom-Right", "Top-Left", "Top-Right"]

    for filepath, position in zip(audio_files, positions):
        print(f"  {position}: {filepath}")
        sig, sample_rate = read_wav(filepath)

        if original_sr is None:
            original_sr = sample_rate
        elif sample_rate != original_sr:
            raise ValueError("All WAV files must share the same sample rate")

        print(f"    {len(sig)} samples @ {sample_rate} Hz ({len(sig)/sample_rate:.3f} sec)")
        signals.append(sig)

    min_len = min(len(s) for s in signals)
    if min_len == 0:
        raise ValueError("One or more audio files are empty")
    signals = [s[:min_len] for s in signals]

    audio_block = np.column_stack(signals)
    mic_positions = np.array([MIC_POSITIONS[label] for label in MIC_ORDER])

    doa_calc = MusicDOACalculator(
        mic_positions=mic_positions,
        sample_rate=original_sr,
        num_sources=1,
        drone_mode=True,
    )

    print("\nEstimating DOA with MUSIC (far-field assumption)...")
    direction_vector, azimuth, elevation, info = doa_calc.estimate_direction(
        audio_block,
        grid_resolution=0.5,
        enforce_inside=True,
    )

    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"\nDirection Vector (unit): {direction_vector}")
    print(f"Azimuth:   {azimuth:7.2f}°  (0° = east, 90° = north)")
    print(f"Elevation: {elevation:7.2f}°  (not estimated, set to 0°)")
    print(f"Reliability: {info.get('reliability', 0.0):.2f}")

    if info.get("band_results"):
        print("\nBand contributions:")
        for band_info in info["band_results"]:
            low, high = band_info["band"]
            print(
                f"  {low:5.0f}-{high:5.0f} Hz | "
                f"SNR {band_info['snr']:5.1f} dB | "
                f"Weight {band_info['weight']:5.2f}"
            )

    print("\n" + "=" * 80 + "\n")


def main():
    if len(sys.argv) != 5:
        print("Usage: python -m test.test_music_doa BL.wav BR.wav TL.wav TR.wav")
        sys.exit(1)

    audio_files = sys.argv[1:5]
    for filepath in audio_files:
        if not Path(filepath).exists():
            print(f"Error: File not found: {filepath}")
            sys.exit(1)

    test_music_doa_from_files(audio_files)


if __name__ == "__main__":
    main()


