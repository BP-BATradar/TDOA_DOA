import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import struct
from pathlib import Path

from localization.beamforming import BeamformingDOACalculator
from config.config import MIC_POSITIONS, MIC_ORDER


def read_wav(filename):
    with open(filename, "rb") as f:
        f.read(4)  # RIFF
        f.read(4)  # file size
        f.read(4)  # WAVE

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
            samples = (
                np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            )
        else:
            raise ValueError(
                f"Unsupported WAV format: audio_format={audio_format}, bits={bits_per_sample}"
            )

        if channels == 2:
            samples = samples.reshape(-1, 2)[:, 0]

        return samples, sample_rate


def test_beamforming_doa_from_files(audio_files):
    if len(audio_files) != 4:
        print("Error: Need exactly 4 audio files")
        print("Order: bottom_left, bottom_right, top_left, top_right")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("BEAMFORMING-BASED DOA ESTIMATION (DRONE-OPTIMIZED)")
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
            raise ValueError("All WAV files must have the same sample rate")

        print(f"    {len(sig)} samples @ {sample_rate} Hz ({len(sig)/sample_rate:.3f} sec)")
        signals.append(sig)

    min_len = min(len(s) for s in signals)
    if min_len == 0:
        raise ValueError("One or more audio files are empty")
    signals = [s[:min_len] for s in signals]

    audio_block = np.column_stack(signals)

    mic_positions = np.array([MIC_POSITIONS[label] for label in MIC_ORDER])

    print("\nMicrophone Array Setup:")
    for name, pos in zip(positions, mic_positions):
        print(f"  {name}: ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}) m")

    doa_calc = BeamformingDOACalculator(
        mic_positions=mic_positions,
        sample_rate=original_sr,
        drone_mode=True,
    )

    print("\nEstimating DOA using beamforming (this may take a few seconds)...")
    direction_vector, azimuth, elevation, info = doa_calc.estimate_direction(
        audio_block,
        azimuth_resolution=1.0,
    )

    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"\nDirection Vector (3D coordinates):")
    print(f"  x = {direction_vector[0]:7.4f} (east-west)")
    print(f"  y = {direction_vector[1]:7.4f} (north-south)")
    print(f"  z = {direction_vector[2]:7.4f} (up-down)")
    print(f"  Length = {np.linalg.norm(direction_vector):.4f} (should be ~1.0)")

    print(f"\nDirection (compass, elevation fixed to 0°):")
    print(f"  Azimuth:   {azimuth:6.2f}° (0° = east, 90° = north, 180° = west, 270° = south)")
    print(f"  Elevation: {elevation:6.2f}° (beamforming in 2D plane, elevation not estimated)")

    est_pos = info.get("estimated_position", None)
    reliability = info.get("reliability", None)
    if est_pos is not None:
        x, y = est_pos
        print(f"\nEstimated position in array plane (from beamforming grid search):")
        print(f"  x = {x:7.3f} m (east-west)")
        print(f"  y = {y:7.3f} m (north-south)")
    if reliability is not None:
        print(f"\nBeam pattern peak sharpness (higher is better): {reliability:.2f}")

    print("\n" + "=" * 80 + "\n")


def main():
    if len(sys.argv) != 5:
        print("Usage: python -m test.test_beamforming_doa BL.wav BR.wav TL.wav TR.wav")
        print("Order: bottom_left, bottom_right, top_left, top_right")
        sys.exit(1)

    audio_files = sys.argv[1:5]

    for filepath in audio_files:
        if not Path(filepath).exists():
            print(f"Error: File not found: {filepath}")
            sys.exit(1)

    test_beamforming_doa_from_files(audio_files)


if __name__ == "__main__":
    main()


