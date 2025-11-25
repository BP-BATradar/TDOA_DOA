import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import struct
from pathlib import Path

from localization.beamforming import BeamformingLocalizer2D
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


def test_beamforming_multilat_from_files(
    audio_files, grid_resolution: float = 0.5, enforce_inside: bool = True
):
    if len(audio_files) != 4:
        print("Error: Need exactly 4 audio files")
        print("Order: bottom_left, bottom_right, top_left, top_right")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("BEAMFORMING-BASED 2D POSITION ESTIMATION (DRONE-OPTIMIZED)")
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

    localizer = BeamformingLocalizer2D(
        mic_positions=mic_positions,
        sample_rate=original_sr,
        drone_mode=True,
    )

    print("\nEstimating 2D position using beamforming grid search (this may take a few seconds)...")
    x, y, info = localizer.estimate_position_2d(
        audio_block,
        grid_resolution=grid_resolution,
        enforce_inside=enforce_inside,
    )

    center = localizer.array_center
    rel_x = x - float(center[0])
    rel_y = y - float(center[1])
    distance_from_center = np.sqrt(rel_x**2 + rel_y**2)

    angle = np.degrees(np.arctan2(rel_y, rel_x))
    if angle < 0:
        angle += 360.0

    directions = [
        "East",
        "Northeast",
        "North",
        "Northwest",
        "West",
        "Southwest",
        "South",
        "Southeast",
    ]
    direction_idx = int((angle + 22.5) / 45.0) % 8
    cardinal = directions[direction_idx]

    print("\n" + "=" * 80)
    print("ESTIMATED POSITION")
    print("=" * 80)
    print(f"\nEstimated Sound Source Position (array plane):")
    print(f"  x = {x:7.3f} m (east-west)")
    print(f"  y = {y:7.3f} m (north-south)")
    print(f"  Distance from array center: {distance_from_center:7.3f} m")
    print(f"  Direction from center: {cardinal} ({angle:6.2f}°)")

    reliability = info.get("reliability", None)
    if reliability is not None:
        print(f"\nBeam pattern peak sharpness (higher is better): {reliability:.2f}")

    print(f"\nDistances from each microphone:")
    for name, pos in zip(positions, mic_positions):
        dist = np.sqrt((x - pos[0]) ** 2 + (y - pos[1]) ** 2)
        print(f"  {name:12s}: {dist:6.3f} m")

    min_x = np.min(mic_positions[:, 0])
    max_x = np.max(mic_positions[:, 0])
    min_y = np.min(mic_positions[:, 1])
    max_y = np.max(mic_positions[:, 1])

    if min_x <= x <= max_x and min_y <= y <= max_y:
        print("\nLocation relative to array: INSIDE the microphone square")
    else:
        print("\nLocation relative to array: OUTSIDE the microphone square")

    print("\n" + "=" * 80 + "\n")


def main():
    if len(sys.argv) != 5:
        print("Usage: python -m test.test_beamforming_multilat BL.wav BR.wav TL.wav TR.wav")
        print("Order: bottom_left, bottom_right, top_left, top_right")
        sys.exit(1)

    audio_files = sys.argv[1:5]

    for filepath in audio_files:
        if not Path(filepath).exists():
            print(f"Error: File not found: {filepath}")
            sys.exit(1)

    test_beamforming_multilat_from_files(
        audio_files,
        grid_resolution=0.5,
        enforce_inside=True,
    )


if __name__ == "__main__":
    main()


