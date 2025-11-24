import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import struct
from pathlib import Path
from localization.doa import DOACalculator
from localization.tdoa_factory import create_tdoa_calculator
from config.config import SAMPLE_RATE, MIC_POSITIONS, MIC_ORDER, SPEED_OF_SOUND, REFERENCE_MIC_INDEX, MIC_BIAS_SECONDS


# Load audio from a WAV file (handles different formats automatically)
def read_wav(filename):
    with open(filename, 'rb') as f:
        f.read(4)  # RIFF
        f.read(4)  # file size
        f.read(4)  # WAVE
        
        while True:
            chunk_id = f.read(4)
            if not chunk_id:
                break
            chunk_size = struct.unpack('<I', f.read(4))[0]
            
            if chunk_id == b'fmt ':
                fmt_data = f.read(chunk_size)
                audio_format = struct.unpack('<H', fmt_data[0:2])[0]
                channels = struct.unpack('<H', fmt_data[2:4])[0]
                sample_rate = struct.unpack('<I', fmt_data[4:8])[0]
                bits_per_sample = struct.unpack('<H', fmt_data[14:16])[0]
            elif chunk_id == b'data':
                data = f.read(chunk_size)
                break
            else:
                f.read(chunk_size)
        
        if audio_format == 3 and bits_per_sample == 32:
            samples = np.frombuffer(data, dtype=np.float32)
        elif audio_format == 1 and bits_per_sample == 16:
            samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        
        if channels == 2:
            samples = samples.reshape(-1, 2)[:, 0]
        
        return samples, sample_rate

# Test direction-finding with 4 pre-recorded audio files using enhanced TDOA.
def test_doa_from_files(audio_files: list):
    
    # Need exactly 4 files in the right order
    if len(audio_files) != 4:
        print("Error: Need exactly 4 audio files")
        print("Order: bottom_left, bottom_right, top_left, top_right")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("TDOA Direction of Arrival - Enhanced Mode (Drone-Optimized)")
    print("=" * 80)

    # Load all 4 audio files
    print("\nLoading audio files...")
    signals = []
    original_sr = None
    positions = ["Bottom-Left", "Bottom-Right", "Top-Left", "Top-Right"]

    for filepath, position in zip(audio_files, positions):
        print(f"  {position}: {filepath}")
        sig, sample_rate = read_wav(filepath)

        if original_sr is None:
            original_sr = sample_rate

        print(f"    {len(sig)} samples @ {sample_rate} Hz ({len(sig)/sample_rate:.3f} sec)")
        signals.append(sig)

    # Get where each microphone is positioned (from our config)
    mic_positions = np.array([MIC_POSITIONS[label] for label in MIC_ORDER])
    
    print("\nMicrophone Array Setup:")
    for name, pos in zip(positions, mic_positions):
        print(f"  {name}: ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}) m")

    # Set up enhanced TDOA calculator
    print("\nTDOA Configuration:")
    print("  Mode: DRONE (enhanced multi-band analysis)")
    print("  Optimized for drone sound localization")
    
    tdoa_calculator = create_tdoa_calculator(
        mode='drone',
        sample_rate=original_sr,
        reference_mic=REFERENCE_MIC_INDEX,
        apply_bandpass=True,
        bandpass_freq=(200, 4000),
        drone_mode=True
    )
    bias_by_index = {
        idx: float(MIC_BIAS_SECONDS.get(label, 0.0))
        for idx, label in enumerate(MIC_ORDER)
    }
    if any(abs(bias) > 1e-9 for bias in bias_by_index.values()):
        print("\nApplying calibration bias (seconds) per microphone:")
        for label, bias in zip(MIC_ORDER, bias_by_index.values()):
            print(f"  {label:>12}: {bias:+.6f}")
    tdoa_calculator.set_calibration_bias(bias_by_index)

    # Calculate TDOA using enhanced calculator
    print("\nCalculating timing differences (Enhanced TDOA)...")
    audio_block = np.column_stack(signals)
    tdoas = tdoa_calculator.calculate_tdoa(audio_block)
    
    # Get correlation quality metrics
    correlation_qualities = tdoa_calculator.get_correlation_quality()
    is_reliable = tdoa_calculator.is_correlation_reliable(min_quality=2.5)
    avg_quality = np.mean(correlation_qualities) if correlation_qualities else 0

    print(f"\n  Timing Results (compared to Bottom-Left mic):")
    tdoa_labels = [label for idx, label in enumerate(MIC_ORDER) if idx != REFERENCE_MIC_INDEX]
    for label, tdoa, quality in zip(tdoa_labels, tdoas, correlation_qualities):
        print(f"    {label:>12}: {tdoa*1e6:+8.2f} μs ({tdoa*SPEED_OF_SOUND:.4f} m) [Quality: {quality:.2f}]")
    
    quality_icon = "✓" if is_reliable else "⚠"
    print(f"\n  Overall Quality: {quality_icon} {avg_quality:.1f} {'(RELIABLE)' if is_reliable else '(WEAK - results may be inaccurate)'}")

    # Set up the direction calculator with our microphone positions
    doa_calc = DOACalculator(mic_positions=mic_positions, reference_mic=REFERENCE_MIC_INDEX)

    # Convert timing differences into a direction
    print("\nCalculating sound direction...")
    direction_vector, azimuth, elevation = doa_calc.calculate_direction(tdoas)

    # Show the final results!
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"\nDirection Vector (3D coordinates):")
    print(f"  x = {direction_vector[0]:7.4f} (east-west)")
    print(f"  y = {direction_vector[1]:7.4f} (north-south)")
    print(f"  z = {direction_vector[2]:7.4f} (up-down)")
    print(f"  Length = {np.linalg.norm(direction_vector):.4f} (should be 1.0)")

    print(f"\nDirection (compass + elevation):")
    print(f"  Azimuth:   {azimuth:6.2f}° (0° = east, 90° = north, 180° = west, 270° = south)")
    print(f"  Elevation: {elevation:6.2f}° (0° = horizontal, 90° = straight up, -90° = straight down)")

    print("\n" + "=" * 80 + "\n")


def main():
    # Main function for test script
    parser = argparse.ArgumentParser(
        description="Test Enhanced TDOA-based DOA calculation with pre-recorded audio files (optimized for drone sounds)",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        'audio_files',
        nargs=4,
        metavar='AUDIO_FILE',
        help='Audio files for: bottom-left, bottom-right, top-left, top-right'
    )
    
    args = parser.parse_args()
    
    # Validate files exist
    for filepath in args.audio_files:
        if not Path(filepath).exists():
            print(f"Error: File not found: {filepath}")
            sys.exit(1)
    
    # Run test
    test_doa_from_files(args.audio_files)


if __name__ == "__main__":
    main()

