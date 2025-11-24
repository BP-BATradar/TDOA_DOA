import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import struct
from pathlib import Path
from localization.tdoa_factory import create_tdoa_calculator
from localization.multilateration import MultilaterationCalculator
from localization.doa import DOACalculator
from config.config import (
    SAMPLE_RATE,
    MIC_POSITIONS,
    MIC_ORDER,
    SPEED_OF_SOUND,
    REFERENCE_MIC_INDEX,
    MIC_BIAS_SECONDS,
    ARRAY_SIZE,
)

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

# Test multilateration with 4 pre-recorded audio files using enhanced TDOA.
def test_multilateration_from_files(audio_files: list, verbose: bool = False):
    # Need exactly 4 files in the right order
    if len(audio_files) != 4:
        print("Error: Need exactly 4 audio files")
        print("Order: bottom_left, bottom_right, top_left, top_right")
        sys.exit(1)
    
    if verbose:
        print("\n" + "=" * 80)
        print("TDOA Multilateration - Enhanced Mode (Drone-Optimized)")
        print("=" * 80)
    
    # Load all 4 audio files
    if verbose:
        print("\nLoading audio files...")
    signals = []
    original_sr = None
    positions = ["Bottom-Left", "Bottom-Right", "Top-Left", "Top-Right"]
    
    for filepath, position in zip(audio_files, positions):
        if verbose:
            print(f"  {position}: {filepath}")
        sig, sample_rate = read_wav(filepath)
        
        if original_sr is None:
            original_sr = sample_rate
        
        if verbose:
            print(f"    {len(sig)} samples @ {sample_rate} Hz ({len(sig)/sample_rate:.3f} sec)")
        signals.append(sig)
    
    # Get where each microphone is positioned (from our config)
    mic_positions = np.array([MIC_POSITIONS[label] for label in MIC_ORDER])
    doa_calc = DOACalculator(mic_positions=mic_positions, reference_mic=REFERENCE_MIC_INDEX)
    
    if verbose:
        print("\nMicrophone Array Setup:")
        for name, pos in zip(positions, mic_positions):
            print(f"  {name}: ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}) m")
    
    # Set up enhanced TDOA calculator
    if verbose:
        print("\nTDOA Configuration:")
        print("  Mode: DRONE (enhanced multi-band analysis)")
        print("  Optimized for drone sound localization")
        print("  Bandpass filter: 200-4000 Hz")
    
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
        if verbose:
            print("\nApplying calibration bias (seconds) per microphone:")
            for label, bias in zip(MIC_ORDER, bias_by_index.values()):
                print(f"  {label:>12}: {bias:+.6f}")
    tdoa_calculator.set_calibration_bias(bias_by_index)
    
    # Calculate TDOA using enhanced calculator
    if verbose:
        print("\nCalculating timing differences (Enhanced TDOA)...")
    audio_block = np.column_stack(signals)
    tdoas = tdoa_calculator.calculate_tdoa(audio_block)
    
    # Get correlation quality metrics
    correlation_qualities = tdoa_calculator.get_correlation_quality()
    is_reliable = tdoa_calculator.is_correlation_reliable(min_quality=2.5)
    avg_quality = np.mean(correlation_qualities) if correlation_qualities else 0
    
    if verbose:
        tdoa_labels = [label for idx, label in enumerate(MIC_ORDER) if idx != REFERENCE_MIC_INDEX]
        print(f"\n  Timing Results (compared to Bottom-Left mic):")
        for label, tdoa, quality in zip(tdoa_labels, tdoas, correlation_qualities):
            print(f"    {label:>12}: {tdoa*1e6:+8.2f} μs ({tdoa*SPEED_OF_SOUND:.4f} m) [Quality: {quality:.2f}]")
        
        quality_icon = "✓" if is_reliable else "⚠"
        print(f"\n  Overall Quality: {quality_icon} {avg_quality:.1f} {'(RELIABLE)' if is_reliable else '(WEAK - results may be inaccurate)'}")

    direction_vector, doa_azimuth_deg, doa_elevation_deg = doa_calc.calculate_direction(tdoas)
    if verbose:
        print("\nDirection of Arrival (DOA):")
        print(f"  Azimuth:   {doa_azimuth_deg:7.2f}°")
        print(f"  Elevation: {doa_elevation_deg:7.2f}°")
        print(f"  Vector:    [{direction_vector[0]:+.4f}, {direction_vector[1]:+.4f}, {direction_vector[2]:+.4f}]")
    
    # Set up the multilateration calculator with our microphone positions
    multilat_calc = MultilaterationCalculator(mic_positions=mic_positions, reference_mic=REFERENCE_MIC_INDEX)
    
    # Calculate actual position coordinates
    if verbose:
        print("\nCalculating sound source position...")
    x, y, info = multilat_calc.calculate_position_2d(
        tdoas,
        doa_azimuth_deg=doa_azimuth_deg,
        enforce_inside=True,
    )
    
    # Optional detailed results
    if verbose:
        print("\n" + "=" * 80)
        print("RESULTS")
        print("=" * 80)
        print(f"\nEstimated Sound Source Position:")
        print(f"  x = {x:7.3f} m (east-west)")
        print(f"  y = {y:7.3f} m (north-south)")
        
        print(f"\nOptimization Quality:")
        print(f"  Success:     {info['success']}")
        print(f"  Cost:        {info['cost']:.6f} (lower is better)")
        print(f"  Optimality:  {info['optimality']:.6f} (near zero is best)")
        print(f"  Iterations:  {info['num_iterations']}")
    
    # Calculate and show distances from each microphone
    print(f"\nDistances from Microphones:")
    for name, pos in zip(positions, mic_positions):
        dist = np.sqrt((x - pos[0])**2 + (y - pos[1])**2)
        print(f"  {name:12s}: {dist:6.3f} m")
    
    # Show where the source is relative to the array
    print(f"\nRelative Position:")
    array_center_x = np.mean(mic_positions[:, 0])
    array_center_y = np.mean(mic_positions[:, 1])
    rel_x = x - array_center_x
    rel_y = y - array_center_y
    distance_from_center = np.sqrt(rel_x**2 + rel_y**2)
    
    # Cardinal direction
    angle = np.degrees(np.arctan2(rel_y, rel_x))
    if angle < 0:
        angle += 360
    
    directions = ["East", "Northeast", "North", "Northwest", 
                  "West", "Southwest", "South", "Southeast"]
    direction_idx = int((angle + 22.5) / 45) % 8
    cardinal = directions[direction_idx]
    
    print(f"  {distance_from_center:.3f} m from array center")
    print(f"  Direction: {cardinal} ({angle:.1f}°)")
    
    # Check if source is inside the array
    min_x = np.min(mic_positions[:, 0])
    max_x = np.max(mic_positions[:, 0])
    min_y = np.min(mic_positions[:, 1])
    max_y = np.max(mic_positions[:, 1])
    
    if min_x <= x <= max_x and min_y <= y <= max_y:
        print(f"  Location: INSIDE the microphone array")
    else:
        print(f"  Location: OUTSIDE the microphone array")
    
    if verbose:
        print("\n" + "=" * 80 + "\n")


def main():
    # Main function for test script
    parser = argparse.ArgumentParser(
        description="Test Enhanced TDOA-based multilateration with pre-recorded audio files (optimized for drone sounds)",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        'audio_files',
        nargs=4,
        metavar='AUDIO_FILE',
        help='Audio files for: bottom-left, bottom-right, top-left, top-right'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Print detailed intermediate results'
    )
    
    args = parser.parse_args()
    
    # Validate files exist
    for filepath in args.audio_files:
        if not Path(filepath).exists():
            print(f"Error: File not found: {filepath}")
            sys.exit(1)
    
    # Run test
    test_multilateration_from_files(args.audio_files, verbose=args.verbose)


if __name__ == "__main__":
    main()

