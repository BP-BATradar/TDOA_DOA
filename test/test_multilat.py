import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import struct
from pathlib import Path
from localization.tdoa import TDOACalculator
from localization.multilateration import MultilaterationCalculator
from localization.doa import DOACalculator
from config.config import (
    SAMPLE_RATE,
    MIC_POSITIONS,
    MIC_ORDER,
    SPEED_OF_SOUND,
    REFERENCE_MIC_INDEX,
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

# Find when the main sound starts in an audio clip.
def find_sound_onset(audio, sample_rate, threshold_percentile=95):
    # Break audio into small 10ms chunks and measure how loud each one is
    window_size = int(0.01 * sample_rate)  # 10ms windows
    hop_size = window_size // 2  # Overlap windows by 50%
    
    energy = []
    for i in range(0, len(audio) - window_size, hop_size):
        window = audio[i:i+window_size]
        energy.append(np.sum(window**2))  # Total energy in this chunk
    
    energy = np.array(energy)
    
    # Set threshold at the 95th percentile (ignore background noise)
    threshold = np.percentile(energy, threshold_percentile)
    
    # Find first chunk that's louder than our threshold
    onset_windows = np.where(energy > threshold)[0]
    
    if len(onset_windows) == 0:
        return 0  # No sound found, start from beginning
    
    # Convert from chunk number back to sample number
    onset_sample = onset_windows[0] * hop_size
    
    # Fine-tune: look closer for the exact moment sound starts
    search_start = max(0, onset_sample - window_size)
    search_region = audio[search_start:onset_sample + window_size]
    
    # Find first sample that's 5% as loud as the loudest in this region
    threshold_fine = np.max(np.abs(search_region)) * 0.05
    fine_onset = np.where(np.abs(search_region) > threshold_fine)[0]
    
    if len(fine_onset) > 0:
        onset_sample = search_start + fine_onset[0]
    
    return onset_sample

# Find timing differences by detecting when sound starts in each microphone.
def calculate_tdoas_from_onsets(signals, sample_rate, reference_idx=0):
    # Find when sound starts in each microphone recording
    onsets = []
    for sig in signals:
        onset = find_sound_onset(sig, sample_rate)
        onsets.append(onset)
    
    # Compare all onsets to our reference microphone
    ref_onset = onsets[reference_idx]
    
    tdoas_samples = []
    for i, onset in enumerate(onsets):
        if i == reference_idx:
            continue
        # How many samples earlier/later this mic heard the sound
        # Positive means this mic heard it AFTER the reference (farther from source)
        tdoa = onset - ref_onset
        tdoas_samples.append(tdoa)
    
    # Convert from sample counts to seconds
    tdoas_time = np.array(tdoas_samples) / sample_rate
    
    return tdoas_time

# Calculate TDOAs using cross-correlation (alternative to onset detection)
def calculate_tdoas_from_correlation(signals, sample_rate, use_bandpass=False, reference_idx=0):
    tdoa_calc = TDOACalculator(
        sample_rate=sample_rate,
        reference_mic=reference_idx,
        apply_bandpass=use_bandpass,
        bandpass_freq=(200, 4000)
    )
    
    audio_block = np.column_stack(signals)
    tdoas = tdoa_calc.calculate_tdoa(audio_block)
    
    return tdoas, tdoa_calc.get_correlation_quality()

# Test multilateration with 4 pre-recorded audio files.
def test_multilateration_from_files(audio_files: list, verbose: bool = False, 
                                   use_correlation: bool = False, use_bandpass: bool = False):
    # Need exactly 4 files in the right order
    if len(audio_files) != 4:
        print("Error: Need exactly 4 audio files")
        print("Order: bottom_left, bottom_right, top_left, top_right")
        sys.exit(1)
    
    if verbose:
        print("\n" + "=" * 80)
        print("TDOA Multilateration - Offline Test")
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
    
    # Find timing differences using onset detection or correlation
    if verbose:
        print("\nFinding timing differences...")
        if use_correlation:
            print("  Method: Cross-correlation (GCC-PHAT)")
            if use_bandpass:
                print("  Bandpass filter: ENABLED (200-4000 Hz)")
        else:
            print("  Method: Onset detection")
    
    if use_correlation:
        tdoas, qualities = calculate_tdoas_from_correlation(signals, original_sr, 
                                                            use_bandpass=use_bandpass, 
                                                            reference_idx=0)
        if verbose:
            avg_quality = np.mean(qualities)
            print(f"\n  Correlation Quality: {avg_quality:.2f} {'(GOOD)' if avg_quality >= 2.5 else '(POOR)'}")
            for i, q in enumerate(qualities):
                mic_names = ["Bottom-Right", "Top-Left", "Top-Right"]
                print(f"    {mic_names[i]:>12}: {q:.2f}")
    else:
        tdoas = calculate_tdoas_from_onsets(signals, original_sr, reference_idx=0)
    
    if verbose:
        print(f"\n  Timing Results (compared to Bottom-Left mic):")
        print(f"    Bottom-Right: {tdoas[0]*1e6:8.2f} μs ({tdoas[0]*SPEED_OF_SOUND:.4f} m)")
        print(f"    Top-Left:     {tdoas[1]*1e6:8.2f} μs ({tdoas[1]*SPEED_OF_SOUND:.4f} m)")
        print(f"    Top-Right:    {tdoas[2]*1e6:8.2f} μs ({tdoas[2]*SPEED_OF_SOUND:.4f} m)")

    direction_vector, doa_azimuth_deg, doa_elevation_deg = doa_calc.calculate_direction(tdoas)
    if verbose:
        print("\nDirection of Arrival (DOA):")
        print(f"  Azimuth:   {doa_azimuth_deg:7.2f}°")
        print(f"  Elevation: {doa_elevation_deg:7.2f}°")
        print(f"  Vector:    [{direction_vector[0]:+.4f}, {direction_vector[1]:+.4f}, {direction_vector[2]:+.4f}]")
    
    # Set up the multilateration calculator with our microphone positions
    multilat_calc = MultilaterationCalculator(mic_positions=mic_positions)
    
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
        description="Test TDOA-based multilateration with pre-recorded audio files",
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
    
    parser.add_argument(
        '--correlation', '-c',
        action='store_true',
        help='Use cross-correlation instead of onset detection'
    )
    
    parser.add_argument(
        '--bandpass', '-b',
        action='store_true',
        help='Apply bandpass filter (200-4000 Hz) - useful for drone sounds'
    )
    
    args = parser.parse_args()
    
    # Validate files exist
    for filepath in args.audio_files:
        if not Path(filepath).exists():
            print(f"Error: File not found: {filepath}")
            sys.exit(1)
    
    # Run test
    test_multilateration_from_files(args.audio_files, verbose=args.verbose,
                                   use_correlation=args.correlation,
                                   use_bandpass=args.bandpass)


if __name__ == "__main__":
    main()

