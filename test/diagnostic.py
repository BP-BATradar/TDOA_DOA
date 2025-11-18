import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import struct
from pathlib import Path
from localization.tdoa import TDOACalculator
from localization.doa import DOACalculator
from localization.multilateration import MultilaterationCalculator
from config.config import SAMPLE_RATE, MIC_POSITIONS, MIC_ORDER, SPEED_OF_SOUND, ARRAY_SIZE

def read_wav(filename):
    with open(filename, 'rb') as f:
        f.read(4)
        f.read(4)
        f.read(4)
        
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

def analyze_signal_quality(signals, sample_rate):
    print("\n" + "=" * 80)
    print("SIGNAL QUALITY ANALYSIS")
    print("=" * 80)
    
    for i, sig in enumerate(signals):
        rms = np.sqrt(np.mean(sig**2))
        peak = np.max(np.abs(sig))
        snr_estimate = 20 * np.log10(peak / (rms + 1e-10)) if rms > 0 else 0
        
        energy = np.sum(sig**2)
        
        print(f"\nMicrophone {i} ({MIC_ORDER[i]}):")
        print(f"  RMS Level:     {rms:.6f}")
        print(f"  Peak Level:    {peak:.6f}")
        print(f"  Energy:        {energy:.3f}")
        print(f"  SNR Estimate:  {snr_estimate:.1f} dB")
        
        if peak < 0.01:
            print(f"  ⚠ WARNING: Very low signal! May not be loud enough for accurate localization.")
        elif peak > 0.95:
            print(f"  ⚠ WARNING: Signal may be clipping!")

def run_diagnostic(audio_files, use_bandpass=True, bandpass_freq=(200, 4000)):
    if len(audio_files) != 4:
        print("Error: Need exactly 4 audio files")
        print("Order: bottom_left, bottom_right, top_left, top_right")
        sys.exit(1)
    
    print("\n" + "=" * 80)
    print("TDOA LOCALIZATION DIAGNOSTIC")
    print("=" * 80)
    
    print(f"\nConfiguration:")
    print(f"  Microphone array size: {ARRAY_SIZE} m x {ARRAY_SIZE} m")
    print(f"  Reference mic: {MIC_ORDER[0]} (index 0)")
    print(f"  Bandpass filter: {'ENABLED' if use_bandpass else 'DISABLED'}")
    if use_bandpass:
        print(f"  Bandpass range: {bandpass_freq[0]}-{bandpass_freq[1]} Hz")
    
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
    
    analyze_signal_quality(signals, original_sr)
    
    mic_positions = np.array([MIC_POSITIONS[label] for label in MIC_ORDER])
    
    print("\n" + "=" * 80)
    print("TDOA CALCULATION")
    print("=" * 80)
    
    tdoa_calc = TDOACalculator(
        sample_rate=original_sr,
        reference_mic=0,
        apply_bandpass=use_bandpass,
        bandpass_freq=bandpass_freq
    )
    
    audio_block = np.column_stack(signals)
    tdoas = tdoa_calc.calculate_tdoa(audio_block)
    
    correlation_qualities = tdoa_calc.get_correlation_quality()
    is_reliable = tdoa_calc.is_correlation_reliable(min_quality=2.5)
    
    print(f"\nCorrelation Quality:")
    print(f"  Status: {'✓ RELIABLE' if is_reliable else '⚠ WEAK'}")
    print(f"  Average quality: {np.mean(correlation_qualities):.2f}")
    print(f"\n  Quality per microphone:")
    for label, quality in zip(MIC_ORDER[1:], correlation_qualities):
        status = "✓" if quality >= 2.5 else "⚠"
        print(f"    {label:>12}: {quality:6.2f} {status}")
    
    if not is_reliable:
        print(f"\n  ⚠ WARNING: Low correlation quality detected!")
        print(f"  This usually means:")
        print(f"    - Signal is too weak or noisy")
        print(f"    - Sound is too monotone (constant drone hum)")
        print(f"    - Background noise is too high")
        print(f"  Try: Louder sound, clapping instead of drone, or enable bandpass filter")
    
    print(f"\n  TDOA Results (relative to {MIC_ORDER[0]}):")
    for label, tdoa in zip(MIC_ORDER[1:], tdoas):
        dist_diff = tdoa * SPEED_OF_SOUND
        print(f"    {label:>12}: {tdoa*1e6:+8.2f} µs ({dist_diff:+7.4f} m)")
    
    print("\n" + "=" * 80)
    print("DOA (Direction of Arrival) CALCULATION")
    print("=" * 80)
    
    doa_calc = DOACalculator(mic_positions=mic_positions, reference_mic=0)
    direction_vector, azimuth_deg, elevation_deg = doa_calc.calculate_direction(tdoas)
    
    print(f"\n  Direction Vector: [{direction_vector[0]:+.4f}, {direction_vector[1]:+.4f}, {direction_vector[2]:+.4f}]")
    print(f"  Azimuth:   {azimuth_deg:7.2f}° (0°=East, 90°=North, 180°=West, 270°=South)")
    print(f"  Elevation: {elevation_deg:+7.2f}° (positive=above array, negative=below)")
    
    cardinal_directions = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    cardinal_idx = int((azimuth_deg + 22.5) / 45) % 8
    print(f"  Cardinal Direction: {cardinal_directions[cardinal_idx]}")
    
    print("\n" + "=" * 80)
    print("MULTILATERATION (Position Calculation)")
    print("=" * 80)
    
    mlat_calc = MultilaterationCalculator(mic_positions=mic_positions, reference_mic=0)
    x, y, info = mlat_calc.calculate_position_2d(tdoas)
    
    print(f"\n  Estimated Position:")
    print(f"    X: {x:7.3f} m (0 = left edge, {ARRAY_SIZE} = right edge)")
    print(f"    Y: {y:7.3f} m (0 = bottom edge, {ARRAY_SIZE} = top edge)")
    
    print(f"\n  Optimization Quality:")
    print(f"    Success:     {info['success']}")
    print(f"    Cost:        {info['cost']:.6f} (lower is better)")
    print(f"    Optimality:  {info['optimality']:.6f} (should be near 0)")
    
    if info['cost'] > 0.1:
        print(f"\n  ⚠ WARNING: High optimization cost!")
        print(f"  This suggests inconsistent TDOA values, possibly due to:")
        print(f"    - Poor signal quality")
        print(f"    - Reflections/echoes in environment")
        print(f"    - Microphone synchronization issues")
    
    array_center_x = ARRAY_SIZE / 2.0
    array_center_y = ARRAY_SIZE / 2.0
    rel_x = x - array_center_x
    rel_y = y - array_center_y
    distance_from_center = np.sqrt(rel_x**2 + rel_y**2)
    
    print(f"\n  Relative to Array Center:")
    print(f"    Distance: {distance_from_center:6.3f} m")
    print(f"    Offset:   [{rel_x:+.3f}, {rel_y:+.3f}] m")
    
    if 0 <= x <= ARRAY_SIZE and 0 <= y <= ARRAY_SIZE:
        print(f"    Location: INSIDE the microphone array")
    else:
        print(f"    Location: OUTSIDE the microphone array")
    
    print(f"\n  Distances from Each Microphone:")
    for label, pos in zip(MIC_ORDER, mic_positions):
        dist = np.sqrt((x - pos[0])**2 + (y - pos[1])**2)
        print(f"    {label:>12}: {dist:6.3f} m")
    
    print("\n" + "=" * 80)
    print("SUMMARY & RECOMMENDATIONS")
    print("=" * 80)
    
    issues = []
    if not is_reliable:
        issues.append("Low correlation quality - signal may be too weak or monotone")
    if info['cost'] > 0.1:
        issues.append("High optimization cost - TDOA measurements may be inconsistent")
    if distance_from_center > ARRAY_SIZE * 3:
        issues.append("Source appears very far from array - may be inaccurate")
    
    if issues:
        print("\n⚠ ISSUES DETECTED:")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
        
        print("\nRECOMMENDATIONS:")
        if not is_reliable:
            print("  • Use a sharper sound (clap, whistle) instead of monotone drone hum")
            print("  • Increase sound volume")
            print("  • Try enabling/disabling bandpass filter (--bandpass / --no-bandpass)")
        if info['cost'] > 0.1:
            print("  • Check for echoes/reflections in recording environment")
            print("  • Verify microphone synchronization")
            print("  • Try recording in a quieter environment")
    else:
        print("\n✓ All quality checks passed!")
        print("  Results appear reliable.")
    
    print("\n" + "=" * 80 + "\n")

def main():
    parser = argparse.ArgumentParser(
        description="Diagnostic tool for TDOA-based localization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python diagnostic.py BL.wav BR.wav TL.wav TR.wav
  python diagnostic.py --no-bandpass BL.wav BR.wav TL.wav TR.wav
  python diagnostic.py --bandpass-freq 500 2000 BL.wav BR.wav TL.wav TR.wav
        """
    )
    
    parser.add_argument(
        'audio_files',
        nargs=4,
        metavar='AUDIO_FILE',
        help='Audio files for: bottom-left, bottom-right, top-left, top-right'
    )
    
    parser.add_argument(
        '--bandpass',
        action='store_true',
        default=True,
        help='Enable bandpass filter (default: enabled)'
    )
    
    parser.add_argument(
        '--no-bandpass',
        dest='bandpass',
        action='store_false',
        help='Disable bandpass filter'
    )
    
    parser.add_argument(
        '--bandpass-freq',
        nargs=2,
        type=float,
        default=[200, 4000],
        metavar=('LOW', 'HIGH'),
        help='Bandpass filter frequency range in Hz (default: 200 4000)'
    )
    
    args = parser.parse_args()
    
    for filepath in args.audio_files:
        if not Path(filepath).exists():
            print(f"Error: File not found: {filepath}")
            sys.exit(1)
    
    run_diagnostic(
        args.audio_files,
        use_bandpass=args.bandpass,
        bandpass_freq=tuple(args.bandpass_freq)
    )

if __name__ == "__main__":
    main()

