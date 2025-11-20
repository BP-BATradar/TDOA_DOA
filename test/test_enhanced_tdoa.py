import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import struct
from localization.tdoa import TDOACalculator
from localization.tdoa_enhanced import EnhancedTDOACalculator
from config.config import SPEED_OF_SOUND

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

def main():
    print("="*80)
    print("COMPARING STANDARD vs ENHANCED TDOA FOR DRONE LOCALIZATION")
    print("="*80)
    
    wav_files = ['BL.wav', 'BR.wav', 'TL.wav', 'TR.wav']
    file_labels = ['BL', 'BR', 'TL', 'TR']
    
    signals = []
    print("\nLoading audio files...")
    for fname, label in zip(wav_files, file_labels):
        if not os.path.exists(fname):
            print(f"Error: {fname} not found")
            return
        
        sig, sr = read_wav(fname)
        signals.append(sig)
        print(f"  {label}: {len(sig)} samples @ {sr} Hz")
    
    audio_array = np.column_stack(signals)
    
    print("\n" + "="*80)
    print("STANDARD TDOA CALCULATOR (with bandpass 200-4000 Hz)")
    print("="*80)
    
    standard_calc = TDOACalculator(
        sample_rate=sr,
        reference_mic=0,
        use_gcc_phat=True,
        apply_bandpass=True,
        bandpass_freq=(200, 4000)
    )
    
    tdoas_standard = standard_calc.calculate_tdoa(audio_array)
    qualities_standard = standard_calc.get_correlation_quality()
    
    print(f"\nReference: {file_labels[0]} (mic 0)\n")
    for i, (label, tdoa, quality) in enumerate(zip(file_labels[1:], tdoas_standard, qualities_standard)):
        print(f"{label}:")
        print(f"  TDOA:     {tdoa*1e6:+8.2f} μs  ({tdoa*1e3:+7.3f} ms)")
        print(f"  Distance: {tdoa*SPEED_OF_SOUND*100:+8.2f} cm")
        print(f"  Quality:  {quality:8.2f}")
        print()
    
    print("\n" + "="*80)
    print("ENHANCED TDOA CALCULATOR (multi-band drone-optimized)")
    print("="*80)
    
    enhanced_calc = EnhancedTDOACalculator(
        sample_rate=sr,
        reference_mic=0,
        use_gcc_phat=True,
        drone_mode=True
    )
    
    tdoas_enhanced = enhanced_calc.calculate_tdoa(audio_array)
    qualities_enhanced = enhanced_calc.get_correlation_quality()
    
    print(f"\nReference: {file_labels[0]} (mic 0)\n")
    for i, (label, tdoa, quality) in enumerate(zip(file_labels[1:], tdoas_enhanced, qualities_enhanced)):
        print(f"{label}:")
        print(f"  TDOA:     {tdoa*1e6:+8.2f} μs  ({tdoa*1e3:+7.3f} ms)")
        print(f"  Distance: {tdoa*SPEED_OF_SOUND*100:+8.2f} cm")
        print(f"  Quality:  {quality:8.2f}")
        print()
    
    print("\n" + "="*80)
    print("DETAILED FREQUENCY BAND ANALYSIS")
    print("="*80)
    print()
    print(enhanced_calc.get_detailed_report())
    
    print("="*80)
    print("COMPARISON SUMMARY")
    print("="*80)
    print()
    print(f"{'Mic':5s} | {'Standard TDOA (μs)':>18s} | {'Enhanced TDOA (μs)':>18s} | {'Difference (μs)':>16s} | {'Quality Std':>12s} | {'Quality Enh':>12s}")
    print("-" * 80)
    
    for i, label in enumerate(file_labels[1:]):
        diff = (tdoas_enhanced[i] - tdoas_standard[i]) * 1e6
        print(f"{label:5s} | {tdoas_standard[i]*1e6:+18.2f} | {tdoas_enhanced[i]*1e6:+18.2f} | {diff:+16.2f} | {qualities_standard[i]:12.2f} | {qualities_enhanced[i]:12.2f}")
    
    print("\n" + "="*80)
    print("RECOMMENDATIONS")
    print("="*80)
    print()
    
    avg_quality_std = np.mean(qualities_standard)
    avg_quality_enh = np.mean(qualities_enhanced)
    
    print(f"Average Quality - Standard: {avg_quality_std:.2f}")
    print(f"Average Quality - Enhanced: {avg_quality_enh:.2f}")
    print()
    
    if avg_quality_enh > avg_quality_std * 1.1:
        print("✓ Enhanced TDOA shows significantly better correlation quality")
        print("  → Recommended for drone localization")
    elif avg_quality_enh > avg_quality_std:
        print("✓ Enhanced TDOA shows slightly better correlation quality")
        print("  → May provide more robust results in noisy environments")
    else:
        print("→ Standard TDOA is sufficient for this recording")
        print("  Enhanced TDOA may be more useful in noisier conditions")
    
    print()
    
    max_diff = np.max(np.abs(tdoas_enhanced - tdoas_standard)) * 1e6
    if max_diff > 50:
        print(f"⚠ Large TDOA difference detected ({max_diff:.1f} μs)")
        print("  → Review frequency band analysis to understand which bands contribute most")
    else:
        print(f"✓ TDOA results are consistent (max diff: {max_diff:.1f} μs)")
    
    print("\n" + "="*80)

if __name__ == '__main__':
    main()

