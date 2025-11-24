import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy.io.wavfile import write
from config.config import SAMPLE_RATE
from recording.record4_config import select_and_map_microphones, ensure_mic_configuration
from recording.mic_utils import record_synchronized

# Save each microphone's audio to its own WAV file.
def save_recordings(recordings, mic_names, mic_indices, sample_rate=SAMPLE_RATE):
    if len(recordings) != 4: # Exactly 4 recordings are required
        raise ValueError("Exactly 4 recordings are required")

    if len(mic_names) != 4: # Exactly 4 microphone names are required
        raise ValueError("Exactly 4 microphone names are required")

    # Save to current directory (same as script location)
    output_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # recordings array order matches EXPECTED_POSITION_ORDER from record4_config
    # which is: ['bottom_left', 'bottom_right', 'top_left', 'top_right']
    positions = ['bottom_left', 'bottom_right', 'top_left', 'top_right']
    # Map positions to short filenames
    filename_map = {
        'bottom_left': 'BL.wav',
        'bottom_right': 'BR.wav',
        'top_left': 'TL.wav',
        'top_right': 'TR.wav'
    }
    filenames = []

    print("\n" + "=" * 70)
    print("DEVICE INDEX TO FILE MAPPING:")
    print("=" * 70)
    
    # Save each recording to its own WAV file
    for idx, (recording, position, mic_name, device_idx) in enumerate(zip(recordings, positions, mic_names, mic_indices)):
        filename = filename_map[position]
        filepath = os.path.join(output_dir, filename)

        # Convert floating-point audio to 16-bit integer format for WAV file
        audio_data = (recording * 32767).astype(np.int16)
        write(filepath, sample_rate, audio_data)

        filenames.append(filepath)
        print(f"Device [{device_idx}] {mic_name} -> {filename} ({position})")
        print(f"  Samples: {len(recording)}, Duration: {len(recording)/sample_rate:.3f}s")
    
    print("=" * 70)
    return filenames

# Record a synchronized audio clip from 4 microphones and save to files.
def main():
    print("=" * 70)
    print("4-Microphone Synchronized Recording System")
    print("For TDOA-based Direction of Arrival")
    print("=" * 70)

    # Select microphones (automatically mapped if calibration exists)
    mic_indices, mic_names = select_and_map_microphones()
    
    print("\n" + "=" * 70)
    print("Selected microphones:")
    positions = ['bottom_left', 'bottom_right', 'top_left', 'top_right']
    for pos, idx, name in zip(positions, mic_indices, mic_names):
        print(f"  {pos}: [{idx}] {name}")
    print("=" * 70)

    # Confirm before recording
    input("\nPress Enter to start synchronized recording...")
    mic_indices, mic_names, changed = ensure_mic_configuration(mic_indices, mic_names)
    if changed:
        print("\nDetected microphone configuration change before recording. Updated microphones:")
        positions = ['bottom_left', 'bottom_right', 'top_left', 'top_right']
        for pos, idx, name in zip(positions, mic_indices, mic_names):
            print(f"  {pos}: [{idx}] {name}")
        print("=" * 70)
    
    # Record from all 4 microphones simultaneously
    recordings = record_synchronized(mic_indices)
    
    # Save recordings
    print("\nSaving recordings...")
    filenames = save_recordings(recordings, mic_names, mic_indices)
    
    print("\n" + "=" * 70)
    print("Recording session complete!")
    print(f"Files saved to: {os.path.dirname(filenames[0])}")
    print("=" * 70)

if __name__ == "__main__":
    main()
