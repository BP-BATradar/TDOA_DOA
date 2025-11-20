import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sounddevice as sd
from scipy.io.wavfile import write
import numpy as np
from config.config import SAMPLE_RATE, CHUNK_DURATION
from recording.multi_device_recorder import MultiDeviceRecorder
from recording.record4_config import select_and_map_microphones

# List all microphones available on the system.
def list_microphones():
    print("=" * 70)
    print("Available microphones:")
    devices = sd.query_devices()
    for i, device in enumerate(devices):
        if device['max_input_channels'] > 0:  # Only show devices that can record
            print(f"[{i}] {device['name']} - Channels: {device['max_input_channels']}")
    print("=" * 70)

# Let user pick which 4 microphones to use for recording.
def select_microphones():
    list_microphones()

    mic_indices = []
    mic_names = []

    print("\nPlease select 4 microphones by entering their device numbers:")
    mic_positions = ['bottom_left', 'bottom_right', 'top_left', 'top_right']

    for position in mic_positions:
        while True:
            try:
                idx = int(input(f"Enter device number for {position} microphone: "))
                device = sd.query_devices(idx)
                if device['max_input_channels'] == 0:
                    print(f"Error: Device {idx} can't record audio. Please choose another.")
                    continue
                mic_indices.append(idx)
                mic_names.append(device['name'])
                break
            except (ValueError, sd.PortAudioError):
                print("Invalid device number. Please try again.")

    return mic_indices, mic_names

# Record a short audio clip from 4 separate microphones with open streams.
def record_synchronized(mic_indices, duration=CHUNK_DURATION, sample_rate=SAMPLE_RATE, verbose=True):
    if len(mic_indices) != 4: # Exactly 4 microphones are required
        raise ValueError("Exactly 4 microphones are required")

    if len(mic_indices) != 4:
        raise ValueError("Exactly 4 microphones are required")

    num_samples = int(duration * sample_rate)

    if verbose:
        print(f"\n" + "="*70)
        print(f"MULTI-DEVICE RECORDING (no shared clock)")
        print(f"="*70)
        print(f"Duration: {duration} seconds")
        print(f"Sample rate: {sample_rate} Hz")
        print(f"Target samples per mic: {num_samples}")
        print(f"Recording from {len(mic_indices)} separate devices...")

    # Set up the recorder that handles all the complex synchronization
    recorder = MultiDeviceRecorder(
        mic_indices=mic_indices,
        sample_rate=sample_rate,
        chunk_duration=duration,
        blocksize=256,
    )
    recorder.start()
    try:
        block = recorder.read_chunk(timeout=5.0)  # shape: (num_samples, 4)
    finally:
        recorder.stop()

    # Make sure we have exactly the right amount of audio
    if block.shape[0] > num_samples:
        block = block[:num_samples, :]  # Trim if too long
    elif block.shape[0] < num_samples:
        # Pad with silence if too short
        pad = np.zeros((num_samples - block.shape[0], block.shape[1]), dtype=block.dtype)
        block = np.vstack([block, pad])

    # Split the synchronized audio back into individual microphone recordings
    aligned_recordings = [block[:, i].copy() for i in range(4)]

    return aligned_recordings

# Save each microphone's audio to its own WAV file.
def save_recordings(recordings, mic_names, sample_rate=SAMPLE_RATE):
    if len(recordings) != 4: # Exactly 4 recordings are required
        raise ValueError("Exactly 4 recordings are required")

    if len(mic_names) != 4: # Exactly 4 microphone names are required
        raise ValueError("Exactly 4 microphone names are required")

    # Save to current directory (same as script location)
    output_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    positions = ['bottom_left', 'bottom_right', 'top_left', 'top_right']
    # Map positions to short filenames
    filename_map = {
        'bottom_left': 'BL.wav',
        'bottom_right': 'BR.wav',
        'top_left': 'TL.wav',
        'top_right': 'TR.wav'
    }
    filenames = []

    # Save each recording to its own WAV file
    for idx, (recording, position, mic_name) in enumerate(zip(recordings, positions, mic_names)):
        filename = filename_map[position]
        filepath = os.path.join(output_dir, filename)

        # Convert floating-point audio to 16-bit integer format for WAV file
        audio_data = (recording * 32767).astype(np.int16)
        write(filepath, sample_rate, audio_data)

        filenames.append(filepath)
        print(f"Saved: {filepath}")
        print(f"  Position: {position}")
        print(f"  Device: {mic_name}")
        print(f"  Samples: {len(recording)}")
        print(f"  Duration: {len(recording)/sample_rate:.3f}s")
    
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
    
    # Record from all 4 microphones simultaneously
    recordings = record_synchronized(mic_indices)
    
    # Save recordings
    print("\nSaving recordings...")
    filenames = save_recordings(recordings, mic_names)
    
    print("\n" + "=" * 70)
    print("Recording session complete!")
    print(f"Files saved to: {os.path.dirname(filenames[0])}")
    print("=" * 70)

if __name__ == "__main__":
    main()
