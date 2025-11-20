import os
import sys
import json
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import SAMPLE_RATE, CHUNK_DURATION
from recording.record4 import select_microphones, record_synchronized
from localization.tdoa import TDOACalculator

MIC_MAPPING_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'mic_mapping.json'
)

EXPECTED_POSITION_ORDER = ['bottom_left', 'bottom_right', 'top_left', 'top_right']

def record_calibration_clap(mic_indices, duration=2.0, sample_rate=SAMPLE_RATE):
    print("\n" + "=" * 70)
    print("CALIBRATION RECORDING")
    print("=" * 70)
    print("Please clap at the known position (near bottom-left microphone).")
    print(f"Recording for {duration} seconds...")
    print("Get ready to clap in 3 seconds...")
    
    import time
    for i in range(3, 0, -1):
        print(f"{i}...")
        time.sleep(1)
    
    print("CLAP NOW!")
    
    recordings = record_synchronized(mic_indices, duration=duration, sample_rate=sample_rate, verbose=False)
    
    print("Recording complete!")
    print("=" * 70)
    
    return recordings

def calculate_all_tdoas(audio_signals, sample_rate=SAMPLE_RATE):
    num_mics = audio_signals.shape[1]
    
    tdoa_calc = TDOACalculator(
        sample_rate=sample_rate,
        reference_mic=0,
        use_gcc_phat=True,
        apply_bandpass=True,
        bandpass_freq=(200, 4000)
    )
    
    arrival_times = np.zeros(num_mics)
    arrival_times[0] = 0.0
    
    tdoa_calc.reference_mic = 0
    tdoas = tdoa_calc.calculate_tdoa(audio_signals)
    
    tdoa_idx = 0
    for i in range(1, num_mics):
        arrival_times[i] = tdoas[tdoa_idx]
        tdoa_idx += 1
    
    return arrival_times

def determine_arrival_order(arrival_times):
    sorted_indices = np.argsort(arrival_times)
    return sorted_indices, arrival_times

def map_mics_to_positions(mic_indices, mic_names, arrival_order):
    if len(mic_indices) != 4 or len(arrival_order) != 4:
        raise ValueError("Exactly 4 microphones are required")
    
    mapping = {}
    position_to_physical = {}
    
    for position_idx, position_label in enumerate(EXPECTED_POSITION_ORDER):
        physical_mic_idx = arrival_order[position_idx]
        physical_device_idx = mic_indices[physical_mic_idx]
        physical_device_name = mic_names[physical_mic_idx]
        
        mapping[str(physical_device_idx)] = {
            'position': position_label,
            'logical_index': position_idx,
            'device_name': physical_device_name
        }
        
        position_to_physical[position_label] = physical_device_idx
    
    return mapping, position_to_physical

def save_mic_mapping(mapping, position_to_physical):
    mic_order = []
    for position in EXPECTED_POSITION_ORDER:
        if position in position_to_physical:
            physical_idx = position_to_physical[position]
            device_info = mapping.get(str(physical_idx)) or mapping.get(physical_idx) or {}
            if device_info:
                mic_order.append(device_info.get('position', position))
            else:
                mic_order.append(position)
    
    data = {
        'mapping': mapping,
        'position_to_physical': position_to_physical,
        'mic_order': mic_order
    }
    
    with open(MIC_MAPPING_FILE, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"\nMicrophone mapping saved to: {MIC_MAPPING_FILE}")

def load_mic_mapping():
    if not os.path.exists(MIC_MAPPING_FILE):
        return None
    
    try:
        with open(MIC_MAPPING_FILE, 'r') as f:
            data = json.load(f)
        return data
    except (json.JSONDecodeError, IOError):
        return None

def get_mapped_mic_indices(mic_indices):
    mapping_data = load_mic_mapping()
    if mapping_data is None:
        return mic_indices
    
    position_to_physical = mapping_data.get('position_to_physical', {})
    if not position_to_physical:
        return mic_indices
    
    mapped_indices = []
    for position in EXPECTED_POSITION_ORDER:
        if position in position_to_physical:
            physical_idx = position_to_physical[position]
            if physical_idx in mic_indices:
                mapped_indices.append(physical_idx)
            else:
                print(f"Warning: Physical mic {physical_idx} for {position} not found in selected mics")
                return mic_indices
        else:
            print(f"Warning: No mapping found for position {position}")
            return mic_indices
    
    return mapped_indices

def get_mapped_mic_names(mic_indices, mic_names):
    mapping_data = load_mic_mapping()
    if mapping_data is None:
        return mic_names
    
    mapping = mapping_data.get('mapping', {})
    if not mapping:
        return mic_names
    
    mapped_names = []
    for physical_idx in mic_indices:
        device_info = mapping.get(str(physical_idx)) or mapping.get(physical_idx) or {}
        if device_info:
            mapped_names.append(device_info.get('device_name', mic_names[mic_indices.index(physical_idx)]))
        else:
            mapped_names.append(mic_names[mic_indices.index(physical_idx)])
    
    return mapped_names

def select_and_map_microphones():
    mapping_data = load_mic_mapping()
    
    if mapping_data is None:
        print("=" * 70)
        print("NO MICROPHONE MAPPING FOUND")
        print("=" * 70)
        print("You need to run calibration first to identify microphone positions.")
        print("Run: python recording/record4_config.py")
        print("=" * 70)
        response = input("\nWould you like to run calibration now? (y/n): ")
        if response.lower() == 'y':
            initialize_microphone_mapping()
            mapping_data = load_mic_mapping()
        else:
            print("Using manual microphone selection without mapping...")
            return select_microphones()
    
    position_to_physical = mapping_data.get('position_to_physical', {})
    mapping = mapping_data.get('mapping', {})
    
    if not position_to_physical or not mapping:
        print("Warning: Invalid mapping data. Using manual selection...")
        return select_microphones()
    
    import sounddevice as sd
    
    print("=" * 70)
    print("AUTOMATIC MICROPHONE SELECTION")
    print("=" * 70)
    print("Using saved microphone mapping:")
    
    mapped_indices = []
    mapped_names = []
    
    for position in EXPECTED_POSITION_ORDER:
        physical_idx = position_to_physical[position]
        device_info = mapping.get(str(physical_idx)) or mapping.get(physical_idx) or {}
        device_name = device_info.get('device_name', f'Device {physical_idx}')
        
        try:
            device = sd.query_devices(physical_idx)
            if device['max_input_channels'] == 0:
                print(f"Warning: Device {physical_idx} ({device_name}) cannot record.")
                print("Falling back to manual selection...")
                return select_microphones()
            mapped_indices.append(physical_idx)
            mapped_names.append(device['name'])
            print(f"  {position:>12}: [{physical_idx}] {device['name']}")
        except (sd.PortAudioError, IndexError):
            print(f"Warning: Device {physical_idx} ({device_name}) not found.")
            print("Falling back to manual selection...")
            return select_microphones()
    
    print("=" * 70)
    
    return mapped_indices, mapped_names

def initialize_microphone_mapping():
    print("=" * 70)
    print("MICROPHONE POSITION CALIBRATION")
    print("=" * 70)
    print("This script will help you identify which physical microphone")
    print("corresponds to which logical position (BL, BR, TL, TR).")
    print("\nYou will clap at a known position near the bottom-left microphone.")
    print("The system will analyze TDOA to determine the arrival order.")
    print("=" * 70)
    
    mic_indices, mic_names = select_microphones()
    
    print("\n" + "=" * 70)
    print("Selected microphones:")
    for i, (idx, name) in enumerate(zip(mic_indices, mic_names)):
        print(f"  Physical mic {i}: [{idx}] {name}")
    print("=" * 70)
    
    input("\nPress Enter when ready to record calibration clap...")
    
    recordings = record_calibration_clap(mic_indices, duration=2.0)
    
    audio_block = np.column_stack(recordings)
    
    print("\nAnalyzing TDOA to determine microphone positions...")
    arrival_times = calculate_all_tdoas(audio_block)
    
    arrival_order, arrival_times = determine_arrival_order(arrival_times)
    
    print("\n" + "=" * 70)
    print("ARRIVAL ORDER ANALYSIS")
    print("=" * 70)
    print("Microphones ordered by sound arrival time (first to last):")
    for order_idx, physical_idx in enumerate(arrival_order):
        position_label = EXPECTED_POSITION_ORDER[order_idx]
        device_name = mic_names[physical_idx]
        device_idx = mic_indices[physical_idx]
        arrival_time = arrival_times[physical_idx]
        print(f"  {order_idx + 1}. {position_label:>12} -> Physical mic {physical_idx} "
              f"([{device_idx}] {device_name}) - TDOA: {arrival_time:+.6f}s")
    print("=" * 70)
    
    mapping, position_to_physical = map_mics_to_positions(mic_indices, mic_names, arrival_order)
    
    save_mic_mapping(mapping, position_to_physical)
    
    print("\n" + "=" * 70)
    print("CALIBRATION COMPLETE")
    print("=" * 70)
    print("Microphone mapping:")
    for position in EXPECTED_POSITION_ORDER:
        physical_idx = position_to_physical[position]
        info = mapping.get(str(physical_idx)) or mapping.get(physical_idx) or {}
        print(f"  {position:>12}: Physical device [{physical_idx}] {info.get('device_name', 'Unknown')}")
    print("=" * 70)
    
    return mapping, position_to_physical

if __name__ == "__main__":
    initialize_microphone_mapping()

