import os
import sys
import time
from datetime import datetime
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import (
    ARRAY_SIZE,
    CHUNK_DURATION,
    MIC_ORDER,
    MIC_POSITIONS,
    MIC_BIAS_SECONDS,
    REFERENCE_MIC_INDEX,
    SAMPLE_RATE,
)
from localization.doa import DOACalculator
from localization.tdoa import TDOACalculator
from localization.tdoa_factory import create_tdoa_calculator
from localization.multilateration import MultilaterationCalculator
from recording.record4_config import (
    select_and_map_microphones,
    ensure_mic_configuration,
)
from recording.multi_device_recorder import MultiDeviceRecorder

REFERENCE_LABEL = MIC_ORDER[REFERENCE_MIC_INDEX]  # Which mic we use as timing reference
TDOA_LABELS = [label for idx, label in enumerate(MIC_ORDER) if idx != REFERENCE_MIC_INDEX] # TDOA labels
TDOA_MODE = 'drone'  # Using enhanced TDOA optimized for drone sound localization

# Build microphone position array from order.
def build_mic_position_array(order: list[str]) -> np.ndarray:
    try:
        positions = [MIC_POSITIONS[label] for label in order] # Get microphone positions in the right order from config
    except KeyError as exc:
        raise KeyError(f"Missing microphone position for: {exc.args[0]}") from exc # Missing microphone position
    return np.asarray(positions, dtype=float) # Return microphone position array

# Print microphone selection.
def print_microphone_selection(mic_indices: list[int], mic_names: list[str]) -> None:
    print("\nSelected microphones:")
    for label, device_idx, device_name in zip(MIC_ORDER, mic_indices, mic_names):
        role = "(reference)" if label == REFERENCE_LABEL else "" # Role is reference if the label is the reference label
        print(f"  {label:>12}: [{device_idx}] {device_name} {role}") # Print microphone selection


def refresh_mic_configuration(mic_indices, mic_names):
    updated_indices, updated_names, changed = ensure_mic_configuration(
        mic_indices,
        mic_names,
    )
    if changed:
        print("\nDetected microphone configuration change. Updated selection:")
        print_microphone_selection(updated_indices, updated_names)
    return updated_indices, updated_names

# Format TDOA output.
def format_tdoa_output(tdoas: np.ndarray) -> str:
    lines = ["TDOA relative to bottom_left (reference):"]
    for label, tdoa in zip(TDOA_LABELS, tdoas):
        lines.append(f"  {label:>12}: {tdoa:+.6f} s  ({tdoa * 1e6:+8.2f} µs)") # Format TDOA output
    return "\n".join(lines) # Return formatted TDOA output

# Make direction results look nice and easy to understand.
def format_doa_output(direction_vector: np.ndarray, azimuth_deg: float) -> str:
    x, y, z = direction_vector 
    return (
        "Direction of Arrival (DOA):\n" # Return formatted DOA output
        f"  Azimuth: {azimuth_deg:6.2f}°\n" # Format azimuth
        f"  Direction vector: [x={x:+.4f}, y={y:+.4f}, z={z:+.4f}]" # Format direction vector
    )

# Make position results look nice and easy to understand.
def format_multilateration_output(x: float, y: float, info: dict) -> str:
    lines = ["Sound Source Position (Multilateration):"] # Return formatted multilateration output
    lines.append(f"  X: {x:7.3f} m") # Format x
    lines.append(f"  Y: {y:7.3f} m") # Format y
    lines.append(f"  Optimization cost: {info['cost']:.6f}") # Format optimization cost
    lines.append(f"  Success: {info['success']}") # Format success
    return "\n".join(lines)

# Main function for the audio server.
def main() -> None:
    print("=" * 80)
    print("Real-Time TDOA/DOA/Multilateration Audio Server")
    print("=" * 80)

    # User picks which microphones to use (automatically mapped if calibration exists)
    mic_indices, mic_names = select_and_map_microphones()
    print_microphone_selection(mic_indices, mic_names)

    # Set up calculators for timing differences, direction finding, and position
    mic_positions_array = build_mic_position_array(MIC_ORDER)
    
    # Enable bandpass filtering for better drone sound localization
    print("\nTDOA Configuration:")
    print(f"  Mode: {TDOA_MODE.upper()}")
    if TDOA_MODE.lower() in ('standard', 'enhanced', 'drone', 'drone_enhanced'):
        print(f"  Using enhanced multi-band analysis" if TDOA_MODE.lower() in ('enhanced', 'drone', 'drone_enhanced') else "  Using standard GCC-PHAT")
    print("  Bandpass filter: 200-4000 Hz (optimized for drone sounds)")
    print("  Correlation quality monitoring: ENABLED")
    
    tdoa_calculator = create_tdoa_calculator(
        mode=TDOA_MODE,
        sample_rate=SAMPLE_RATE,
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
    doa_calculator = DOACalculator(
        mic_positions=mic_positions_array,
        reference_mic=REFERENCE_MIC_INDEX,
    )
    multilateration_calculator = MultilaterationCalculator(
        mic_positions=mic_positions_array,
        reference_mic=REFERENCE_MIC_INDEX,
    )

    # Make sure we're using 1-second chunks for best results
    duration = 1.0
    if not np.isclose(float(CHUNK_DURATION), 1.0):
        print(
            f"Warning: CHUNK_DURATION in config is {CHUNK_DURATION}s. "
            "Using 1.0s for synchronized processing."
        )
    
    # Recording interval: 1 second of recording every 3 seconds
    recording_interval = 3.0  # seconds between recordings
    
    num_samples = int(duration * SAMPLE_RATE)

    print(f"\nRecording 1 second every {recording_interval} seconds...")
    print("Press Ctrl+C to stop.\n")

    chunk_counter = 0

    try:
        while True:
            mic_indices, mic_names = refresh_mic_configuration(mic_indices, mic_names)
            chunk_counter += 1
            chunk_start = datetime.now()
            
            # Create a fresh recorder for each capture to ensure synchronization
            recorder = MultiDeviceRecorder(
                mic_indices=mic_indices,
                sample_rate=SAMPLE_RATE,
                chunk_duration=duration,
                blocksize=256,
            )
            recorder.start()
            
            try:
                # Get synchronized audio from all microphones (shape: num_samples x 4)
                audio_block = recorder.read_chunk(timeout=5.0)
                
                # Ensure we have exactly the right amount of audio (same as record4.py)
                if audio_block.shape[0] > num_samples:
                    audio_block = audio_block[:num_samples, :]  # Trim if too long
                elif audio_block.shape[0] < num_samples:
                    # Pad with silence if too short
                    pad = np.zeros((num_samples - audio_block.shape[0], audio_block.shape[1]), 
                                 dtype=audio_block.dtype)
                    audio_block = np.vstack([audio_block, pad])
                
            finally:
                recorder.stop()

            # Figure out timing differences between mics
            tdoas = tdoa_calculator.calculate_tdoa(audio_block)
            
            # Get correlation quality metrics
            correlation_qualities = tdoa_calculator.get_correlation_quality()
            is_reliable = tdoa_calculator.is_correlation_reliable(min_quality=2.5)
            avg_quality = np.mean(correlation_qualities) if correlation_qualities else 0

            # Convert timing differences to direction
            direction_vector, azimuth_deg, _ = doa_calculator.calculate_direction(tdoas)
            
            # Calculate actual position using multilateration with DOA constraint
            x, y, mlat_info = multilateration_calculator.calculate_position_2d(
                tdoas,
                doa_azimuth_deg=azimuth_deg,
                enforce_inside=True,
            )

            # Calculate distance from array center
            array_center_x = ARRAY_SIZE / 2.0
            array_center_y = ARRAY_SIZE / 2.0
            distance_from_center = np.sqrt((x - array_center_x)**2 + (y - array_center_y)**2)

            # Show results in real-time with quality indicator
            print("-" * 80)
            print(
                f"Chunk #{chunk_counter:04d} | {chunk_start.strftime('%Y-%m-%d %H:%M:%S')}"
            )
            
            # Quality indicator
            quality_icon = "✓" if is_reliable else "⚠"
            print(f"  Quality: {quality_icon} {avg_quality:.1f} {'(RELIABLE)' if is_reliable else '(WEAK - results may be inaccurate)'}")
            
            print(f"  Azimuth: {azimuth_deg:6.2f}° | Position: ({x:6.2f}, {y:6.2f}) m | Distance: {distance_from_center:6.3f} m | Cost: {mlat_info['cost']:.4f}")
            
            # Show detailed quality if unreliable
            if not is_reliable:
                print(f"  Correlation per mic: {[f'{q:.1f}' for q in correlation_qualities]}")
            
            sys.stdout.flush()
            
            # Wait before next recording
            time.sleep(recording_interval - duration)

    except KeyboardInterrupt:
        print("\nStopping audio server...")
        print(f"Total recordings captured: {chunk_counter}")


if __name__ == "__main__":
    main()

