# Settings file

# Audio setup - matches what the drone classifier expects
SAMPLE_RATE = 16000  # How many audio samples we capture per second
CHUNK_DURATION = 1.0  # How long each audio chunk is (in seconds)
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)  # Total samples per chunk

# Physics - how fast sound travels through air
SPEED_OF_SOUND = 343.0  # meters per second (typical room temperature)

# Microphone positions (square setup, 3 meters apart)
# All mics are at ground level (z=0)
ARRAY_SIZE = 3.0  # Distance between microphones in meters
MIC_POSITIONS = {
    'bottom_left': (0.0, 0.0, 0.0),
    'bottom_right': (ARRAY_SIZE, 0.0, 0.0),
    'top_left': (0.0, ARRAY_SIZE, 0.0),
    'top_right': (ARRAY_SIZE, ARRAY_SIZE, 0.0)
}

# Microphone processing order 
MIC_ORDER = [
    "bottom_left",
    "bottom_right",
    "top_left",
    "top_right",
]

# Processing settings
REFERENCE_MIC_INDEX = 0  # Use bottom-left mic as our timing reference
MAX_TDOA = ARRAY_SIZE * 1.4142 / SPEED_OF_SOUND  # Max time delay (diagonal distance)
# 1.4142 is sqrt(2), max distance in a square is the diagonal

# Cross-correlation settings - helps us find timing differences reliably
USE_GCC_PHAT = True  # Phase transform makes correlation more robust to noise
CORRELATION_MAX_LAG = int(MAX_TDOA * SAMPLE_RATE * 1.5)  # How far to search for correlation peaks

# Calibration: fixed timing offsets measured during synchronization experiments.
# Positive values mean the microphone tends to hear sounds later than expected.
MIC_BIAS_SECONDS = {
    'bottom_left': 0.0,
    'bottom_right': 0.0,
    'top_left': 0.0,
    'top_right': 0.0,
}

# Drone-specific parameters
# Typical drone propeller acoustic characteristics:
# - Fundamental frequency: 100-300 Hz (depends on motor RPM)
# - Strong harmonics at 2f, 3f, 4f, etc.
# - Blade Passing Frequency (BPF) = RPM * num_blades / 60

DRONE_FUNDAMENTAL_RANGE = (80, 400)  # Hz - typical drone fundamental frequency range
DRONE_NUM_HARMONICS = 12  # Number of harmonics to consider for harmonic methods
DRONE_HARMONIC_BANDWIDTH = 15.0  # Hz - bandwidth around each harmonic for filtering

# Frequency bands optimized for drone localization
# Each tuple: (low_freq, high_freq, weight)
DRONE_FREQUENCY_BANDS = [
    (80, 200, 1.0),      # Fundamental range - most important
    (200, 400, 0.9),     # First harmonic range
    (400, 800, 0.8),     # Second harmonic range
    (800, 1600, 0.6),    # Higher harmonics
    (1600, 3200, 0.4),   # Upper range - less reliable but still useful
]

# SNR threshold for band selection (dB)
DRONE_SNR_THRESHOLD = 3.0

# Preprocessing parameters
DRONE_HIGHPASS_FREQ = 60.0  # Hz - remove wind/rumble but keep fundamental
DRONE_NOTCH_FREQS = [50.0, 60.0]  # Hz - power line interference
DRONE_NOTCH_Q = 30.0  # Quality factor for notch filters
