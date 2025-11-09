# TDOA-Based Direction of Arrival (DOA) System

A real-time audio localization system using Time Difference of Arrival (TDOA) with a synchronized 4-microphone array. Calculates sound source direction using GCC-PHAT cross-correlation.

## Overview

- Records synchronized audio from 4 microphones arranged in a 1m × 1m square
- Calculates time delays using GCC-PHAT (Generalized Cross-Correlation with Phase Transform)
- Estimates azimuth and elevation angles in real-time
- Processes continuous 1-second audio chunks

### Microphone Array Layout

```
        Top View (1m × 1m square)

top_left (0, 1, 0)              top_right (1, 1, 0)
    TL ━━━━━━━━━━━━━━━━━━━━ TR
    ┃                          ┃
    ┃                          ┃
    ┃                          ┃
    BL ━━━━━━━━━━━━━━━━━━━━ BR
bottom_left (0, 0, 0)      bottom_right (1, 0, 0)

Reference: bottom_left (index 0)
```

## Installation

```bash
pip install -r requirements.txt
```

Verify audio devices:
```bash
python -c "import sounddevice; print(sounddevice.query_devices())"
```

## Usage

### Real-Time DOA Server

Continuous live direction estimation:

```bash
python recording/audio_server.py
```

Selects 4 microphones interactively and displays TDOA values and azimuth for each 1-second chunk.

### Single Recording

Record 1 second and save to WAV files:

```bash
python recording/record4.py
```

Saves files: `mic_bottom_left_*.wav`, `mic_bottom_right_*.wav`, `mic_top_left_*.wav`, `mic_top_right_*.wav`

### Offline Testing

Test on pre-recorded files (order: bottom-left, bottom-right, top-left, top-right):

```bash
python test/test_tdoa.py BL.wav BR.wav TL.wav TR.wav
python test/test_doa.py BL.wav BR.wav TL.wav TR.wav
```

## Configuration

Edit `config/config.py` to adjust:
- Sample rate (default: 16 kHz)
- Array size (default: 1m × 1m)
- Sound speed (default: 343 m/s at 20°C)

## Project Structure

```
TDOA/
├── config/config.py              # System configuration
├── localization/
│   ├── tdoa.py                   # TDOA calculation (GCC-PHAT)
│   └── doa.py                    # DOA calculation from TDOA
├── recording/
│   ├── record4.py                # 4-mic synchronized recording
│   └── audio_server.py           # Real-time TDOA/DOA server
└── test/                         # Testing scripts
```

## Important Notes

**USB Microphone Mapping**

**Critical**: USB microphone input positions may map to different device indices each time you connect them. The physical USB port position does not guarantee a consistent device index in the microphone selection. When setting up:

- Always verify which physical microphone corresponds to which device index
- Test microphone assignments before recording
- Consider labeling USB ports or using consistent connection order
- Device indices may change after system reboot or reconnection

**Synchronization**

All 4 microphones must record in perfect sync. The system uses synchronized `sounddevice.InputStream` callbacks to ensure timing accuracy.

**Sound Speed**

Default: 343 m/s (20°C). Adjust in `config/config.py` for different temperatures (15°C: 340 m/s, 25°C: 346 m/s).
