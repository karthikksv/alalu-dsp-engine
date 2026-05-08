# Alalu Audio Engine (Core V1)

## Overview
The Alalu Audio Engine is a headless, Python-based Digital Signal Processing (DSP) core designed to execute venue-ready, automated DJ transitions. 

Unlike standard automated crossfaders that simply overlap audio, Alalu operates at the sub-millisecond level to manipulate acoustic physics. It perfectly aligns transients, corrects phase cancellation, and executes EQ-isolated bass swaps to ensure nightclub subwoofers maintain continuous, distortion-free power.

This API acts as the "Rendering Core" for the broader Alalu Nightlife System, waiting for transition parameters (phasing, timestamps, tracks) to be passed down from the intelligent queuing layer.

## Core Features
* **Target Sample Rate Standardization:** Forces all incoming audio into a strict 44100Hz container to prevent pitch warping and timeline desynchronization.
* **Anchor Alignment (Transient Detection):** Ignores microscopic "pre-beat" atmospheric noise and mathematically locks onto the first true physical impact (kick drum) of the incoming track.
* **Grid Snapping (Quantization):** Converts arbitrary "wall-clock" timestamps into musical grid coordinates, ensuring flawless 4/4 tempo alignment.
* **Sub-Bass Micro-Phase Correlation:** Analyzes the physical sine waves of the kick drums and adjusts Track B by microscopic sample increments to prevent frequency phase-cancellation.
* **Polarity Inversion Defense:** Detects if incoming audio waves are upside-down (negative polarity) and mathematically flips them to guarantee maximum sub-bass punch.
* **Smart EQ Bass-Swap with Zero-Crossing:** Isolates frequencies below 250Hz. Track B's bass remains muted during the mix until a precise 50-millisecond zero-crossing fade swaps the low-end perfectly, eliminating audio "pops" or frequency clashing.

## Installation & Prerequisites

**1. System Requirements:**
* Python 3.8+
* `ffmpeg` installed on the system machine (required for librosa audio handling).
* `rubberband-cli` installed on the system (required for pyrubberband time-stretching).

**2. Python Dependencies:**
Create a virtual environment and install the required DSP and API libraries:
```bash
pip install fastapi uvicorn librosa pyrubberband soundfile scipy numpy pydantic

Usage (API Endpoint)
Run the local server using Uvicorn:

Bash
uvicorn main:app --reload
Endpoint: POST /v1/engine/render-transition

JSON Payload:

JSON
{
  "track_a_path": "path/to/track_a.wav",
  "track_b_path": "path/to/track_b.wav",
  "transition_start_time": 376.0, 
  "mix_duration": 30
}
Note: transition_start_time represents the exact "wall-clock" seconds into Track A where the 30-second crossfade should begin. The engine will automatically quantize this request to the nearest actual beat.

Output:
The engine will return a JSON success status and write a fully mastered alalu_transition_test.wav file to the root directory.

The DSP Pipeline Architecture
When a payload is received, the engine executes the following sequential pipeline:

Standardization: Load tracks and force mono/44100Hz.

Analysis: Extract BPM metrics.

Warping: Apply high-fidelity time-stretching to Track B to match Track A's tempo.

Anchoring: Find Track B's true downbeat.

Quantization: Snap the requested start time to Track A's grid.

Phase & Polarity: Execute cross-correlation on the sub-bass frequencies and align/flip Track B.

Smart EQ Crossover: Split frequencies at 250Hz, execute a constant-power crossfade on the mids/highs, and execute a zero-crossing swap on the sub-bass.

Export: Recombine frequencies and render the output.

Roadmap (V2 Considerations)
Automated Phrasing: Build a metadata layer to detect the "outro" drop of Track A and automatically generate the transition_start_time.

Harmonic Guardrails: Implement Camelot Wheel key-detection (librosa.feature.chroma_stft) to prevent dissonant tracks from mixing.

LUFS Normalization: Pre-scan incoming tracks and adjust gain staging to a standard -14 LUFS to prevent volume spikes.when you're ready to start mapping out the voting system and the data architecture!