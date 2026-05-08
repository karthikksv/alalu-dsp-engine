import os
import numpy as np
import librosa
import pyrubberband as pyrb
import soundfile as sf
import scipy.signal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Alalu Audio Engine V1")

class TransitionRequest(BaseModel):
    track_a_path: str
    track_b_path: str
    transition_start_time: float  # Seconds into Track A to start the mix
    mix_duration: int = 30        # Duration of the crossfade in seconds

def apply_hpf(data, sr, cutoff_freq=500):
    """Applies a High-Pass Filter to cut bass frequencies."""
    nyquist = 0.5 * sr
    normal_cutoff = cutoff_freq / nyquist
    b, a = scipy.signal.butter(4, normal_cutoff, btype='high', analog=False)
    filtered_data = scipy.signal.filtfilt(b, a, data)
    return filtered_data

@app.post("/v1/engine/render-transition")
async def render_transition(req: TransitionRequest):
    if not os.path.exists(req.track_a_path) or not os.path.exists(req.track_b_path):
        raise HTTPException(status_code=400, detail="Audio files not found at specified paths.")

    print("--- Starting Alalu DSP Engine ---")
    
    # Define the universal standard for the DSP engine
    TARGET_SR = 44100 
    
    # 1. Load Audio (Force mono and STRICT target sample rate)
    print(f"Loading tracks and resampling to {TARGET_SR}Hz...")
    y_a, sr_a = librosa.load(req.track_a_path, sr=TARGET_SR, mono=True)
    y_b, sr_b = librosa.load(req.track_b_path, sr=TARGET_SR, mono=True)

    # 2. Analyze BPM
    print("Analyzing BPM...")
    tempo_a, _ = librosa.beat.beat_track(y=y_a, sr=TARGET_SR)
    tempo_b, _ = librosa.beat.beat_track(y=y_b, sr=TARGET_SR)
    bpm_a = tempo_a[0] if hasattr(tempo_a, "__len__") else tempo_a
    bpm_b = tempo_b[0] if hasattr(tempo_b, "__len__") else tempo_b
    
    print(f"Track A: {bpm_a:.2f} BPM | Track B: {bpm_b:.2f} BPM")

    # BPM Guardrail
    if abs(bpm_a - bpm_b) > 10:
        raise HTTPException(status_code=400, detail="BPM delta > 10. Cannot mix cleanly.")

    # 3. Time-Stretching (Warp B to match A)
    stretch_ratio = bpm_b / bpm_a
    if round(stretch_ratio, 3) != 1.000:
        print(f"Stretching Track B by ratio: {stretch_ratio:.4f}")
        y_b = pyrb.time_stretch(y_b, TARGET_SR, stretch_ratio)
    else:
        print("BPMs match. No stretching required.")

    # 4. THE ANCHOR ALIGNMENT (First-Beat Detection)
    print("Finding the True Anchor (Downbeat) of Track B...")
    y_b_trimmed, _ = librosa.effects.trim(y_b, top_db=40)
    y_b_intro = y_b_trimmed[:int(5 * TARGET_SR)]
    
    onsets_b = librosa.onset.onset_detect(y=y_b_intro, sr=TARGET_SR, units='samples', backtrack=False)
    if len(onsets_b) == 0:
        raise HTTPException(status_code=400, detail="Could not find a rhythmic anchor in Track B.")
    
    anchor_sample_b = onsets_b[0]
    y_b = y_b_trimmed[anchor_sample_b:]
    print(f"Track B Anchor found and sliced at sample {anchor_sample_b}")

    # 5. THE QUANTIZER (Grid Snapping)
    print(f"Requested Wall-Clock Start: {req.transition_start_time}s")
    _, beats_a = librosa.beat.beat_track(y=y_a, sr=TARGET_SR)
    beat_times_a = librosa.frames_to_time(beats_a, sr=TARGET_SR)
    
    closest_beat_idx = (np.abs(beat_times_a - req.transition_start_time)).argmin()
    snapped_start_time = beat_times_a[closest_beat_idx]
    print(f"Snapped Musical Start: {snapped_start_time:.3f}s")
    
    start_sample_a = int(snapped_start_time * TARGET_SR)
    mix_samples = int(req.mix_duration * TARGET_SR)
    end_sample_a = start_sample_a + mix_samples

    # 6. ELITE MICRO-PHASE ALIGNMENT (Sub-Bass Correlation & Polarity)
    print("Executing Sub-Bass Phase Alignment & Polarity Check...")
    slice_len = int(0.05 * TARGET_SR)
    kick_a_raw = y_a[start_sample_a : start_sample_a + slice_len]
    kick_b_raw = y_b[:slice_len]
    
    min_kick_len = min(len(kick_a_raw), len(kick_b_raw))
    kick_a_raw = kick_a_raw[:min_kick_len]
    kick_b_raw = kick_b_raw[:min_kick_len]

    nyquist = 0.5 * TARGET_SR
    b_low, a_low = scipy.signal.butter(2, 100 / nyquist, btype='low')
    kick_a_sub = scipy.signal.filtfilt(b_low, a_low, kick_a_raw)
    kick_b_sub = scipy.signal.filtfilt(b_low, a_low, kick_b_raw)

    correlation = scipy.signal.correlate(kick_a_sub, kick_b_sub, mode='full')
    shift = np.argmax(np.abs(correlation)) - (min_kick_len - 1)
    
    max_corr_value = correlation[np.argmax(np.abs(correlation))]
    if max_corr_value < 0:
        print("⚠️ Phase Inversion Detected! Flipping Track B's polarity.")
        y_b = y_b * -1.0 

    print(f"Sub-bass phase offset detected: shifting Track B by {shift} samples.")

    if shift > 0:
        y_b = np.pad(y_b, (shift, 0), mode='constant')
    elif shift < 0:
        y_b = y_b[abs(shift):]

   # --- 7. SMART EQ BASS-SWAP & ZERO-CROSSING ---
    print("Executing Smart EQ Bass-Swap with Zero-Crossing...")
    
    segment_a = y_a[start_sample_a:end_sample_a]
    segment_b = y_b[:mix_samples]

    min_len = min(len(segment_a), len(segment_b))
    segment_a = segment_a[:min_len]
    segment_b = segment_b[:min_len]

    # Crossover Filters (250Hz)
    nyquist = 0.5 * TARGET_SR
    b_low, a_low = scipy.signal.butter(4, 250 / nyquist, btype='low')
    b_high, a_high = scipy.signal.butter(4, 250 / nyquist, btype='high')

    a_bass = scipy.signal.filtfilt(b_low, a_low, segment_a)
    a_mids_highs = scipy.signal.filtfilt(b_high, a_high, segment_a)
    b_bass = scipy.signal.filtfilt(b_low, a_low, segment_b)
    b_mids_highs = scipy.signal.filtfilt(b_high, a_high, segment_b)

    t = np.linspace(0, 1.0, min_len)
    fade_out = np.cos(t * np.pi / 2)
    fade_in = np.sin(t * np.pi / 2)

    # --- ZERO-CROSSING BASS SWAP ---
    # Create a tiny 50ms (0.05s) crossfade window right at the center swap point
    mid_point = min_len // 2
    fade_samples = int(0.05 * TARGET_SR) 
    
    bass_fade_out = np.linspace(1.0, 0.0, fade_samples)
    bass_fade_in = np.linspace(0.0, 1.0, fade_samples)
    
    mixed_bass = np.zeros(min_len)
    
    # Track A Bass plays until the fade window
    mixed_bass[:mid_point - fade_samples//2] = a_bass[:mid_point - fade_samples//2]
    
    # The 50ms Smooth Swap
    fade_start = mid_point - fade_samples//2
    fade_end = fade_start + fade_samples
    mixed_bass[fade_start:fade_end] = (a_bass[fade_start:fade_end] * bass_fade_out) + \
                                      (b_bass[fade_start:fade_end] * bass_fade_in)
                                      
    # Track B Bass takes over
    mixed_bass[fade_end:] = b_bass[fade_end:]

    # Smooth Mid/High Blend
    mixed_mids_highs = (a_mids_highs * fade_out) + (b_mids_highs * fade_in)

    # Recombine
    mixed_segment = mixed_bass + (mixed_mids_highs * 0.85)

    # 8. Final Export
    output_filename = "alalu_transition_test.wav"
    sf.write(output_filename, mixed_segment, TARGET_SR)

    # 8. Export Output
    output_filename = "alalu_transition_test.wav"
    print(f"Exporting to {output_filename}...")
    sf.write(output_filename, mixed_segment, TARGET_SR)
    
    print("--- Mix Complete ---")
    return {"status": "success", "file": output_filename, "bpm_a": round(bpm_a, 2)}