import librosa
import os

def check_bpm(file_path):
    print(f"--- Analyzing: {os.path.basename(file_path)} ---")
    try:
        # Load audio (sr=None preserves native sample rate)
        y, sr = librosa.load(file_path, sr=None)

        # Detect tempo
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

        # Handle the case where tempo might be an array
        bpm = tempo[0] if hasattr(tempo, "__len__") else tempo

        print(f"Detected BPM: {bpm:.2f}")
        return bpm
    except Exception as e:
        print(f"Error analyzing {file_path}: {e}")
        return None

if __name__ == "__main__":
    # Update these with your actual filenames from Beatport
    track1 = "NTO (FR) - Invisible (Original Mix).wav" 
    track2 = "Ben Böhmer - Beyond Beliefs (Original Mix).wav"

    bpm1 = check_bpm(track1)
    bpm2 = check_bpm(track2)

    if bpm1 and bpm2:
        diff = abs(bpm1 - bpm2)
        print(f"\nBPM Difference: {diff:.2f}")
        if diff > 10:
            print("⚠️ ALERT: BPM difference is > 10. Warping may sound distorted.")