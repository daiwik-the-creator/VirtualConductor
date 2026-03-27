import os
import json
import librosa
import numpy as np
import subprocess

def extract_instrument_activity(audio_path, output_dir, db_threshold=-35, min_duration_sec=0.5):
    """
    Separates the audio using demucs and calculates activity intervals for each instrument
    based on RMS energy.
    """
    os.makedirs(output_dir, exist_ok=True)
    basename = os.path.splitext(os.path.basename(audio_path))[0]
    
    # Run Demucs
    print(f"Running Demucs source separation on '{audio_path}'...")
    # By default, demucs outputs to htdemucs/<basename> inside the --out directory
    demucs_out = os.path.join(output_dir, "demucs_outputs")
    subprocess.run(["demucs", "-n", "htdemucs", "--out", demucs_out, audio_path], check=True)
    
    stems_dir = os.path.join(demucs_out, "htdemucs", basename)
    
    # Map demucs stem names to user requested keys
    # strings act as a proxy for 'other' since demucs only has vocals, drums, bass, other
    stem_mapping = {
        "drums": "drums.wav",
        "bass": "bass.wav",
        "piano": "vocals.wav", # We'll use vocals as a proxy or just leave piano empty if there's no piano model
        "strings": "other.wav"
    }

    # Demucs actually has a 6-stem model 'htdemucs_6s' that extracts:
    # vocals, drums, bass, other, piano, guitar
    # Let's run that instead for better mapping!
    print("Switching to 6-stem model for better instrument coverage...")
    subprocess.run(["demucs", "-n", "htdemucs_6s", "--out", demucs_out, audio_path], check=True)
    stems_dir = os.path.join(demucs_out, "htdemucs_6s", basename)
    
    stem_mapping = {
        "drums": "drums.wav",
        "bass": "bass.wav",
        "piano": "piano.wav",
        "strings": "other.wav" # proxy for strings
    }
    
    results = {}
    
    for instrument, filename in stem_mapping.items():
        stem_path = os.path.join(stems_dir, filename)
        if not os.path.exists(stem_path):
            print(f"Warning: Stem {filename} not found.")
            results[instrument] = []
            continue
            
        print(f"Analyzing {instrument} activity...")
        y, sr = librosa.load(stem_path, sr=None)
        
        # Calculate RMS energy per frame
        hop_length = 512
        rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
        
        # Convert RMS to decibels
        rms_db = librosa.amplitude_to_db(rms, ref=np.max)
        
        # Find active frames
        active_frames = rms_db > db_threshold
        
        # Convert frames to time
        times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
        
        # Group contiguous active frames into intervals
        intervals = []
        is_active = False
        start_time = 0.0
        
        for i, active in enumerate(active_frames):
            if active and not is_active:
                start_time = times[i]
                is_active = True
            elif not active and is_active:
                end_time = times[i]
                if (end_time - start_time) >= min_duration_sec:
                    intervals.append({"start": round(float(start_time), 1), "end": round(float(end_time), 1)})
                is_active = False
                
        # Handle case where it stays active until the very end
        if is_active:
            end_time = times[-1]
            if (end_time - start_time) >= min_duration_sec:
                intervals.append({"start": round(float(start_time), 1), "end": round(float(end_time), 1)})
                
        results[instrument] = intervals

    return results

if __name__ == "__main__":
    audio_file = r"C:\VirtualConductor\ProspectiveCup\test\test_samples\Beethoven Symphony 7.mp3"
    out_dir = r"C:\VirtualConductor\ProspectiveCup\test\result"
    
    activity = extract_instrument_activity(audio_file, out_dir)
    print("\n--- Final Instrument Activity JSON ---")
    print(json.dumps(activity, indent=4))
    
    out_json = os.path.join(out_dir, "activity.json")
    with open(out_json, "w") as f:
        json.dump(activity, f, indent=4)
    print(f"Saved activity JSON to {out_json}")
