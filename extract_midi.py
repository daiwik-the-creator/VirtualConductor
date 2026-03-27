import os
import sys
import matplotlib.pyplot as plt
import pretty_midi

from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.inference import predict_and_save

def extract_and_visualize_midi(audio_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Running Basic Pitch on: {audio_path}")
    
    # predict_and_save takes an iterable of audio paths, output dir, 
    # and boolean flags for saving midi, model outputs, notes, etc.
    predict_and_save(
        audio_path_list=[audio_path],
        output_directory=output_dir,
        save_midi=True,
        sonify_midi=False,
        save_model_outputs=False,
        save_notes=False,
        model_or_model_path=ICASSP_2022_MODEL_PATH
    )
    
    # basic-pitch appends "_basic_pitch.mid" to the original filename
    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    midi_filename = f"{base_name}_basic_pitch.mid"
    midi_path = os.path.join(output_dir, midi_filename)
    
    print(f"Successfully extracted MIDI to: {midi_path}")
    print("Generating visualization...")
    
    # Load and visualize the MIDI
    midi_data = pretty_midi.PrettyMIDI(midi_path)
    
    plt.figure(figsize=(15, 6))
    
    # Plot all notes from all instruments
    for instrument in midi_data.instruments:
        if not instrument.is_drum:
            for note in instrument.notes:
                plt.plot(
                    [note.start, note.end], 
                    [note.pitch, note.pitch], 
                    color='blue', 
                    linewidth=2, 
                    alpha=0.7
                )
                
    plt.xlabel("Time (seconds)")
    plt.ylabel("MIDI Pitch")
    plt.title(f"Extracted MIDI Piano Roll: {base_name}")
    plt.grid(True, alpha=0.3)
    
    vis_filename = f"{base_name}_midi_visualization.png"
    vis_path = os.path.join(output_dir, vis_filename)
    plt.savefig(vis_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved visualization to: {vis_path}")

if __name__ == '__main__':
    audio_path = 'ProspectiveCup/test/test_samples/Beethoven Symphony 7.mp3'
    output_dir = 'ProspectiveCup/test/result/'
    
    extract_and_visualize_midi(audio_path, output_dir)
