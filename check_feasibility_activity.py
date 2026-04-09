import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import cv2
import tqdm
import librosa
from moviepy.editor import VideoFileClip, AudioFileClip

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.Generator import Generator
from ProspectiveCup.utils.music_utils import extract_mel_feature
from ProspectiveCup.utils.motion_utils import vis_img, smooth_motion

# ---------------------------------------------------------------------------
# PANNs Integration
# ---------------------------------------------------------------------------
# NOTE: The PANNs model is imported lazily inside classify_instruments_panns()
#       based on the `panns_root` argument passed at runtime, so no path is
#       hardcoded here.

PANNS_SAMPLE_RATE = 32000

# Orchestral keyword filter ─ fuzzy-matched against AudioSet label strings.
# This is more robust than exact matching because AudioSet uses compound
# names (e.g. "Violin, fiddle") and omits some instruments (Oboe, Tuba)
# as standalone classes.  These keywords cover:
#   strings: violin/fiddle, cello, double bass, bowed string superclass
#   woodwinds: flute, clarinet, oboe, bassoon, woodwind superclass
#   brass: trumpet, french horn, trombone, tuba, brass superclass
#   keys / perc: piano, electric piano, timpani
#   ensembles: orchestra, string section
_ORCHESTRAL_KEYWORDS = [
    "violin", "viola", "cello", "bass",
    "flute", "clarinet", "oboe", "bassoon",
    "woodwind", "bowed string",
    "trumpet", "horn", "trombone", "tuba",
    "brass instrument",
    "piano", "timpani",
    "orchestra", "string section",
]


def _is_orchestral(label: str) -> bool:
    """Return True if an AudioSet label belongs to an orchestral instrument."""
    lo = label.lower()
    return any(kw in lo for kw in _ORCHESTRAL_KEYWORDS)


# Cnn14's spectrogram hop_size=320, sr=32000 → 100 spectrogram frames/sec.
# Cnn14_DecisionLevelMax uses interpolate_ratio=32, which maps segments back
# to the original spectrogram frame rate (~100 fps).
_PANNS_FRAME_RATE: float = PANNS_SAMPLE_RATE / 320  # ≈ 100 fps


def load_panns_model(checkpoint_path: str, device: torch.device, panns_root: str) -> nn.Module:
    """Load the PANNs Cnn14_DecisionLevelMax model for framewise predictions.

    Cnn14_DecisionLevelMax is the framewise variant of Cnn14. Its weights are
    compatible (shared conv blocks) with the standard Cnn14 checkpoint, so we
    load with strict=False to skip the att-block head that exists only in the
    decision-level variant.
    """
    if panns_root not in sys.path:
        sys.path.insert(0, panns_root)

    from pytorch.models import Cnn14_DecisionLevelMax  # noqa: E402

    model = Cnn14_DecisionLevelMax(
        sample_rate=PANNS_SAMPLE_RATE,
        window_size=1024,
        hop_size=320,
        mel_bins=64,
        fmin=50,
        fmax=14000,
        classes_num=527
    )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    # strict=False: the checkpoint was trained with Cnn14 (no att/fc head),
    # so any new parameters in DecisionLevelMax stay randomly initialised.
    missing, unexpected = model.load_state_dict(checkpoint['model'], strict=False)
    if missing:
        print(f'  [PANNs] Note – {len(missing)} new parameters not in checkpoint '
              f'(expected for DecisionLevelMax head).')
    model.to(device)
    model.eval()
    # Freeze all parameters: conv backbone is fully loaded from the pretrained
    # checkpoint; the new DecisionLevelMax head is untrained but only performs
    # max-pooling over sigmoid frame scores, so no gradients should ever flow.
    for param in model.parameters():
        param.requires_grad = False
    return model


def classify_instruments_panns(
    audio_path: str,
    checkpoint_path: str,
    panns_root: str,
    chunk_sec: float = 30.0,
    confidence_threshold: float = 0.3,
) -> dict:
    """Classify active orchestral instruments using PANNs framewise predictions.

    Uses Cnn14_DecisionLevelMax which outputs ``framewise_output`` of shape
    ``[1, frames, 527]`` at ~100 fps (one prediction per spectrogram frame).
    The full audio is split into chunks only for GPU memory safety; predictions
    are concatenated and activity intervals are derived directly from frame
    indices — no artificial sliding window required.

    Args:
        audio_path:           Path to the input audio file (mp3, wav, etc.)
        checkpoint_path:      Path to the PANNs checkpoint (``.pth``).
        panns_root:           Path to audioset_tagging_cnn root directory.
        chunk_sec:            Max chunk length (seconds) fed to the model at once.
                              Reduce if you run out of VRAM. Default: 30 s.
        confidence_threshold: Per-frame probability to treat an instrument as
                              active. Default: 0.3.

    Returns:
        Activity dict compatible with ``generate_video_with_activity``::

            {
                "Violin": [{"start": 0.0, "end": 2.5}, ...],
                "Piano":  [{"start": 1.0, "end": 4.0}],
                ...
            }
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[PANNs] Using device: {device}')

    print(f'[PANNs] Loading model (Cnn14_DecisionLevelMax) from: {checkpoint_path}')
    model = load_panns_model(checkpoint_path, device, panns_root)

    print(f'[PANNs] Loading audio: {audio_path}')
    waveform, sr = librosa.load(audio_path, sr=PANNS_SAMPLE_RATE, mono=True)
    total_duration = len(waveform) / sr
    print(f'[PANNs] Audio duration: {total_duration:.2f}s  |  SR: {sr}')

    # Load AudioSet class labels
    labels_file = os.path.join(panns_root, 'metadata', 'class_labels_indices.csv')
    with open(labels_file, 'r') as f:
        labels_lines = f.read().splitlines()[1:]
        all_labels = [line.split(',')[2].strip('"') for line in labels_lines]

    # Pre-compute which AudioSet indices correspond to orchestral instruments
    orchestral_indices = [
        i for i, label in enumerate(all_labels)
        if _is_orchestral(label)
    ]
    matched_labels = [all_labels[i] for i in orchestral_indices]
    print(f'[PANNs] Tracking {len(orchestral_indices)} orchestral-related AudioSet '
          f'classes: {matched_labels}')

    # ---- Chunk-wise framewise inference -----------------------------------
    chunk_samples = int(chunk_sec * sr)
    n_chunks = int(np.ceil(len(waveform) / chunk_samples))
    print(f'[PANNs] Running framewise inference in {n_chunks} chunk(s) '
          f'of up to {chunk_sec}s each…')

    # all_frame_probs: [total_frames, 527]
    all_frame_probs = []

    with torch.no_grad():
        for i in tqdm.tqdm(range(n_chunks), desc='PANNs framewise'):
            start_s = i * chunk_samples
            end_s   = min(start_s + chunk_samples, len(waveform))
            chunk   = waveform[start_s:end_s]

            tensor = torch.tensor(chunk).unsqueeze(0).to(device)  # [1, samples]
            output = model(tensor)
            # framewise_output: [1, frames, 527] → [frames, 527]
            frame_probs = output['framewise_output'][0].cpu().numpy()
            all_frame_probs.append(frame_probs)

    # Concatenate along time axis → [total_frames, 527]
    all_frame_probs = np.concatenate(all_frame_probs, axis=0)
    total_frames = all_frame_probs.shape[0]
    frame_duration_sec = 1.0 / _PANNS_FRAME_RATE  # ≈ 0.01 s per frame
    print(f'[PANNs] Total output frames: {total_frames} '
          f'(≈ {frame_duration_sec*1000:.1f} ms per frame)')

    # ---- Build per-instrument activity from frame-level probabilities ------
    # For each orchestral class, find frames where prob >= threshold,
    # then merge consecutive active frames into continuous intervals.
    def frames_to_intervals(active_frames: np.ndarray,
                            frame_dur: float,
                            gap_tolerance_frames: int = 5) -> list:
        """Convert a sorted array of active frame indices into time intervals.

        Consecutive frames (and gaps up to `gap_tolerance_frames` frames) are
        merged into a single interval.
        """
        if len(active_frames) == 0:
            return []
        intervals = []
        start_f = active_frames[0]
        prev_f  = active_frames[0]
        for f in active_frames[1:]:
            if f - prev_f <= gap_tolerance_frames:
                prev_f = f  # extend current interval
            else:
                intervals.append({
                    'start': round(start_f * frame_dur, 3),
                    'end':   round((prev_f + 1) * frame_dur, 3),
                })
                start_f = f
                prev_f  = f
        # Close the last interval
        intervals.append({
            'start': round(start_f * frame_dur, 3),
            'end':   round((prev_f + 1) * frame_dur, 3),
        })
        return intervals

    activity_data = {}
    for idx in orchestral_indices:
        class_name = all_labels[idx]
        probs_for_class = all_frame_probs[:, idx]  # [total_frames]
        active_frames   = np.where(probs_for_class >= confidence_threshold)[0]
        intervals = frames_to_intervals(
            active_frames,
            frame_dur=frame_duration_sec,
            gap_tolerance_frames=int(0.5 / frame_duration_sec),  # merge gaps ≤ 0.5 s
        )
        if intervals:
            activity_data[class_name] = intervals

    print(f'[PANNs] Detected instruments: {list(activity_data.keys())}')
    return activity_data


# ---------------------------------------------------------------------------
# Visualisation helpers (unchanged)
# ---------------------------------------------------------------------------

def vis_motion_with_activity(motions, activity_data, fps=30, kp_score=None, save_path='../test/result', name='_[name]_'):
    # motions [num_conductor, num_frame, 13, 2]
    if kp_score is None:  # confidence
        kp_score = np.zeros((motions[0].shape[0], 17))
        kp_score[:, :13] = 1

    window = 600
    trace_len = 30
    hand_traces = []
    
    # Ensure output directory exists
    os.makedirs(save_path, exist_ok=True)
    video_file = os.path.join(save_path, f"{name}.avi")

    wirter = cv2.VideoWriter(video_file, cv2.VideoWriter_fourcc(*'XVID'), fps,
                             (1 + len(motions) * window, window))

    for i in range(len(motions)):
        motions[i] *= window
        motion = motions[i]
        motion = smooth_motion(motion, kernel=19)
        hand_trace = np.ones((motion.shape[0] + trace_len, 2, 2)) * -1
        hand_trace[trace_len:, :, :] = motion[:, 9:11, :]
        hand_traces.append(hand_trace)

    for f in tqdm.tqdm(range(motions[0].shape[0])):
        frame = np.ones((window, 1, 3), np.uint8) * 255
        
        # Calculate current time in seconds
        current_time_sec = f / fps
        
        # Determine active instruments
        active_instruments = []
        for inst, intervals in activity_data.items():
            for inter in intervals:
                if inter['start'] <= current_time_sec <= inter['end']:
                    active_instruments.append(inst.capitalize())
                    break
        
        for i in range(len(motions)):
            motion = motions[i]
            background = np.ones((window, window, 3), np.uint8) * 255
            img = vis_img(background, motion[f], kp_score[f], hand_traces[i][f:f + trace_len, :, :])
            frame = np.concatenate((frame, img), axis=1)
            
        # Draw the text overlay on the combined frame
        text = "Playing: " + ", ".join(active_instruments) if active_instruments else "Playing: None"
        
        # Put text in top left corner (on the white border/background)
        cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 4)  # Outline
        cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 50, 50), 2)  # Fill
        
        wirter.write(frame)
        
    wirter.release()
    cv2.destroyAllWindows()
    return video_file


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def generate_video_with_activity(
    model_path: str,
    audio_path: str,
    output_dir: str,
    panns_root: str,
    panns_checkpoint: str,
    activity_path: str = None,
    chunk_sec: float = 30.0,
    confidence_threshold: float = 0.3,
):
    """Generate a conductor-motion video with instrument-activity overlay.

    Activity data can be supplied either as a pre-computed JSON file
    (``activity_path``) **or** inferred automatically by the PANNs model
    (``panns_checkpoint``).  If both are provided, the pre-computed JSON takes
    precedence.

    Args:
        model_path:            Path to the VirtualConductor Generator checkpoint.
        audio_path:            Path to the input audio file.
        output_dir:            Directory where output files are written.
        panns_root:            Path to the audioset_tagging_cnn repo root.
        panns_checkpoint:      Path to the trained PANNs ``.pth`` checkpoint.
        activity_path:         (Optional) Pre-computed activity JSON.  When
                               supplied, PANNs inference is skipped.
        chunk_sec:             Max audio chunk fed to the model at once (seconds).
                               Reduce if you run out of VRAM. Default: 30 s.
        confidence_threshold:  Per-frame probability to treat an instrument as
                               active (0–1). Default: 0.3.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # ---- Step 1: obtain activity data -------------------------------------
    if activity_path is not None and os.path.isfile(activity_path):
        print(f'Loading activity data from {activity_path}…')
        with open(activity_path, 'r') as f:
            activity_data = json.load(f)
    else:
        print('No pre-computed activity JSON found – running PANNs inference…')
        activity_data = classify_instruments_panns(
            audio_path=audio_path,
            checkpoint_path=panns_checkpoint,
            panns_root=panns_root,
            chunk_sec=chunk_sec,
            confidence_threshold=confidence_threshold,
        )
        # Save so it can be reused / inspected later
        inferred_path = os.path.join(output_dir, 'activity_panns.json')
        with open(inferred_path, 'w') as f:
            json.dump(activity_data, f, indent=2)
        print(f'Activity data saved to: {inferred_path}')

    # ---- Step 2: generate conductor motion --------------------------------
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Loading Generator model (device={device})…')
    G = Generator().to(device)
    G.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    G.eval()

    name = os.path.basename(audio_path)
    print(f'Extracting Mel spectrogram for {name}')
    feature = extract_mel_feature(audio_path)
    mel = torch.FloatTensor(feature).unsqueeze(0)

    print('Generating baseline motion…')
    music_sr = 90
    motion_fps = 30
    motion_len = int(mel.size(1) / (music_sr / motion_fps)) + 1
    motion = np.zeros([motion_len, 13, 2])

    global_limit = 60  # minutes
    for split in range(min(global_limit, int(mel.size(1) / 60 / music_sr) + 1)):
        start_idx = split * 60 * music_sr
        end_idx   = (split + 1) * 60 * music_sr
        if end_idx <= mel.shape[1]:
            mel_step = mel[:, start_idx:end_idx, :]
        else:
            final_end = mel.shape[1] - mel.shape[1] % music_sr
            mel_step  = mel[:, start_idx:final_end, :]
            if final_end - start_idx < 5 * music_sr:
                continue

        mel_step = mel_step.to(device)
        noise = torch.randn([1, int(mel_step.size(1) / music_sr), 8], device=device)
        with torch.no_grad():
            fake_step = G(mel_step, noise).cpu().numpy()[0]

        motion_start = split * 60 * motion_fps
        motion[motion_start:motion_start + fake_step.shape[0], :, :] = fake_step

    # ---- Step 3: render video with activity overlay ----------------------
    print('Rendering video with activity overlay…')
    saved_video_filename = 'activity_overlay_temp'
    temp_video_path = vis_motion_with_activity(
        [motion], activity_data, fps=motion_fps,
        save_path=output_dir, name=saved_video_filename
    )
    
    print('Adding audio track…')
    video_clip = VideoFileClip(temp_video_path)
    audio_clip = AudioFileClip(audio_path)
    try:
        min_duration = min(video_clip.duration, audio_clip.duration)
        final_clip = video_clip.subclipped(0, min_duration).with_audio(
            audio_clip.subclipped(0, min_duration)
        )
        final_path = os.path.join(output_dir, 'activity_video_final.mp4')
        final_clip.write_videofile(final_path, codec='libx264', audio_codec='aac')
    finally:
        video_clip.close()
        audio_clip.close()

    # Cleanup temp AVI
    try:
        os.remove(temp_video_path)
    except Exception:
        pass
        
    print(f'Finished! Video saved to: {final_path}')


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse

    # Ensure correct working directory context
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    parser = argparse.ArgumentParser(
        description='Generate a conductor-motion video with PANNs instrument-activity overlay.'
    )

    # --- required paths ---
    parser.add_argument(
        '--panns-root', required=True,
        help='Absolute path to the audioset_tagging_cnn repo root. '
             'Example: /home/user/audioset_tagging_cnn'
    )
    parser.add_argument(
        '--panns-checkpoint', required=True,
        help='Path to the trained PANNs Cnn14 .pth checkpoint file. '
             'Example: /home/user/audioset_tagging_cnn/Cnn14_mAP=0.431.pth'
    )
    parser.add_argument(
        '--audio', required=True, dest='audio_path',
        help='Path to the input audio file (mp3, wav, etc.).'
    )
    parser.add_argument(
        '--model', required=True, dest='model_path',
        help='Path to the VirtualConductor Generator checkpoint (.pt).'
    )

    # --- optional paths ---
    parser.add_argument(
        '--output-dir', default='output',
        help='Directory where output files are written. Default: ./output'
    )
    parser.add_argument(
        '--activity-json', default=None, dest='activity_path',
        help='(Optional) Pre-computed activity JSON. '
             'When supplied, PANNs inference is skipped.'
    )

    # --- PANNs inference tuning ---
    parser.add_argument(
        '--chunk-sec', type=float, default=30.0, dest='chunk_sec',
        help='Max audio chunk (seconds) processed per model call. '
             'Reduce if you run out of VRAM. Default: 30.0'
    )
    parser.add_argument(
        '--confidence', type=float, default=0.3, dest='confidence_threshold',
        help='Per-frame probability threshold to flag an instrument active '
             '(0–1). Default: 0.3'
    )

    args = parser.parse_args()

    generate_video_with_activity(
        model_path=args.model_path,
        audio_path=args.audio_path,
        output_dir=args.output_dir,
        panns_root=args.panns_root,
        panns_checkpoint=args.panns_checkpoint,
        activity_path=args.activity_path,
        chunk_sec=args.chunk_sec,
        confidence_threshold=args.confidence_threshold,
    )
