import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import cv2
import tqdm
import librosa
from moviepy import VideoFileClip, AudioFileClip

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.Generator import Generator
from ProspectiveCup.utils.music_utils import extract_mel_feature
from ProspectiveCup.utils.motion_utils import vis_img, smooth_motion

# ---------------------------------------------------------------------------
# ICKAN Integration
# ---------------------------------------------------------------------------
# NOTE: The ICKAN model is imported lazily inside classify_instruments_ickan()
#       based on the `ickan_root` argument passed at runtime, so no path is
#       hardcoded here.

# Instrument classes – must match the order used during ICKAN training.
ICKAN_CLASS_NAMES = [
    'Piano', 'Violin', 'Guitar', 'Cello', 'Saxophone', 'Flute', 'Oboe',
    'Clarinet', 'Trumpet', 'Trombone', 'French Horn', 'Double Bass',
    'Harp', 'Harmonica', 'Accordion', 'Organ', 'Marimba', 'Vibraphone',
    'Celesta', 'Xylophone'
]

# MFCC parameters – must match the AudioDataset_MFCC settings used during training.
ICKAN_SAMPLE_RATE = 22050
ICKAN_N_MELS      = 64        # n_mfcc
ICKAN_N_FFT       = 1024
ICKAN_HOP_LENGTH  = 512
ICKAN_MAX_LENGTH  = 431       # time-axis length


def load_ickan_model(checkpoint_path: str, device: torch.device, ickan_root: str) -> nn.Module:
    """Load the ICKAN model from a checkpoint file.

    Args:
        checkpoint_path: Path to a ``checkpoint_epoch_N.pth`` file produced by
            ``train_all_mfcc.py``.
        device: Torch device to load the weights onto.
        ickan_root: Absolute path to the ICKAN repo root (the folder that
            contains the ``models/`` sub-package).  Added to ``sys.path`` so
            the ICKAN model class can be imported regardless of where the repo
            lives on the current machine.

    Returns:
        Loaded, eval-mode ICKAN model.
    """
    # Lazy path injection – only add once.
    if ickan_root not in sys.path:
        sys.path.insert(0, ickan_root)

    from models.conv_and_kan import ICKAN  # noqa: E402

    model = ICKAN().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    # Checkpoints saved by train_all_mfcc.py wrap state in a dict.
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  Loaded ICKAN checkpoint from epoch {checkpoint.get('epoch', '?')} "
              f"(loss={checkpoint.get('loss', '?'):.4f})")
    else:
        # Bare state-dict fallback.
        model.load_state_dict(checkpoint)
        print("  Loaded ICKAN bare state-dict.")
    model.eval()
    return model


def _audio_to_mfcc_tensor(waveform: np.ndarray, sr: int) -> torch.Tensor:
    """Convert a raw waveform into the MFCC tensor expected by ICKAN.

    Returns:
        FloatTensor of shape ``[1, 1, n_mels, max_length]`` (batch=1, channel=1).
    """
    mfcc = librosa.feature.mfcc(
        y=waveform,
        sr=sr,
        n_mfcc=ICKAN_N_MELS,
        n_fft=ICKAN_N_FFT,
        hop_length=ICKAN_HOP_LENGTH,
    )
    # Normalise (same as AudioDataset_MFCC)
    mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)

    # Pad or trim to fixed length
    if mfcc.shape[1] < ICKAN_MAX_LENGTH:
        pad_width = ICKAN_MAX_LENGTH - mfcc.shape[1]
        mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)), mode='constant')
    else:
        mfcc = mfcc[:, :ICKAN_MAX_LENGTH]

    # Shape: [1, n_mels, max_length] – add batch dim → [1, 1, n_mels, max_length]
    tensor = torch.from_numpy(mfcc.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    return tensor


# The ICKAN model was trained on clips whose MFCC has ICKAN_MAX_LENGTH=431 frames.
# Each frame spans HOP_LENGTH/SR = 512/22050 ≈ 23.2 ms, so the full clip is
# 431 × 23.2 ms ≈ 10 seconds.  Using a shorter window leaves most of the tensor
# zero-padded and causes the model to predict the same class on every window.
_ICKAN_TRAINED_WINDOW_SEC: float = round(ICKAN_MAX_LENGTH * ICKAN_HOP_LENGTH / ICKAN_SAMPLE_RATE, 1)  # ≈ 10.0 s


def classify_instruments_ickan(
    audio_path: str,
    checkpoint_path: str,
    ickan_root: str,
    window_sec: float = _ICKAN_TRAINED_WINDOW_SEC,
    hop_sec: float = _ICKAN_TRAINED_WINDOW_SEC / 2,
    confidence_threshold: float = 0.2,
) -> dict:
    """Classify active instruments across an audio file using the trained ICKAN model.

    The audio is divided into overlapping windows.  For each window, ICKAN
    predicts the most-likely instrument.  Windows are then merged into
    continuous activity intervals per instrument.

    Args:
        audio_path:           Path to the input audio file (mp3, wav, etc.)
        checkpoint_path:      Path to the ICKAN checkpoint (``.pth``).
        window_sec:           Duration (seconds) of each analysis window.
        hop_sec:              Step between consecutive windows.
        confidence_threshold: Minimum softmax probability to accept a prediction.

    Returns:
        Activity dict compatible with ``generate_video_with_activity``, e.g. ::

            {
                "Violin": [{"start": 0.0, "end": 2.5}, ...],
                "Piano":  [{"start": 1.0, "end": 4.0}],
                ...
            }
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[ICKAN] Using device: {device}')

    print(f'[ICKAN] Loading model from: {checkpoint_path}')
    model = load_ickan_model(checkpoint_path, device, ickan_root)

    print(f'[ICKAN] Loading audio: {audio_path}')
    waveform, sr = librosa.load(audio_path, sr=ICKAN_SAMPLE_RATE)
    total_duration = len(waveform) / sr
    print(f'[ICKAN] Audio duration: {total_duration:.2f}s  |  SR: {sr}')

    window_samples = int(window_sec * sr)
    hop_samples    = int(hop_sec   * sr)

    # ---- Sliding-window inference ----------------------------------------
    # predictions: list of (start_sec, end_sec, class_name, confidence)
    predictions = []

    starts = range(0, len(waveform) - window_samples + 1, hop_samples)
    print(f'[ICKAN] Running inference over {len(list(starts))} windows '
          f'(window={window_sec}s, hop={hop_sec}s)…')

    with torch.no_grad():
        for start_sample in tqdm.tqdm(starts, desc='ICKAN classify'):
            end_sample  = start_sample + window_samples
            segment     = waveform[start_sample:end_sample]

            mfcc_tensor = _audio_to_mfcc_tensor(segment, sr).to(device)
            log_probs   = model(mfcc_tensor)          # [1, num_classes] — log-softmax output
            probs       = torch.exp(log_probs)[0]     # exp(log_softmax) = true probabilities

            top_prob, top_idx = probs.max(0)
            confidence = top_prob.item()
            if confidence >= confidence_threshold:
                class_name = ICKAN_CLASS_NAMES[top_idx.item()]
                start_sec  = start_sample / sr
                end_sec    = end_sample   / sr
                predictions.append((start_sec, end_sec, class_name, confidence))

    # ---- Merge consecutive windows into intervals -------------------------
    # Build per-instrument list of (start, end) pairs and merge overlapping ones.
    raw_intervals: dict[str, list] = {name: [] for name in ICKAN_CLASS_NAMES}
    for start_sec, end_sec, inst, _ in predictions:
        raw_intervals[inst].append((start_sec, end_sec))

    def merge_intervals(intervals, gap_tolerance):
        """Merge overlapping / near-adjacent intervals.

        gap_tolerance: two intervals separated by <= this many seconds are
        merged.  Set to hop_sec so that consecutive detections always join.
        """
        if not intervals:
            return []
        sorted_ivs = sorted(intervals, key=lambda x: x[0])
        merged = [list(sorted_ivs[0])]
        for s, e in sorted_ivs[1:]:
            if s <= merged[-1][1] + gap_tolerance:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        return [{'start': round(s, 3), 'end': round(e, 3)} for s, e in merged]

    activity_data = {}
    for inst, intervals in raw_intervals.items():
        merged = merge_intervals(intervals, gap_tolerance=hop_sec)
        if merged:
            activity_data[inst] = merged

    print(f'[ICKAN] Detected instruments: {list(activity_data.keys())}')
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
    ickan_root: str,
    ickan_checkpoint: str,
    activity_path: str = None,
    window_sec: float = _ICKAN_TRAINED_WINDOW_SEC,
    hop_sec: float = _ICKAN_TRAINED_WINDOW_SEC / 2,
    confidence_threshold: float = 0.2,
):
    """Generate a conductor-motion video with instrument-activity overlay.

    Activity data can be supplied either as a pre-computed JSON file
    (``activity_path``) **or** inferred automatically by the ICKAN model
    (``ickan_checkpoint``).  If both are provided, the pre-computed JSON takes
    precedence.

    Args:
        model_path:            Path to the VirtualConductor Generator checkpoint.
        audio_path:            Path to the input audio file.
        output_dir:            Directory where output files are written.
        ickan_root:            Path to the ICKAN repo root (folder containing
                               ``models/conv_and_kan.py``).
        ickan_checkpoint:      Path to the trained ICKAN ``.pth`` checkpoint.
        activity_path:         (Optional) Pre-computed activity JSON.  When
                               supplied, ICKAN inference is skipped.
        window_sec:            ICKAN sliding-window duration in seconds.
        hop_sec:               ICKAN sliding-window hop in seconds.
        confidence_threshold:  Minimum softmax confidence to accept a prediction.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # ---- Step 1: obtain activity data -------------------------------------
    if activity_path is not None and os.path.isfile(activity_path):
        print(f'Loading activity data from {activity_path}…')
        with open(activity_path, 'r') as f:
            activity_data = json.load(f)
    else:
        print('No pre-computed activity JSON found – running ICKAN inference…')
        activity_data = classify_instruments_ickan(
            audio_path=audio_path,
            checkpoint_path=ickan_checkpoint,
            ickan_root=ickan_root,
            window_sec=window_sec,
            hop_sec=hop_sec,
            confidence_threshold=confidence_threshold,
        )
        # Save so it can be reused / inspected later
        inferred_path = os.path.join(output_dir, 'activity_ickan.json')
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
        description='Generate a conductor-motion video with ICKAN instrument-activity overlay.'
    )

    # --- required paths ---
    parser.add_argument(
        '--ickan-root', required=True,
        help='Absolute path to the ICKAN repo root '
             '(the folder that contains models/conv_and_kan.py). '
             'Example: /home/user/ICKAN/ICKAN'
    )
    parser.add_argument(
        '--ickan-checkpoint', required=True,
        help='Path to the trained ICKAN .pth checkpoint file. '
             'Example: /home/user/ICKAN/ICKAN/checkpoint/ICKAN_mfcc/checkpoint_epoch_10.pth'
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
             'When supplied, ICKAN inference is skipped.'
    )

    # --- ICKAN inference tuning ---
    parser.add_argument(
        '--window-sec', type=float, default=_ICKAN_TRAINED_WINDOW_SEC,
        help=f'Analysis window in seconds. Must match training clip duration '
             f'(~{_ICKAN_TRAINED_WINDOW_SEC}s). Shorter windows are heavily zero-padded '
             f'and degrade accuracy. Default: {_ICKAN_TRAINED_WINDOW_SEC}'
    )
    parser.add_argument(
        '--hop-sec', type=float, default=_ICKAN_TRAINED_WINDOW_SEC / 2,
        help=f'Step between windows in seconds. Default: {_ICKAN_TRAINED_WINDOW_SEC / 2}'
    )
    parser.add_argument(
        '--confidence', type=float, default=0.2, dest='confidence_threshold',
        help='Min probability to accept a prediction (0–1). Default: 0.2'
    )

    args = parser.parse_args()

    generate_video_with_activity(
        model_path=args.model_path,
        audio_path=args.audio_path,
        output_dir=args.output_dir,
        ickan_root=args.ickan_root,
        ickan_checkpoint=args.ickan_checkpoint,
        activity_path=args.activity_path,
        window_sec=args.window_sec,
        hop_sec=args.hop_sec,
        confidence_threshold=args.confidence_threshold,
    )
