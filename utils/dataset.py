import os
import inspect
import shutil
import subprocess
import wave
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import tqdm
import numpy as np
from torch.utils.data import Dataset
import tempfile


class ConductorMotionDataset(Dataset):
    def __init__(self, sample_length, split, limit=None, root_dir='Dataset', include_names=None):

        self.dataset_dir = os.path.join(root_dir, split)
        self.sample_length = sample_length
        self.limit = limit
        self.sample_idx = []
        self.dataset = dict()

        all_entries = sorted(
            entry for entry in os.listdir(self.dataset_dir)
            if os.path.isdir(os.path.join(self.dataset_dir, entry))
        )
        if include_names is not None:
            include_names = {str(name) for name in include_names}
            missing = include_names.difference(all_entries)
            if missing:
                print(f"Warning: Missing folders in {self.dataset_dir}: {sorted(missing)}")
            self.name_list = [name for name in all_entries if name in include_names]
        else:
            self.name_list = all_entries

        accumlated_length = 0
        if not self.name_list:
            print(f"Warning: No samples found in {self.dataset_dir} after applying filters.")

        pbar = tqdm.tqdm(range(len(self.name_list))) if self.name_list else None
        index_iter = pbar if pbar is not None else range(len(self.name_list))
        for i in index_iter:
            name = self.name_list[i]
            motion = np.load(os.path.join(self.dataset_dir, name, 'motion.npy'))
            mel = np.load(os.path.join(self.dataset_dir, name, 'mel.npy'))

            sample_num = int(motion.shape[0] / 30 / self.sample_length)
            if pbar is not None:
                pbar.set_description(f'Loading dataset: '
                                     f'{i + 1}/{len(self.name_list)} folder, '
                                     f'sample length: {int(motion.shape[0] / 30)} seconds, '
                                     f'split to {sample_num} samples')

            self.dataset[name] = {'motion': motion.astype(np.float32), 'mel': mel.astype(np.float32)}
            for j in range(sample_num):
                self.sample_idx.append([i, j * self.sample_length, (j + 1) * self.sample_length])

            accumlated_length += motion.shape[0] / 30
            if self.limit and accumlated_length / 3600 > self.limit:
                break

        print(f'Dataset initialized from {os.path.join(root_dir, split)}\n'
              f'\tdataset length:\t{round(len(self) * sample_length / 3600, 2)} hours\n'
              f'\tnum samples:\t{len(self)}\n'
              f'\tsample_length:\t{sample_length} seconds\n')

    def __len__(self):
        return len(self.sample_idx)

    def __getitem__(self, index):
        idx, start, end = self.sample_idx[index]
        name = self.name_list[idx]
        mel = self.dataset[name]['mel']
        motion = self.dataset[name]['motion']

        return mel[start * 90:end * 90, :], motion[start * 30:end * 30, :]


# ---------- NEW: simple 2D skeleton player ----------
def _maybe_reconstruct_audio(mel_segment, target_sr=22050, hop_length=256,
                             mel_fps=90, griffin_iters=128):
    """Approximate waveform reconstruction from the dataset's normalised Mel segment."""
    try:
        import librosa
    except ImportError:
        print("librosa is required for Mel-to-audio reconstruction. Install librosa to enable audio playback.")
        return None, None, "missing_librosa"

    # Dataset stores Mel frames as (time, 128) with flipped frequency axis and range [0, 1].
    mel_norm = np.flip(mel_segment.T.astype(np.float32, copy=False), axis=0)
    mel_db = mel_norm * 80.0 - 80.0
    mel_power = librosa.db_to_power(mel_db, ref=1.0)

    reconstructed = librosa.feature.inverse.mel_to_audio(
        mel_power,
        sr=target_sr,
        n_fft=hop_length * 8,
        hop_length=hop_length,
        n_iter=griffin_iters
    )

    expected_len = int(round(mel_segment.shape[0] / mel_fps * target_sr))
    if expected_len > 0:
        reconstructed = librosa.util.fix_length(reconstructed, size=expected_len)

    max_val = np.max(np.abs(reconstructed))
    if max_val > 0:
        reconstructed = reconstructed / max_val * 0.95
    return reconstructed.astype(np.float32), target_sr, "reconstructed_from_mel"


def _load_audio_clip(sample_dir, mel_segment, start_sec, end_sec,
                     target_sr=22050, hop_length=256, mel_fps=90, griffin_iters=128):
    """Load an audio snippet if an audio file exists; otherwise fall back to Mel reconstruction."""
    audio_candidates = (
        "audio.wav",
        "audio.mp3",
        "music.wav",
        "music.mp3",
        "track.wav",
        "track.mp3",
    )
    for name in audio_candidates:
        path = os.path.join(sample_dir, name)
        if os.path.exists(path):
            try:
                import librosa
            except ImportError:
                print("librosa is required for audio loading. Install librosa to enable audio playback.")
                return None, None, "missing_librosa"

            duration = max(end_sec - start_sec, 1e-3)
            waveform, sr = librosa.load(path, sr=None, offset=start_sec, duration=duration)
            return waveform.astype(np.float32), sr, path

    return _maybe_reconstruct_audio(
        mel_segment,
        target_sr=target_sr,
        hop_length=hop_length,
        mel_fps=mel_fps,
        griffin_iters=griffin_iters
    )


def _start_audio_playback(waveform, sample_rate):
    """Try to play audio using sounddevice or simpleaudio and return a stop callback."""
    if waveform is None or waveform.size == 0:
        return None

    waveform = np.asarray(waveform, dtype=np.float32).flatten()
    max_val = np.max(np.abs(waveform))
    if max_val < 1e-6:
        print("Audio waveform is near silent; skipping playback.")
        return None
    waveform = waveform / max_val * 0.95

    try:
        import sounddevice as sd

        sd.play(waveform, sample_rate, blocking=False)
        return sd.stop
    except Exception:
        pass

    try:
        import simpleaudio as sa
    except ImportError:
        print("Audio playback skipped (install sounddevice or simpleaudio for audio).")
        return None

    int_wave = np.int16(waveform * 32767)
    play_obj = sa.play_buffer(int_wave.tobytes(), 1, 2, sample_rate)
    return play_obj.stop


def _match_audio_length(audio_waveform, sample_rate, duration_sec):
    """Return a 1D float32 waveform trimmed/padded to match duration_sec."""
    if audio_waveform is None or sample_rate is None:
        return audio_waveform
    arr = np.asarray(audio_waveform, dtype=np.float32).flatten()
    if duration_sec is None or duration_sec <= 0:
        return arr

    expected_samples = max(int(round(duration_sec * sample_rate)), 1)
    current_samples = arr.shape[0]
    if current_samples > expected_samples:
        return arr[:expected_samples]
    if current_samples < expected_samples:
        pad = np.zeros(expected_samples - current_samples, dtype=arr.dtype)
        return np.concatenate([arr, pad])
    return arr


def _write_temp_wav(audio_waveform, sample_rate):
    """Write audio to a temporary WAV file and return its path."""
    arr = np.asarray(audio_waveform, dtype=np.float32).flatten()
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        try:
            import soundfile as sf
            sf.write(path, arr, sample_rate, subtype='FLOAT')
            return path
        except Exception:
            int_wave = np.int16(np.clip(arr, -1.0, 1.0) * 32767)
            with wave.open(path, 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(int_wave.tobytes())
            return path
    except Exception:
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass
        raise


def _mux_with_ffmpeg(video_path, audio_waveform, sample_rate, duration_sec):
    """Try to mux audio using ffmpeg without re-encoding the video stream."""
    ffmpeg_bin = 'ffmpeg'
    if shutil.which(ffmpeg_bin) is None:
        return False

    temp_audio = None
    temp_video = video_path + ".ffmpeg_tmp.mp4"
    arr = _match_audio_length(audio_waveform, sample_rate, duration_sec)
    if arr is None or arr.size == 0:
        return False
    temp_audio = _write_temp_wav(arr, sample_rate)
    cmd = [
        ffmpeg_bin,
        '-y',
        '-i', video_path,
        '-i', temp_audio,
        '-c:v', 'copy',
        '-c:a', 'aac',
        '-ar', str(sample_rate),
        '-ac', '1',
        '-shortest',
        temp_video
    ]

    try:
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        os.replace(temp_video, video_path)
        return True
    except subprocess.CalledProcessError as exc:
        if os.path.exists(temp_video):
            try:
                os.remove(temp_video)
            except OSError:
                pass
        error_msg = exc.stderr.decode('utf-8', errors='ignore')
        print(f"FFmpeg audio mux failed ({error_msg.strip() or exc}). Falling back to moviepy.")
        return False
    except FileNotFoundError:
        return False
    finally:
        if temp_audio and os.path.exists(temp_audio):
            try:
                os.remove(temp_audio)
            except OSError:
                pass


def _align_audio_to_motion(audio_waveform, sample_rate, num_frames, motion_fps):
    """Trim or pad audio to match the motion duration."""
    if audio_waveform is None or sample_rate is None or num_frames is None or motion_fps is None:
        return audio_waveform
    duration_sec = num_frames / float(motion_fps)
    return _match_audio_length(audio_waveform, sample_rate, duration_sec)


def _mux_audio_into_video(video_path, audio_waveform, sample_rate, num_frames=None, motion_fps=None):
    """Attach an audio waveform to a saved video using moviepy."""
    if audio_waveform is None or sample_rate is None:
        return
    if not os.path.exists(video_path):
        return
    lower = video_path.lower()
    if not lower.endswith(('.mp4', '.mov', '.mkv', '.m4v')):
        return

    # Prepare audio to mirror the preview exactly.
    target_duration = None
    if num_frames is not None and motion_fps:
        target_duration = num_frames / float(motion_fps)
    audio_arr = _match_audio_length(audio_waveform, sample_rate, target_duration)
    if audio_arr is None:
        return
    audio_arr = np.asarray(audio_arr, dtype=np.float32).flatten()
    max_val = np.max(np.abs(audio_arr))
    if max_val < 1e-7:
        print("Audio waveform is near silent; skipping audio mux for saved video.")
        return
    if max_val > 1.0:
        audio_arr = audio_arr / max_val

    if _mux_with_ffmpeg(video_path, audio_arr, sample_rate, target_duration):
        print(f"Embedded audio track into {video_path}")
        return

    try:
        from moviepy import VideoFileClip, AudioArrayClip  # moviepy>=2.1 preferred API
    except (ImportError, AttributeError):
        try:
            from moviepy.editor import VideoFileClip, AudioArrayClip  # fallback for older releases
        except ImportError:
            print("moviepy is required to embed audio in saved videos. Install moviepy to enable --save_motion audio.")
            return

    temp_video = video_path + ".tmp.mp4"
    temp_audio_file = None
    video_clip = None
    audio_clip = None
    clip_to_write = None
    try:
        video_clip = VideoFileClip(video_path)
        clip_duration = getattr(video_clip, "duration", None)
        if clip_duration is not None:
            audio_arr = _match_audio_length(audio_arr, sample_rate, clip_duration)

        audio_2d = audio_arr[:, None]  # mono

        audio_clip = AudioArrayClip(audio_2d, fps=sample_rate)
        if hasattr(video_clip, "set_audio"):
            clip_to_write = video_clip.set_audio(audio_clip)
        else:
            # Older MoviePy versions expose `.audio` attribute instead of `.set_audio`.
            video_clip.audio = audio_clip
            clip_to_write = video_clip
        with tempfile.NamedTemporaryFile(delete=False, suffix=".m4a") as tmp_audio:
            temp_audio_file = tmp_audio.name
        write_sig = inspect.signature(clip_to_write.write_videofile)
        accepted_params = set(write_sig.parameters.keys())
        write_kwargs = {}
        if 'codec' in accepted_params:
            write_kwargs['codec'] = 'libx264'
        if 'audio_codec' in accepted_params:
            write_kwargs['audio_codec'] = 'aac'
        if temp_audio_file and 'temp_audiofile' in accepted_params:
            write_kwargs['temp_audiofile'] = temp_audio_file
            if 'remove_temp' in accepted_params:
                write_kwargs['remove_temp'] = True
        if 'audio_fps' in accepted_params:
            write_kwargs['audio_fps'] = sample_rate
        video_fps = None
        if hasattr(video_clip, "fps"):
            video_fps = video_clip.fps
        if video_fps is None and hasattr(video_clip, "reader") and hasattr(video_clip.reader, "fps"):
            video_fps = video_clip.reader.fps
        if video_fps is None and motion_fps:
            video_fps = motion_fps
        if 'fps' in accepted_params and video_fps is not None:
            write_kwargs['fps'] = video_fps
        if 'verbose' in accepted_params:
            write_kwargs['verbose'] = False
        if 'logger' in accepted_params:
            write_kwargs['logger'] = None
        clip_to_write.write_videofile(
            temp_video,
            **write_kwargs
        )
        os.replace(temp_video, video_path)
        print(f"Embedded audio track into {video_path} (moviepy fallback)")
    except Exception as e:
        print(f"Failed to embed audio into {video_path} ({e}). The saved video will remain muted.")
        if os.path.exists(temp_video):
            try:
                os.remove(temp_video)
            except OSError:
                pass
    finally:
        unique_clips = []
        for clip in (clip_to_write, video_clip, audio_clip):
            if clip is None:
                continue
            if any(clip is existing for existing in unique_clips):
                continue
            unique_clips.append(clip)
        for clip in unique_clips:
            if hasattr(clip, 'close'):
                try:
                    clip.close()
                except Exception:
                    pass
        if temp_audio_file and os.path.exists(temp_audio_file):
            try:
                os.remove(temp_audio_file)
            except OSError:
                pass


def render_motion(motion, title="", fps=30, save_path=None, show_axes=False,
                  audio_waveform=None, audio_sample_rate=None, autoplay_audio=False):
    """
    Render an animated 2D skeleton, optionally playing an accompanying audio waveform.

    motion: (T, 13, 2) with coords in [0,1] (dataset normalized).
    audio_waveform: (N,) float waveform in [-1, 1].
    """

    edges = [
        (0, 1), (0, 2), (1, 3), (2, 4),
        (5, 6),
        (5, 7), (7, 9),
        (6, 8), (8, 10),
        (5, 11), (6, 12),
        (11, 12)
    ]

    T = motion.shape[0]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_title(title or "Conductor Motion (2D keypoints)")

    if audio_waveform is not None and audio_sample_rate:
        audio_waveform = _align_audio_to_motion(audio_waveform, audio_sample_rate, T, fps)

    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(1.05, -0.05)
    if not show_axes:
        ax.set_xticks([])
        ax.set_yticks([])

    scat = ax.scatter(motion[0, :, 0], motion[0, :, 1], s=25)
    lines = [ax.plot(
        [motion[0, a, 0], motion[0, b, 0]],
        [motion[0, a, 1], motion[0, b, 1]],
        linewidth=2
    )[0] for (a, b) in edges]

    def update(frame_idx):
        pts = motion[frame_idx]
        scat.set_offsets(pts)
        for ln, (a, b) in zip(lines, edges):
            ln.set_data([pts[a, 0], pts[b, 0]], [pts[a, 1], pts[b, 1]])
        return [scat, *lines]

    ani = animation.FuncAnimation(
        fig, update, frames=T, interval=1000 / fps, blit=True
    )

    if save_path is not None:
        try:
            ani.save(save_path, fps=fps, dpi=150)
            print(f"Saved motion video to: {save_path}")
            _mux_audio_into_video(save_path, audio_waveform, audio_sample_rate, num_frames=T, motion_fps=fps)
        except Exception as e:
            print(f"Could not save video ({e}). Showing animation instead.")

    stop_audio = None
    if autoplay_audio and audio_waveform is not None and audio_sample_rate:
        stop_audio = _start_audio_playback(audio_waveform, audio_sample_rate)
        if stop_audio:
            def on_close(_):
                stop_audio()
            fig.canvas.mpl_connect('close_event', on_close)

    plt.show()

    if stop_audio:
        stop_audio()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir', required=True)
    parser.add_argument('--save_motion', action='store_true',
                        help='If set, save each motion clip to MP4 next to the sample plots.')
    parser.add_argument('--play_audio', action='store_true',
                        help='Play the audio snippet while displaying the animated skeleton.')
    parser.add_argument('--reconstruct_sr', type=int, default=22050,
                        help='Sample rate used when reconstructing audio from Mel if no raw audio file is found.')
    parser.add_argument('--mel_hop_length', type=int, default=256,
                        help='Hop length assumed when reconstructing audio from Mel.')
    parser.add_argument('--mel_fps', type=float, default=90.0,
                        help='Mel frame rate used in the dataset (default 90 fps).')
    parser.add_argument('--reconstruct_iters', type=int, default=128,
                        help='Number of Griffin-Lim iterations when reconstructing audio from Mel.')
    parser.add_argument('--test_folder_idx', type=int, nargs='+', default=None,
                        help='1-based indices of folders inside the test split to visualise.')
    parser.add_argument('--test_folder_name', type=str, nargs='+', default=None,
                        help='Folder names inside the test split to visualise.')
    args = parser.parse_args()

    splits = ['test', 'val', 'train']

    selected_test_names = None
    if args.test_folder_idx or args.test_folder_name:
        test_root = os.path.join(args.dataset_dir, 'test')
        if not os.path.isdir(test_root):
            raise FileNotFoundError(f"Test directory not found at {test_root}")

        available_test_dirs = sorted(
            entry for entry in os.listdir(test_root)
            if os.path.isdir(os.path.join(test_root, entry))
        )
        selected_test_names = set()

        if args.test_folder_idx:
            if not available_test_dirs:
                raise ValueError("No folders available under the test split to index.")
            for idx in args.test_folder_idx:
                if idx < 1 or idx > len(available_test_dirs):
                    raise ValueError(f"Requested test folder index {idx} is out of range (1-{len(available_test_dirs)}).")
                selected_test_names.add(available_test_dirs[idx - 1])

        missing_named = []
        if args.test_folder_name:
            for name in args.test_folder_name:
                if name in available_test_dirs:
                    selected_test_names.add(name)
                else:
                    missing_named.append(name)

        if missing_named:
            print(f"Warning: Requested test folders not found: {missing_named}")

        if selected_test_names:
            print(f"Visualising only test folders: {sorted(selected_test_names)}")
        else:
            print("Warning: No matching test folders found; visualising full dataset instead.")
            selected_test_names = None

    for split in splits:
        if selected_test_names and split != 'test':
            continue

        include_names = selected_test_names if split == 'test' else None

        dataset = ConductorMotionDataset(
            sample_length=60,
            split=split,
            limit=None,
            root_dir=args.dataset_dir,
            include_names=include_names
        )

        if len(dataset) == 0:
            print(f"No samples available to visualise in split '{split}'.")
            continue

        for i in range(len(dataset)):
            mel, motion = dataset[i]
            folder_idx, start_sec, end_sec = dataset.sample_idx[i]
            sample_name = dataset.name_list[folder_idx]
            sample_dir = os.path.join(args.dataset_dir, split, sample_name)
            sample_info = f'{args.dataset_dir}/{split}/{sample_name} (segment {start_sec}-{end_sec}s)'

            # ----- existing plots -----
            plt.figure(figsize=(12, 6))
            plt.subplot(211)
            plt.imshow(mel.T, aspect='auto', cmap='plasma')
            plt.colorbar()
            plt.title(f'Mel spectrogram (mel.npy) shape={mel.shape}')

            plt.subplot(212)
            plt.imshow(np.resize(motion, (1800, 26)).T, aspect='auto', cmap='plasma')
            plt.colorbar()
            plt.title(f'Conductor Motion (motion.npy) shape={motion.shape}')

            plt.subplots_adjust(hspace=0.3, top=0.85)
            plt.suptitle(sample_info)
            plt.show()

            kept_names = ['nose', 'left eye', 'right eye', 'left ear', 'right ear', 'left shoulder', 'right shoulder',
                          'left elbow', 'right elbow', 'left wrist', 'right wrist', 'left hip', 'right hip']
            coordinate = ['x axis', 'y axis']
            plt.figure(figsize=(12, 6))
            for kept in range(13):
                for xy in range(2):
                    plt.subplot(13, 2, kept * 2 + xy + 1)
                    plt.plot(motion[:, kept, xy], linewidth=0.5, label=kept_names[kept] + ' - ' + coordinate[xy])
                    plt.legend(loc='upper right', fontsize=8)
                    plt.ylim(0, 1)
                    plt.xticks([])
                    plt.yticks([])
            plt.subplots_adjust(wspace=0, hspace=0, top=0.9, bottom=0.05)
            plt.suptitle(sample_info)
            plt.show()

            # Compute derivatives
            velocity = np.diff(motion, axis=0)
            acceleration = np.diff(velocity, axis=0)
            jerk = np.diff(acceleration, axis=0)

            # Velocity plot
            plt.figure(figsize=(12, 6))
            for kept in range(13):
                for xy in range(2):
                    plt.subplot(13, 2, kept * 2 + xy + 1)
                    plt.plot(velocity[:, kept, xy], linewidth=0.5, label=kept_names[kept] + ' - ' + coordinate[xy])
                    plt.legend(loc='upper right', fontsize=8)
                    plt.xticks([])
                    plt.yticks([])
            plt.subplots_adjust(wspace=0, hspace=0, top=0.9, bottom=0.05)
            plt.suptitle(f"{sample_info} - Velocity")
            plt.show()

            # Acceleration plot
            plt.figure(figsize=(12, 6))
            for kept in range(13):
                for xy in range(2):
                    plt.subplot(13, 2, kept * 2 + xy + 1)
                    plt.plot(acceleration[:, kept, xy], linewidth=0.5, label=kept_names[kept] + ' - ' + coordinate[xy])
                    plt.legend(loc='upper right', fontsize=8)
                    plt.xticks([])
                    plt.yticks([])
            plt.subplots_adjust(wspace=0, hspace=0, top=0.9, bottom=0.05)
            plt.suptitle(f"{sample_info} - Acceleration")
            plt.show()

            # Jerk plot
            plt.figure(figsize=(12, 6))
            for kept in range(13):
                for xy in range(2):
                    plt.subplot(13, 2, kept * 2 + xy + 1)
                    plt.plot(jerk[:, kept, xy], linewidth=0.5, label=kept_names[kept] + ' - ' + coordinate[xy])
                    plt.legend(loc='upper right', fontsize=8)
                    plt.xticks([])
                    plt.yticks([])
            plt.subplots_adjust(wspace=0, hspace=0, top=0.9, bottom=0.05)
            plt.suptitle(f"{sample_info} - Jerk")
            plt.show()

            # ----- NEW: animated 2D skeleton viewer (and optional saver) -----
            vid_path = None
            if args.save_motion:
                vid_path = os.path.join(args.dataset_dir, split, f"{i:05d}_motion.mp4")

            audio_wave = audio_sr = None
            if args.play_audio or args.save_motion:
                audio_wave, audio_sr, audio_source = _load_audio_clip(
                    sample_dir,
                    mel,
                    start_sec,
                    end_sec,
                    target_sr=args.reconstruct_sr,
                    hop_length=args.mel_hop_length,
                    mel_fps=args.mel_fps,
                    griffin_iters=args.reconstruct_iters
                )
                if audio_wave is None:
                    print(f"Audio unavailable for {sample_info} (source: {audio_source}).")
                else:
                    print(f"Audio source for {sample_info}: {audio_source}")

            render_motion(
                motion,
                title=f"{split} sample #{i} - 2D Skeleton (30 fps)",
                fps=30,
                save_path=vid_path,
                show_axes=False,
                audio_waveform=audio_wave,
                audio_sample_rate=audio_sr,
                autoplay_audio=args.play_audio
            )
