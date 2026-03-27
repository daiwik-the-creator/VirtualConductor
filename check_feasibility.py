import os
import sys
import time
import numpy as np
import torch
from moviepy.editor import VideoFileClip, AudioFileClip

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.Generator import Generator
from ProspectiveCup.utils.music_utils import extract_mel_feature
from ProspectiveCup.utils.motion_utils import vis_motion

def check_feasibility(model_path, audio_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    print('Loading model...')
    G = Generator().cuda()
    G.load_state_dict(torch.load(model_path))
    G.eval()
    
    name = os.path.basename(audio_path)
    print(f'Extracting Mel spectrogram for {name}')
    feature = extract_mel_feature(audio_path)
    mel = torch.FloatTensor(feature).unsqueeze(0)
    
    print('Generating baseline motion...')
    music_sr = 90
    motion_fps = 30
    motion_len = int(mel.size(1) / (music_sr / motion_fps)) + 1
    motion = np.zeros([motion_len, 13, 2])
    
    global_limit = 60 # minutes
    for split in range(min(global_limit, int(mel.size(1) / 60 / music_sr) + 1)):
        start_idx = split * 60 * music_sr
        end_idx = (split + 1) * 60 * music_sr
        if end_idx <= mel.shape[1]:
            mel_step = mel[:, start_idx:end_idx, :]
        else:
            final_end = mel.shape[1] - mel.shape[1] % music_sr
            mel_step = mel[:, start_idx:final_end, :]
            if final_end - start_idx < 5 * music_sr:
                continue
                
        mel_step = mel_step.cuda()
        noise = torch.randn([1, int(mel_step.size(1) / music_sr), 8]).cuda()
        with torch.no_grad():
            fake_step = G(mel_step, noise).cpu().numpy()[0]
        
        motion_start = split * 60 * motion_fps
        motion[motion_start:motion_start + fake_step.shape[0], :, :] = fake_step
        
    print('Creating shifted motion...')
    motion_shifted = np.copy(motion)
    
    shift_amount = 0.15 
    arm_keypoints = [7, 8, 9, 10] 
    for kp in arm_keypoints:
        motion_shifted[:, kp, 1] -= shift_amount
        motion_shifted[:, kp, 1] = np.clip(motion_shifted[:, kp, 1], 0, 1)
        
    for kp in [5, 6]:
        motion_shifted[:, kp, 1] -= (shift_amount / 2)
        motion_shifted[:, kp, 1] = np.clip(motion_shifted[:, kp, 1], 0, 1)

    print('Rendering video...')
    saved_video_filename = 'feasibility_check'
    # Ensure save_path ends with a slash so the output is exactly inside output_dir / save_video_filename
    temp_video_path = vis_motion([motion, motion_shifted], save_path=os.path.join(output_dir, ''), name=saved_video_filename)
    
    print('Adding audio track...')
    video = VideoFileClip(temp_video_path)
    audio = AudioFileClip(audio_path)
    video = video.set_audio(audio)
    
    final_path = os.path.join(output_dir, 'feasibility_check_final.mp4')
    video.write_videofile(final_path)
    os.remove(temp_video_path)
    print(f'Finished processing! Video saved to {final_path}')

if __name__ == '__main__':
    model_path = 'checkpoints/M2SGAN/hard/M2SGAN_Generator_last.pt'
    audio_path = 'ProspectiveCup/test/test_samples/Beethoven Symphony 7.mp3'
    output_dir = 'ProspectiveCup/test/result/'
    
    check_feasibility(model_path, audio_path, output_dir)
