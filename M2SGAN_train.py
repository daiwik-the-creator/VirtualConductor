import argparse
import tqdm
import numpy as np
import matplotlib

# matplotlib.use('TkAgg')

import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torch.backends.cudnn

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True

import models.M2SNet
from models.Generator import Generator
from models.Discriminator import Discriminator_1DCNN
from M2SGAN_eval import M2SGAN_Evaluator
from utils.dataset import ConductorMotionDataset
from utils.train_utils import freeze, unfreeze
from utils.loss import calc_gradient_penalty_ST, SyncLoss, rhythm_density_error, strengh_contour_error, \
    FeatureMatchingLoss

torch.manual_seed(19990319)
torch.cuda.manual_seed(19990319)
np.random.seed(19990319)

from scipy.signal import savgol_filter

def compute_per_frame_weights(real_pos, epoch, total_epochs, args):
    """
    Computes per-frame weights based on acceleration energy.
    real_pos: [B, T, J, C]
    """
    B, T, J, C = real_pos.shape
    
    # 1. Smoothing
    # real_pos is [B, T, J, C]. We want to smooth along T (dim 1).
    # usage: savgol_filter(x, window_length, polyorder, axis)
    # We'll use window=9, polyorder=3.
    # We move to CPU/numpy for scipy, then back to torch.
    
    real_pos_np = real_pos.detach().cpu().numpy()
    
    # Pad by replicating edge frames to handle boundaries better if needed, 
    # but savgol_filter handles edges (default is 'interp', or we can specify 'nearest').
    # User suggested: "Edge handling: pad by replicating edge frames (or let your smoother handle edges)."
    # simpliest is let savgol handle it with mode='nearest' or default 'interp'.
    # We will use mode='nearest' to be safe and simple equivalent to replicating edges.
    
    smoothed_pos = savgol_filter(real_pos_np, window_length=9, polyorder=3, axis=1, mode='nearest')
    smoothed_pos = torch.from_numpy(smoothed_pos).to(real_pos.device).float()
    
    # 2. Compute acceleration
    # dt = 1/30
    dt = 1.0 / 30.0
    
    # Central difference: a(t) = (p(t+1) - 2p(t) + p(t-1)) / dt^2
    # We can use torch slicing
    p_tm1 = smoothed_pos[:, :-2, :, :]  # 0 to T-2
    p_t   = smoothed_pos[:, 1:-1, :, :]  # 1 to T-1
    p_tp1 = smoothed_pos[:, 2:,  :, :]  # 2 to T
    
    acc_interior = (p_tp1 - 2 * p_t + p_tm1) / (dt ** 2)
    
    # Handle edges: replicate a(1) and a(T-2)
    # Indices in acc_interior: 0 corresponds to t=1. 
    # So acc(0) is a(1).
    first_acc = acc_interior[:, 0:1, :, :] 
    last_acc = acc_interior[:, -1:, :, :]
    
    acc = torch.cat([first_acc, acc_interior, last_acc], dim=1)
    
    # 3. Reduce to scalar energy per frame
    # E(b,t) = L2 norm over J and C
    # acc shape: [B, T, J, C]
    acc_flat = acc.view(B, T, -1) # [B, T, J*C]
    E = torch.norm(acc_flat, p=2, dim=2) # [B, T]
    
    # 4. Robust normalization
    # q95 over frames (and batch). 
    # "For each batch ... compute q95"
    q95 = torch.quantile(E, 0.95)
    eps = 1e-8
    q95 = torch.max(q95, torch.tensor(eps).to(E.device))
    
    E_norm = E / q95
    
    # 5. Map to weight
    # w(b,t) = 1 + lambda_up * sigmoid( kappa * (E_norm - tau) )
    # Warm ramp for lambda_up
    
    # Ramp over first 5% of epochs or first 5 epochs. 
    # Let's say 5% of total epochs.
    ramp_end = int(0.05 * total_epochs)
    if ramp_end < 5: ramp_end = 5
    
    if epoch < ramp_end:
        current_lambda = 0.5 * (epoch / float(ramp_end))
    else:
        current_lambda = 0.5
        
    kappa = 10.0
    tau = 0.4
    
    w = 1.0 + current_lambda * torch.sigmoid(kappa * (E_norm - tau))
    
    w_max = 3.0
    w = torch.clamp(w, max=w_max)
    
    return w, E_norm, q95, current_lambda



def train(args):
    training_set = ConductorMotionDataset(sample_length=args.sample_length,
                                          split=args.training_set,
                                          limit=args.training_set_limit,
                                          root_dir=args.dataset_dir)
    train_loader = DataLoader(dataset=training_set, batch_size=args.batch_size, shuffle=True, pin_memory=True)

    M2SNet = models.M2SNet.M2SNet().cuda()
    M2SNet.load_state_dict(torch.load(args.M2SNet))
    M2SNet.eval()
    perceptual_loss = SyncLoss(M2SNet.motion_encoder)

    MSE = nn.MSELoss()

    G = Generator().cuda()
    if args.transfer_music_encoder:
        G.music_encoder.load_state_dict(M2SNet.music_encoder.state_dict())
    if not args.train_music_encoder:
        freeze(G.music_encoder)
    optimizer_G = torch.optim.RMSprop(G.parameters(), lr=args.lr)

    D = Discriminator_1DCNN().cuda()

    optimizer_D = torch.optim.RMSprop(D.parameters(), lr=args.lr)
    writer = SummaryWriter(comment='_M2SGAN_[{}]'.format(args.mode))
    evaluator = M2SGAN_Evaluator(args)

    total_step = 0

    SD_real_all = []
    for epoch in range(args.epoch_num):
        pbar = tqdm.tqdm(enumerate(train_loader), total=train_loader.__len__())
        for step, (music, real_motion) in pbar:
            if real_motion.shape[0] != args.batch_size:
                continue
            music = music.type(torch.FloatTensor).cuda()
            real_motion = real_motion.type(torch.FloatTensor).cuda()
            optimizer_G.zero_grad()

            noise = torch.randn([args.batch_size, args.sample_length, 8]).cuda()
            fake_motion = G(music, noise)

            # ------------------------ #
            #    train Discriminator   #
            # ------------------------ #
            for critic_i in range(args.CRITIC_ITERS):
                optimizer_D.zero_grad()
                real_output_D = D(real_motion)
                fake_output_D = D(fake_motion.detach())

                Loss_D_real = -torch.mean(real_output_D)
                Loss_D_fake = torch.mean(fake_output_D)

                gradient_penalty_Dr = calc_gradient_penalty_ST(D, real_motion.data, fake_motion.data,
                                                               term=['real_fake'])
                Loss_D = Loss_D_real + Loss_D_fake + args.w_gp * gradient_penalty_Dr
                Loss_D.backward()
                optimizer_D.step()

            # ----------------------- #
            #     train Generator     #
            # ----------------------- #
            optimizer_G.zero_grad()
            mse_loss = MSE(fake_motion, real_motion)
            Loss_adv = -torch.mean(D(fake_motion))
            
            # --- Weighted Sync Loss ---
            # 1. Compute Weights
            w, E_norm, q95, current_lambda = compute_per_frame_weights(real_motion, epoch, args.epoch_num, args)
            
            # 2. Extract Features
            # perceptual_loss.motion_encoder is the M2SNet.motion_encoder (MotionEncoder_STGCN)
            # We use features() to get the list of features.
            # "Emotion encoder returns F_real and F_gen per-frame features: shapes [B, T, F]."
            # Currently SyncLoss uses real_feature[-1] which is the output of the FC/Conv layers.
            # Let's check what features() returns in MotionEncoder.py
            # features() returns a list. The last element is output.transpose(1, 2).
            # The output has shape [B, T, F] (after transpose).
            
            real_features_list = perceptual_loss.motion_encoder.features(real_motion)
            fake_features_list = perceptual_loss.motion_encoder.features(fake_motion)
            
            F_real = real_features_list[-1] # [B, T, F]
            F_gen = fake_features_list[-1]   # [B, T, F]
            
            # 3. Compute D(b,t) = ||F_real - F_gen||^2 (mean or sum over feature dim F)
            # User said: "mean or sum over feature dim, consistent with existing implementation"
            # Existing SyncLoss uses L1Loss. User says "Compute per-frame squared error".
            # Let's use Sum or Mean over feature dim. 
            # If we match MSELoss concept, it is mean.
            # Let's use squared difference, then mean over feature dim.
            
            diff_sq = (F_real - F_gen) ** 2
            D_bt = torch.mean(diff_sq, dim=2) # [B, T]
            
            # 4. Weighted sync loss per sample
            # w has shape [B, T].
            # numerator = sum_t ( w(b,t) * D(b,t) ) (assuming mask is all 1s as we don't have explicit mask passed)
            
            numerator = torch.sum(w * D_bt, dim=1) # [B]
            denom = torch.sum(w, dim=1)            # [B]
            
            eps = 1e-8
            S_w = numerator / torch.max(denom, torch.tensor(eps).to(denom.device)) # [B]
            
            # Final sync loss
            S_w_mean = torch.mean(S_w)
            sync_loss = S_w_mean

            Loss_G = args.w_mse * mse_loss + args.w_adv * Loss_adv + args.w_sync * sync_loss
            Loss_G.backward()
            optimizer_G.step()

            ###############################################
            #                    Logging                  #
            ###############################################
            
            # New Logging
            w_mean = torch.mean(w).item()
            w_p95 = torch.quantile(w, 0.95).item()
            E_norm_50 = torch.quantile(E_norm, 0.50).item()
            E_norm_75 = torch.quantile(E_norm, 0.75).item()
            E_norm_95 = torch.quantile(E_norm, 0.95).item()
            
            writer.add_scalars('M2SGAN_Weights/Mean', {'train': w_mean}, total_step)
            writer.add_scalars('M2SGAN_Weights/P95', {'train': w_p95}, total_step)
            writer.add_scalars('M2SGAN_Energy/Norm_P50', {'train': E_norm_50}, total_step)
            writer.add_scalars('M2SGAN_Energy/Norm_P75', {'train': E_norm_75}, total_step)
            writer.add_scalars('M2SGAN_Energy/Norm_P95', {'train': E_norm_95}, total_step)
            writer.add_scalars('M2SGAN_Consistency/Weighted Sync Loss', {'train': sync_loss.item()}, total_step)
            writer.add_scalars('M2SGAN_Weights/Lambda_Up', {'train': current_lambda}, total_step)

            W_dis = torch.mean(real_output_D).item() - torch.mean(fake_output_D).item()
            writer.add_scalars('M2SGAN_Realism/W_distance', {'train': W_dis}, total_step)
            writer.add_scalars('M2SGAN_Realism/Standard Deviation',
                               {'train': torch.mean(torch.std(fake_motion, dim=1))}, total_step)
            SD_real_all.append(torch.mean(torch.std(real_motion, dim=1)).item())

            writer.add_scalars('M2SGAN_Consistency/MSE Loss',
                               {'train': mse_loss.item()}, total_step)
            # writer.add_scalars('M2SGAN_Consistency/Perceptual Loss',
            #                    {'train': sync_loss.item()}, total_step)

            writer.add_scalars('M2SGAN_Consistency/Rhythm Density Error (RDE)',
                               {'train': rhythm_density_error(real_motion, fake_motion)}, total_step)
            writer.add_scalars('M2SGAN_Consistency/Strengh Contour Error (SCE)',
                               {'train': strengh_contour_error(real_motion, fake_motion)}, total_step)

            pbar.set_description('Epoch: %d | step: %d | total step: %d '
                                 '| MSE: %.5f | sync loss: %.5f | W_dis: %.5f | w_mean: %.2f'
                                 % (epoch, step, total_step,
                                    mse_loss.item(), sync_loss.item(), W_dis, w_mean))
            total_step += 1
        torch.cuda.empty_cache()
        if epoch % args.evaluate_epoch == 0 or epoch == 0 or epoch == args.epoch_num:
            evaluator.evaluate(G, D, perceptual_loss, writer, epoch, total_step)
            writer.add_scalars('M2SGAN_Realism/Standard Deviation',
                               {'train_real': np.mean(SD_real_all)}, total_step)


def main(args):
    print()
    print('=' * 64)
    print(f' - Starting Generative Learning Stage - ')
    print('=' * 64)
    print()

    options = vars(args)
    print('Args:')
    print('-' * 64)
    for key in options.keys():
        print(f'\t{key}:\t{options[key]}')
    print('-' * 64)
    print()

    train(args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generative Learning Stage')
    parser.add_argument('--mode', default='hard',
                        help='specify the training mode. '
                             '"easy": train with easy negatives (unstable). '
                             '"hard": train with hard negatives (best). '
                             '"super_hard": train with super-hard negatives. '
                             '"hard_test": train on test set for Mean Perceptual Error (MPE)')
    parser.add_argument('--M2SNet', default='checkpoints/M2SNet/hard/M2SNet_last.pt')
    parser.add_argument('--transfer_music_encoder', default=True)
    parser.add_argument('--train_music_encoder', default=False)
    parser.add_argument('--M2SNet_test', default='checkpoints/M2SNet/hard_test/M2SNet_last.pt',
                        help='to calculate sync error')

    parser.add_argument('--dataset_dir', default='Dataset')
    parser.add_argument('--training_set', default='train')
    parser.add_argument('--training_set_limit', default=None, help='in: hours')
    parser.add_argument('--testing_set', default='test')
    parser.add_argument('--testing_set_limit', default=None, help='in: hours')

    parser.add_argument('--epoch_num', default=200, help='total epochs')
    parser.add_argument('--evaluate_epoch', default=10, help='interval between performing evaluation')

    parser.add_argument('--batch_size', default=20, type=int, help='batch size')
    parser.add_argument('--sample_length', default=30, help='in: seconds')
    parser.add_argument('--CRITIC_ITERS', default=5)
    parser.add_argument('--lr', default=0.0005, help='learning rate')

    parser.add_argument('--w_adv', default=1, help='weight for adversarial loss')
    parser.add_argument('--w_sync', default=0.05, help='weight for sync loss')
    parser.add_argument('--w_mse', default=0, help='weight for MSE loss')
    parser.add_argument('--w_gp', default=10, help='weight for gradient penalty')

    args = parser.parse_args()

    main(args)
