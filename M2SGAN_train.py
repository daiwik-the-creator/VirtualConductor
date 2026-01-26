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
    B, T, J, C = real_pos.shape

    real_pos_np = real_pos.detach().cpu().numpy()
    smoothed_pos = savgol_filter(
        real_pos_np, window_length=9, polyorder=3, axis=1, mode='nearest'
    )
    smoothed_pos = torch.from_numpy(smoothed_pos).to(real_pos.device).float()

    dt = 1.0 / 30.0
    p_tm1 = smoothed_pos[:, :-2, :, :]
    p_t   = smoothed_pos[:, 1:-1, :, :]
    p_tp1 = smoothed_pos[:, 2:,  :, :]

    acc_interior = (p_tp1 - 2 * p_t + p_tm1) / (dt ** 2)

    first_acc = acc_interior[:, 0:1, :, :]
    last_acc  = acc_interior[:, -1:, :, :]
    acc = torch.cat([first_acc, acc_interior, last_acc], dim=1)  # [B,T,J,C]

    acc_flat = acc.view(B, T, -1)
    E = torch.norm(acc_flat, p=2, dim=2)  # [B,T]

    eps = 1e-8
    q95 = torch.quantile(E, 0.95, dim=1, keepdim=True)  # [B,1]
    E_norm = E / (q95 + eps)

    ramp_end = int(0.05 * total_epochs)
    if ramp_end < 5:
        ramp_end = 5

    if epoch < ramp_end:
        current_lambda = 0.5 * (epoch / float(ramp_end))
    else:
        current_lambda = 0.5

    kappa = 10.0
    tau = 0.4

    w = 1.0 + current_lambda * torch.sigmoid(kappa * (E_norm - tau))  # [B,T]

    w_max = 3.0
    w = torch.clamp(w, max=w_max)

    # Mean-normalize per sample so avg weight = 1 (prevents effective λ_sync inflation)
    w = w / (w.mean(dim=1, keepdim=True) + eps)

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
            with torch.no_grad():
                w, E_norm, q95, current_lambda = compute_per_frame_weights(real_motion, epoch, args.epoch_num, args)

            real_features_list = perceptual_loss.motion_encoder.features(real_motion)
            fake_features_list = perceptual_loss.motion_encoder.features(fake_motion)

            F_real = real_features_list[-1]  # [B, F, T]
            F_gen  = fake_features_list[-1]  # [B, F, T]

            diff_sq = (F_real - F_gen) ** 2
            D_bt = diff_sq.mean(dim=1)       # [B, T]

            numerator = (w * D_bt).sum(dim=1)              # [B]
            denom = w.sum(dim=1)                           # [B]
            S_w = numerator / (denom + 1e-8)               # [B]
            sync_loss = S_w.mean()

            if total_step == 0:
                S_unw = D_bt.mean(dim=1).mean()
                print("S_unweighted:", S_unw.item(), "S_weighted:", sync_loss.item())
            # 3. Compute D(b,t) = ||F_real - F_gen||^2 (mean or sum over feature dim F)
            # F_real/F_gen are [B, 64, T] (from features() appending output.transpose(1, 2))
            # We want D(b,t), so we reduce over feature dim (dim 1).
            
            diff_sq = (F_real - F_gen) ** 2
            D_bt = torch.mean(diff_sq, dim=1) # [B, T]
            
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
