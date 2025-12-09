import torch
import numpy as np
import argparse
from M2SGAN_train import compute_per_frame_weights

def verify():
    print("Verifying compute_per_frame_weights...")
    
    # Dummy args
    class Args:
        epoch_num = 200
        
    args = Args()
    
    # Dummy data: [B, T, J, C]
    B, T, J, C = 4, 30, 13, 2
    real_pos = torch.randn(B, T, J, C)
    
    # Run for epoch 0 (start of ramp)
    print("Testing Epoch 0...")
    w, E_norm, q95, current_lambda = compute_per_frame_weights(real_pos, 0, args.epoch_num, args)
    
    print(f"Shapes: w={w.shape}, E_norm={E_norm.shape}")
    assert w.shape == (B, T)
    assert E_norm.shape == (B, T)
    
    print(f"Lambda at epoch 0: {current_lambda} (Expected 0.0)")
    assert current_lambda == 0.0
    
    # Run for epoch 100 (full lambda)
    print("Testing Epoch 100...")
    w, E_norm, q95, current_lambda = compute_per_frame_weights(real_pos, 100, args.epoch_num, args)
    
    print(f"Lambda at epoch 100: {current_lambda} (Expected 0.5)")
    assert current_lambda == 0.5
    
    print(f"Weights range: min={w.min().item()}, max={w.max().item()}")
    assert w.min() >= 1.0
    assert w.max() <= 1.0 + 0.5 + 1e-5 # slightly loose for float precision
    
    # Test loss logic simulation
    print("Testing Loss Logic Simulation...")
    # Features from MotionEncoder are [B, F, T] (transposed output)
    F_real = torch.randn(B, 64, T)
    F_gen = torch.randn(B, 64, T)
    
    diff_sq = (F_real - F_gen) ** 2
    D_bt = torch.mean(diff_sq, dim=1) # [B, T]
    
    numerator = torch.sum(w * D_bt, dim=1) # [B]
    denom = torch.sum(w, dim=1)            # [B]
    
    eps = 1e-8
    S_w = numerator / torch.max(denom, torch.tensor(eps))
    S_w_mean = torch.mean(S_w)
    
    print(f"Calculated Weighted Loss: {S_w_mean.item()}")
    
    print("Verification Passed!")

if __name__ == "__main__":
    verify()
