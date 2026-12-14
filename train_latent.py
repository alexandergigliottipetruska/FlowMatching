"""Latent-space Flow Matching training CLI.

Loads an unscaled VAE posterior cache via load_posterior_cache (resampling
0.18215-scaled FP32 latents), trains UNet(timestep_scale=1000.0) with AdamW
and linear LR warmup, runs bfloat16 autocast on CUDA (casting predicted
velocities back to FP32 for MSE loss), updates an adaptive EMA model, and
saves/resumes checkpoints.
"""

import argparse
import torch
from data import load_posterior_cache
from torch.utils.data import DataLoader
from models.unet import UNet
from flow_matching import sample_path
from config import LatentTrainingConfig
from torch import nn, optim
from pathlib import Path

parser = argparse.ArgumentParser()

parser.add_argument("--max-steps", type=int, required=True)
parser.add_argument("--device", default="cuda", type=str)
parser.add_argument("--output-dir", default="outputs/latent_checkpoints", type=str)
parser.add_argument("--batch-size", default=64, type=int)
parser.add_argument("--learning-rate", default=5e-5, type=float)
parser.add_argument("--seed", default=1, type=int)
parser.add_argument("--warmup-steps", default=5000, type=int)
parser.add_argument("--ema-decay", default=0.9999, type=float)
parser.add_argument("--weight-decay", default=0.0, type=float)
parser.add_argument("--grad-clip", default=1.0, type=float)
parser.add_argument("--checkpoint-interval", default=25000, type=int)
parser.add_argument("--resume-from", default=None, type=str)
parser.add_argument("--cache-path", required=True, type=str)

args = parser.parse_args()

config = LatentTrainingConfig(**vars(args))

torch.manual_seed(config.seed)

train_dataset = load_posterior_cache(config.cache_path)

train_dataloader = DataLoader(
    train_dataset,
    batch_size=config.batch_size,
    shuffle=True
)

# Initialize model
model = UNet(timestep_scale=1000.0).to(config.device)

# Define optimizer
optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay, betas=(0.9, 0.999), eps=1e-8)

# Define loss function
criterion = nn.MSELoss()

# For EMA (Exponential Moving Average)
def adaptive_ema(averaged_param_list, current_param_list, num_averaged):
    """A multi_avg_fn callback for AveragedModel, updates EMA weights in-place with adaptive decay
    min(ema_decay, (1 + s) / (10 + s))."""
    s = num_averaged.item()
    beta_s = min(config.ema_decay, (1 + s) / (10 + s))

    for ema_param, param in zip(averaged_param_list, current_param_list):
        with torch.no_grad():
            ema_param.mul_(beta_s).add_(param, alpha=(1 - beta_s))

ema_model = torch.optim.swa_utils.AveragedModel(model,
            multi_avg_fn=adaptive_ema, use_buffers=False)

ema_model.update_parameters(model)

# LR Scheduler
scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=config.warmup_steps)
optim_steps = 0
total_loss = 0.0
interval_steps = 0

def save_checkpoint(model, ema_model, optimizer, scheduler, global_steps, output_dir):
    """Saves model, ema_model, optimizer, scheduler and steps to checkpoint_{global_steps}.pt atomically
    via .tmp file rename."""
    # Set up output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / f"checkpoint_{global_steps}.pt"
    temp_path = output_dir / f"checkpoint_{global_steps}.pt.tmp"

    torch.save({
        "model": model.state_dict(),
        "ema_model": ema_model.state_dict(),
        "scheduler": scheduler.state_dict(),
        "optimizer": optimizer.state_dict(),
        "steps": global_steps
    }, temp_path)

    temp_path.replace(checkpoint_path)

def load_checkpoint(checkpoint_path, model, ema_model, optimizer, scheduler):
    """Loads a checkpoint onto CPU (weights_only=True), restores all four dicts in-place, and returns 
    global_steps."""

    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu")

    model.load_state_dict(checkpoint["model"])
    ema_model.load_state_dict(checkpoint["ema_model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    global_steps = checkpoint["steps"]

    return global_steps

if config.resume_from is not None:
    steps = load_checkpoint(config.resume_from, model, ema_model, optimizer, scheduler)
    optim_steps = steps

# Training loop and checkpointing
while optim_steps < config.max_steps:


    # set to train
    model.train()

    for data in train_dataloader:
        x1 = data
        x1 = x1.to(config.device)

        # Zero gradients
        optimizer.zero_grad()

        # Sample noisy latents, x0 ~ N(0, I)
        x0 = torch.randn_like(x1)
        x0 = x0.to(config.device)

        # Get t, xt (intermediate samples), and ut (target velocity)
        t, xt, ut = sample_path(x0, x1)

        with torch.autocast(device_type=torch.device(config.device).type, dtype=torch.bfloat16, enabled = torch.device(config.device).type == "cuda"):
            # Make predictions
            vt = model(xt, t)

        # Convert vt to float32
        vt = vt.to(torch.float32)

        # Compute loss and gradients
        loss = criterion(vt, ut) # between predicted and target velocities
        loss.backward()

        # Clip gradient norm
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.grad_clip, norm_type=2.0, error_if_nonfinite=True)

        # Update model parameters
        optimizer.step()
        optim_steps += 1

        # Update ema params
        ema_model.update_parameters(model)
        scheduler.step()

        # Accumulate loss and log when required. 
        total_loss += loss.item()
        interval_steps += 1

        if optim_steps % 100 == 0 or optim_steps == config.max_steps:
            print(f"Training progress: {optim_steps / config.max_steps:.2%}")
            print(f"Mean loss: {total_loss / interval_steps:.6f}")
            print(f"Learning rate for next step: {optimizer.param_groups[0]['lr']}")
            print(f"Pre-clipping gradient norm: {grad_norm.item()}")
            print(f"EMA decay:{min(config.ema_decay, (1 + optim_steps) / (10 + optim_steps))}")
            total_loss = 0
            interval_steps = 0

        if optim_steps % config.checkpoint_interval == 0 or optim_steps == config.max_steps:
            save_checkpoint(model, ema_model, optimizer, scheduler, optim_steps, config.output_dir)

        if optim_steps == config.max_steps:
            break
