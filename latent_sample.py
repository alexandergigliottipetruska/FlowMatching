"""Latent-space Flow Matching ODE sampling CLI and solvers (Euler, Heun, RK4).

Loads EMA weights from a checkpoint into UNet(timestep_scale=1000.0),
integrates Gaussian noise x0 ~ N(0, I) from t=0 to t=1 in scaled latent
space (B, 4, 32, 32), decodes through the frozen SD-VAE, rescales to [0, 1],
and saves a 4-column grid to output_dir/imagegeneration.png.
"""

import torch
import argparse
from models.unet import UNet
from torchvision.utils import make_grid, save_image
from config import LatentInferenceConfig
from models.vae import VAE
from pathlib import Path

@torch.no_grad()
def euler_sampler(model, batch_size, num_steps, device):
    """First-order Euler ODE integration from t = 0 to t = 1 (num_steps NFEs).

    Args:
        model: velocity network in eval mode.
        batch_size: inference batch size.
        num_steps: number of integration steps N.
        device: target device
    Returns:
        scaled final latents z1 (batch_size, 4, 32, 32), ready for VAE.decode
    """
    # Sample x0 from Gaussian noise with mean 0 and std 1
    x0 = torch.randn(batch_size, 4, 32, 32).to(device)

    # For N equally spaced timesteps
    delta_t = 1 / num_steps 

    xk = x0
    xk = xk.to(device)

    for k in range(num_steps):
        # Update time step
        tk = torch.full(size=(batch_size,), fill_value=k * delta_t).to(device)

        # Predict velocity of intermediate state
        vk = model(xk, tk)

        # Update xk
        xk = xk + delta_t * vk

    z1 = xk

    return z1

@torch.no_grad()
def heun_sampler(model, batch_size, num_steps, device):
    """Second-order Heun (predictor-corrector) ODE integration from t = 0 to t = 1 (2 * num_steps NFEs).

    Args:
        model: velocity network in eval mode.
        batch_size: inference batch size.
        num_steps: number of integration steps N.
        device: target device
    Returns:
        scaled final latents z1 (batch_size, 4, 32, 32), ready for VAE.decode
    """
    # Sample x0 from Gaussian noise with mean 0 and std 1
    x0 = torch.randn(batch_size, 4, 32, 32).to(device)

    # For N equally spaced timesteps
    delta_t = 1 / num_steps 

    xk = x0
    xk = xk.to(device)

    for k in range(num_steps):
        # Update time step
        tk = torch.full(size=(batch_size,), fill_value=k * delta_t).to(device)

        # Predict velocity of intermediate state
        k1 = model(xk, tk)

        # Euler prediction
        x_euler = xk + delta_t * k1

        # Second velocity eval
        k2 = model(x_euler, tk + delta_t)

        # Update xk
        xk = xk + (delta_t / 2) * (k1 + k2)

    z1 = xk

    return z1

@torch.no_grad()
def rk4_sampler(model, batch_size, num_steps, device):
    """Fourth-order Runge-Kutta ODE integration from t = 0 to t = 1 (4 * num_steps NFEs).

    Args:
        model: velocity network in eval mode.
        batch_size: inference batch size.
        num_steps: number of integration steps N.
        device: target device
    Returns:
        scaled final latents z1 (batch_size, 4, 32, 32), ready for VAE.decode
    """
    # Sample x0 from Gaussian noise with mean 0 and std 1
    x0 = torch.randn(batch_size, 4, 32, 32).to(device)

    # For N equally spaced timesteps
    delta_t = 1 / num_steps 

    xk = x0
    xk = xk.to(device)

    for k in range(num_steps):
        # Update time step
        tk = torch.full(size=(batch_size,), fill_value=k * delta_t).to(device)

        # Predict velocity of intermediate state
        k1 = model(xk, tk)

        # Predict second velocity (midpoint estimate)
        k2 = model(xk + (delta_t / 2) * k1, tk + (delta_t / 2))

        # Third midpoint estimate
        k3 = model(xk + (delta_t / 2) * k2, tk + (delta_t / 2))

        # Fourth velocity estimate
        k4 = model(xk + delta_t * k3, tk + delta_t)

        # Update xk
        xk = xk + (delta_t / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

    z1 = xk

    return z1

if __name__ == "__main__":
    # Create parser object
    parser = argparse.ArgumentParser()

    # Add CLI arguments
    parser.add_argument("--batch-size", default=8, type=int, help="inference batch size")
    parser.add_argument("--num-steps", default=100, type=int, help="number of integration steps N")
    parser.add_argument("--device", type=str, help="CPU or GPU device", required=True)
    parser.add_argument("--output-dir", default="outputs/latent_samples", type=str, help="directory to save generated image grid")
    parser.add_argument("--checkpoint-path", type=str, help="path to checkpoint .pt file", required=True)
    parser.add_argument("--seed", default=1, type=int, help="random seed")
    parser.add_argument("--solver", type=str, choices=["euler", "heun", "rk4"], default="euler", help="Type of sampler for inference, choices include: euler, heun, rk4")


    # Access arguments passed via CLI
    args = parser.parse_args()

    if args.num_steps <= 0:
        parser.error("--num-steps must be positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    # Set up config
    config = LatentInferenceConfig(
        batch_size=args.batch_size,
        num_steps=args.num_steps,
        device=args.device,
        seed=args.seed,
        checkpoint_path=args.checkpoint_path,
        output_dir=args.output_dir,
        solver=args.solver
    )

    torch.manual_seed(config.seed)

    model = UNet(timestep_scale=1000.0)
    ema_model = torch.optim.swa_utils.AveragedModel(model, use_buffers=False)

    checkpoint = torch.load(config.checkpoint_path, weights_only=True, map_location="cpu")
    ema_model.load_state_dict(checkpoint["ema_model"])

    # Delete to release memory
    del checkpoint
    del model

    ema_model = ema_model.to(config.device)
    ema_model.eval()

    if config.solver == "euler":
        z1 = euler_sampler(ema_model, config.batch_size, config.num_steps, config.device)
    elif config.solver == "heun":
        z1 = heun_sampler(ema_model, config.batch_size, config.num_steps, config.device)
    elif config.solver == "rk4":
        z1 = rk4_sampler(ema_model, config.batch_size, config.num_steps, config.device)

    vae = VAE()
    vae.vae.to(config.device)

    images = vae.decode(z1)

    images_clamped = torch.clamp(images, min=-1.0, max=1.0)
    images_final = (images_clamped + 1) / 2
    images_final = images_final.to("cpu")

    # Set up output directory
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    image_grid = make_grid(images_final, nrow=4)
    output_path = output_dir / "imagegeneration.png"
    save_image(image_grid, output_path)