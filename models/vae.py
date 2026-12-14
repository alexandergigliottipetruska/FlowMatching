"""Frozen Stable Diffusion VAE wrapper for encoding and decoding latents."""
from diffusers import AutoencoderKL
import torch

class VAE():
    """Frozen stabilityai/sd-vae-ft-ema autoencoder in eval mode."""
    def __init__(self):
        self.vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema")

        for param in self.vae.parameters():
            param.requires_grad = False

        self.vae.eval()
        self.scaling_factor = self.vae.config.scaling_factor

    def encode(self, images):
        """Encode images to scaled deterministic posterior means.

        Args:
            images: Normalized RGB images in the range [-1, 1], (B, 3, H, W).

        Returns:
            Scaled latent means (B, 4, H // 8, W // 8).
        """
        with torch.no_grad():   
            posterior = self.vae.encode(images).latent_dist
            z = posterior.mean

        return z * self.scaling_factor

    def encode_posterior(self, images):
        """Encode images to unscaled Gaussian posterior parameters for caching.

        Args:
            images: Normalized RGB images in range [-1, 1], (B, 3, H, W)

        Returns:
            Tuple of unscaled (mean, std) tensors, each (B, 4, H // 8, W // 8).
        """
        with torch.no_grad():   
            posterior = self.vae.encode(images).latent_dist
            mean = posterior.mean
            std = posterior.std

        return (mean, std)
    

    def decode(self, latents):
        """Decode scaled latents back to image space.

        Args:
            latents: Scaled latents (with pre-multiplication by scaling factor), (B, 4, H // 8, W // 8).
        Returns:
            Decoded RGB images (B, 3, H, W).
        """
        with torch.no_grad():
            z = latents / self.scaling_factor
            recon = self.vae.decode(z).sample

        return recon
