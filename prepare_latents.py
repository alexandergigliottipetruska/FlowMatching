"""Precompute and save unscaled VAE posterior parameters for a collection of images and
their horizontally flipped versions."""
from torchvision.transforms import v2
import torch

@torch.no_grad()
def prepare_latents(images, vae):
    """Encode a batch of images and their horizontal flips into unscaled FP16 CPU posterior tensors.

    Args:
        images: Normalized RGB image batch in range [-1, 1] (B, 3, H, W)
        vae: VAE wrapper instance, providing encode_posterior.
    Returns:
        Dict with keys ("mean_orig", "std_orig", "mean_flip", "std_flip"),
        each an unscaled float16 CPU tensor (B, 4, H // 8, W // 8).
    """
    # Horizontally flip images 
    flip = v2.RandomHorizontalFlip(p=1.0)
    images_flipped = flip(images)

    # Encode images and flipped versions
    vae.vae.eval()
    mean_orig, std_orig = vae.encode_posterior(images)
    mean_flipped, std_flipped = vae.encode_posterior(images_flipped)

    mean_orig = mean_orig.to(torch.float16).cpu()
    std_orig = std_orig.to(torch.float16).cpu()
    mean_flipped = mean_flipped.to(torch.float16).cpu()
    std_flipped = std_flipped.to(torch.float16).cpu()

    return {
        "mean_orig": mean_orig,
        "std_orig": std_orig,
        "mean_flip": mean_flipped,
        "std_flip": std_flipped
    }

def build_posterior_cache(dataloader, vae, device, save_path):
    """Iterate over full dataset, encode original images and horizontally flipped versions into unscaled
    FP16 posterior parameters, and save concatenated cache dictionary to disk with torch.save.
    Args:
        dataloader: PyTorch DataLoader providing normalized RGB image tensors, not (image, label) tuples, and 
        must have drop_last=False.
        vae: VAE wrapper instance
        device: Target device for encoding
        save_path: output file path for saved .pt cache dict. (keys "mean_orig", "std_orig", "mean_flip", 
        "std_flip", each unscaled float16 CPU tensor of shape (N, 4, H // 8, W // 8))
    """
    assert not dataloader.drop_last

    vae.vae.to(device)

    # Initialize posterior parameter list.
    mean_origs = []
    std_origs = []
    mean_flips = []
    std_flips = []

    for data in dataloader:
        x1 = data
        x1 = x1.to(device)

        stats = prepare_latents(x1, vae)

        mean_origs.append(stats["mean_orig"])
        std_origs.append(stats["std_orig"])
        mean_flips.append(stats["mean_flip"])
        std_flips.append(stats["std_flip"])

    means = torch.cat(mean_origs, dim=0)
    stds = torch.cat(std_origs, dim=0)
    means_flipped = torch.cat(mean_flips, dim=0)
    stds_flipped = torch.cat(std_flips, dim=0)

    cache = {
        "mean_orig": means,
        "std_orig": stds,
        "mean_flip": means_flipped,
        "std_flip": stds_flipped
    }

    torch.save(cache, save_path)



