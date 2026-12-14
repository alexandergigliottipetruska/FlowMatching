"""Datasets and loaders for image loading, posterior-cache loading, and stochastic latent resampling (plus legacy CIFAR-10 loading)."""
from torchvision import datasets
import torch
from torchvision.transforms import v2, InterpolationMode
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image

def dataset_builder(data_dir, train=True):
    """Legacy CIFAR-10 pixel-space loader, returns images normalized to [-1, 1] and in FP32."""
    # note that normalize shifts distribution from [0, 1] -> [-1, 1] after scale=True
    return datasets.CIFAR10(
        root=data_dir,
        train=train,
        transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])]),
        download=True
    )

class ImageDataset(Dataset):
    """Recursively collects sorted *.png files from root_dir, resizes to 256 x 256 (bilinear, antialiased), and 
    normalizes RGB tensors to [-1, 1] and converts them to FP32.
    
    __getitem__ returns (3, 256, 256) tensors with no labels.
    """
    def __init__(self, root_dir):
        super().__init__()
        root_dir = Path(root_dir)

        # Recursively collect images in root dir and sort them deterministically. 
        self.image_paths = sorted(root_dir.rglob("*.png"))
        self.transform =v2.Compose([v2.Resize((256, 256), interpolation=InterpolationMode.BILINEAR, antialias=True),
                              v2.ToImage(), 
                              v2.ToDtype(torch.float32, scale=True), 
                              v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")

        image_tensor = self.transform(image)
        return image_tensor

def dataloader_builder(dataset, batch_size, shuffle=True):
    """Wraps dataset in a dataloader with drop_last=False."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False, 
    )


class LatentDataset():
    """Dataset over unscaled posterior caches (means, stds) of shape (N, 2, 4, 32, 32).

    Resamples a fresh scaled latent on each __getitem__ call, where index 0 along
    dim 1 is the original image and index 1 is the horizontally flipped version.
    """

    def __init__(self, means, stds, scaling_factor):
        self.means = means # means shape [N, 2, 4, 32, 32]
        self.stds = stds # stds shape [N, 2, 4, 32, 32]
        self.scaling_factor = scaling_factor

        self.latent_embeddings = []

    def __getitem__(self, idx):
        """Randomly picks original or flipped posterior with a 50% probability, casts to FP32, 
        samples epsilon ~ N(0, I) and returns a scaled latent of shape (4, 32, 32),
        z = scaling_factor * (mu + sigma * epsilon).
        
        """
        # Select horizontally flipped or original image with 50% probability
        j = torch.randint(low=0, high=2, size=(1,)).item()

        mean = self.means[idx, j].to(torch.float32)
        std = self.stds[idx, j].to(torch.float32)

        e = torch.randn_like(std)

        z = self.scaling_factor * (mean + std * e)

        return z

    def __len__(self):
        return self.means.shape[0]


def load_posterior_cache(cache_path, scaling_factor=0.18215):
    """Loads a .pt cache from prepare_latents.py onto CPU (weights_only=True), stacks original and flipped
    (mean, std) tensors along dim = 1 to (N, 2, 4, H // 8, W // 8), and returns a LatentDataset with scaling_factor.
    """
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    mean_orig = cache["mean_orig"]
    std_orig = cache["std_orig"]
    mean_flip = cache["mean_flip"]
    std_flip = cache["std_flip"]

    means = torch.stack([mean_orig, mean_flip], dim=1)
    stds = torch.stack([std_orig, std_flip], dim=1)

    latent_dataset = LatentDataset(means, stds, scaling_factor)
    return latent_dataset