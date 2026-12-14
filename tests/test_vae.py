from models.vae import VAE
from data import ImageDataset
from sample import inverse_transform
from torchvision.utils import make_grid, save_image
import torch

def test_encode_posterior():
    vae = VAE()

    images = torch.rand(2, 3, 256, 256) * 2 - 1
    mean, std = vae.encode_posterior(images)

    assert mean.shape == (2, 4, 32, 32)
    assert std.shape == (2, 4, 32, 32)

    assert torch.isfinite(mean).all()
    assert torch.isfinite(std).all()
    assert (std > 0).all()

    assert not mean.requires_grad
    assert not std.requires_grad
