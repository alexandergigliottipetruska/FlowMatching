import torch
from sample import euler_sampler

# Set device
device = "cpu"

def constant_velocity(x, t):
    return torch.full_like(x, 0.25)

def test_constant_velocity():
    batch_size=64
    num_steps=1
    
    # Sample x0 from Gaussian noise with mean 0 and std 1
    torch.manual_seed(42)
    x0 = torch.randn(batch_size, 3, 32, 32).to(device)

    torch.manual_seed(42)
    _, x1 = euler_sampler(constant_velocity, batch_size, num_steps, device)

    expected = torch.clamp((x0 + 0.25) * 0.5 + 0.5, 0, 1)
    assert torch.allclose(expected, x1, atol=1e-6, rtol=1e-5)

    num_steps=10
    
    # Sample x0 from Gaussian noise with mean 0 and std 1
    torch.manual_seed(42)
    x0 = torch.randn(batch_size, 3, 32, 32).to(device)

    torch.manual_seed(42)
    _, x1 = euler_sampler(constant_velocity, batch_size, num_steps, device)

    expected = torch.clamp((x0 + 0.25) * 0.5 + 0.5, 0, 1)
    assert torch.allclose(expected, x1, atol=1e-6, rtol=1e-5)

def time_dependent_velocity(x, t):
    return 2 * t[:, None, None, None] * torch.ones_like(x)

def test_time_dependent_velocity():
    batch_size = 64
    num_steps = 10

    torch.manual_seed(42)
    x0 = torch.randn(batch_size, 3, 32, 32).to(device)

    torch.manual_seed(42)
    _, x1 = euler_sampler(time_dependent_velocity, batch_size, num_steps, device)

    expected = torch.clamp((x0 + 0.9) * 0.5 + 0.5, 0, 1)
    assert torch.allclose(expected, x1, atol=1e-6, rtol=1e-5)