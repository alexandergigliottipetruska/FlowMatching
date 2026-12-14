"""Linear probability path and target velocity sampling for flow matching."""
import torch

def sample_path(x0, x1, t=None):
    """
    Constructs a linear probability path from t = 0 to t = 1 using straight-line interpolation, x_t = (1 - t) * x_0 + t * x_1, and 
    creates velocity training targets, u_t = x_1 - x_0.

    When t is None, defaults to U(0, 1).

    Args:
        x0: Source samples, shape (B, C, H, W)
        x1: Target samples, shape (B, C, H, W)
        t: Optional timesteps, (B,)

    Returns:
        t: sampled or provided timesteps, (B,)
        xt: intermediate samples, (B, C, H, W)
        ut: target velocities, (B, C, H, W)
    """
    # Sample t if not provided.
    if t is None:
        t = torch.rand(x0.shape[0], device=x0.device, dtype=x0.dtype) # size (B, )

    # Broadcast t to (B, 1, 1, 1)
    t = t.view(x0.shape[0], 1, 1, 1)

    # Intermediate samples
    xt = (1 - t) * x0 + t * x1

    # Target velocities
    ut = x1 - x0

    return t.view(-1), xt, ut
