import torch
from models.unet import UNet, ResBlock, SpatialAttentionBlock

def test_unet_forward():
    u_net = UNet()
    u_net.eval()

    xt = torch.randn(1, 4, 32, 32)
    t = torch.rand(1)

    with torch.no_grad():
        output = u_net(xt, t)

    assert output.shape == (1, 4, 32, 32)
    assert torch.isfinite(output).all()


def test_unet_backward():
    u_net = UNet()
    u_net.train()

    xt = torch.randn(1, 4, 32, 32)
    t = torch.rand(1)
    target = torch.randn_like(xt)

    output = u_net(xt, t)
    loss = torch.nn.functional.mse_loss(output, target)

    assert torch.isfinite(loss)

    loss.backward()

    for name, param in u_net.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"No gradient: {name}"
            assert torch.isfinite(param.grad).all(), f"Invalid gradient: {name}"