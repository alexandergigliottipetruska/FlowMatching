import torch
from models.pixel_unet import UNet, SpatialAttentionBlock, ResBlock, Downsample, Upsample
from torch import optim, nn

model = UNet(in_channels=3)

def test_velocity_shape():
    # Dims xt: [8, 3, 32, 32] and t: [8]
    # Output must be dim [8, 3, 32, 32] with finite values
    
    # Construct targets and source
    x0 =  torch.randn(8, 3, 32, 32)
    x1 = torch.randn(8, 3, 32, 32)

    # Sample timesteps
    t = torch.rand(8)
    
    t_broadcast = t[:, None, None, None] # broadcast to shape (B, 1, 1, 1)

    # Calculate intermediate states 
    xt = (1 - t_broadcast) * x0 + t_broadcast * x1

    # Calculate target velocity
    ut = (x1 - x0)

    # Get velocity
    vt = model(xt, t)

    assert vt.shape == ut.shape
    assert torch.isfinite(vt).all()

def test_gradient_flow():
    # Dims xt: [8, 3, 32, 32] and t: [8]
    # Output must be dim [8, 3, 32, 32] with finite values
    optimizer = optim.SGD(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    # Construct targets and source
    x0 =  torch.randn(8, 3, 32, 32)
    x1 = torch.randn(8, 3, 32, 32)

    # Sample timesteps
    t = torch.rand(8)
    
    t_broadcast = t[:, None, None, None] # broadcast to shape (B, 1, 1, 1)

    # Calculate intermediate states 
    xt = (1 - t_broadcast) * x0 + t_broadcast * x1

    # Calculate target velocity
    ut = (x1 - x0)

    optimizer.zero_grad()

    # Get velocity
    vt = model(xt, t)

    loss = criterion(vt, ut)
    assert torch.isfinite(loss).all()

    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()


def test_attention_placement():
    attn_block_shapes = []
    handles = []

    def hook(module, inputs, output):
        attn_block_shapes.append(output.shape[-2:])

    for module in model.modules():
        if isinstance(module, SpatialAttentionBlock):
            handles.append(module.register_forward_hook(hook))

    x = torch.randn(1, 3, 32, 32)
    t = torch.tensor([0.5])

    with torch.no_grad():
        model(x, t)

    for handle in handles:
        handle.remove()

    assert attn_block_shapes.count((16, 16)) == 9
    assert attn_block_shapes.count((8, 8)) == 1
    assert len(attn_block_shapes) == 10

