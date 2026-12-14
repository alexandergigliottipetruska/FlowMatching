import torch
import torch.nn as nn
from models.unet import ResBlock

torch.manual_seed(42)

# Equal input/output channels
def test_equal_input_output_channels():
    x1 = torch.randn(8, 256, 16, 16, requires_grad=True)
    t1 = torch.randn(8, 512, requires_grad=True)

    resblock1 = ResBlock(num_channels=256, embed_channels=512, out_channels=256, dropout=0)
    output = resblock1(x1, t1)

    assert output.shape == (8, 256, 16, 16)
    assert torch.isfinite(output).all() 

    loss = output.square().mean()
    loss.backward()

    for _, param in resblock1.named_parameters():
        assert torch.isfinite(param.grad).all() # verify grads are finite


def test_unequal_input_output_channels():
    x2 = torch.randn(8, 128, 8, 8, requires_grad=True)
    t2 = torch.randn(8, 512, requires_grad=True)

    resblock2 = ResBlock(num_channels=128, embed_channels=512, out_channels=256, dropout=0)
    output = resblock2(x2, t2)

    assert output.shape == (8, 256, 8, 8)
    assert torch.isfinite(output).all()

    loss = output.square().mean()
    loss.backward()

    for _, param in resblock2.named_parameters():
        assert torch.isfinite(param.grad).all() # verify grads are finite

def test_single_example_batch():
    x3 = torch.randn(1, 256, 16, 16, requires_grad=True)
    t3 = torch.randn(1, 512, requires_grad=True)

    resblock3 = ResBlock(num_channels=256, embed_channels=512, out_channels=256, dropout=0.3)
    output = resblock3(x3, t3)

    loss = output.square().mean()
    loss.backward()


    assert output.shape == (1, 256, 16, 16)
    assert torch.isfinite(output).all() 
    for _, param in resblock3.named_parameters():
        assert torch.isfinite(param.grad).all() # verify grads are finite

def test_different_timestep_embeds():
    x4 = torch.randn(4, 256, 16, 16)
    t4_a = torch.zeros(4, 512)
    t4_b = torch.ones(4, 512)   
    
    resblock4 = ResBlock(num_channels=256, embed_channels=512, out_channels=256, dropout=0)
    output = resblock4(x4, t4_a)
    output2 = resblock4(x4, t4_b)

    assert output.shape == (4, 256, 16, 16)
    assert output2.shape == (4, 256, 16, 16)
    assert torch.isfinite(output).all() 
    assert torch.isfinite(output2).all() 
    assert not torch.equal(output, output2)

    loss1 = output.square().mean()
    loss1.backward()
    for _, param in resblock4.named_parameters():
        assert torch.isfinite(param.grad).all() 

    loss2 = output2.square().mean()
    loss2.backward()
    for _, param in resblock4.named_parameters():
        assert torch.isfinite(param.grad).all() 


def test_scale_and_shift():
    h = torch.tensor([[[[1., 2.]], [[3., 4.]]]])

    norm = nn.GroupNorm(num_groups=1, num_channels=2)

    gamma = torch.tensor([[1., 2.]])
    beta = torch.tensor([[-1., 4.]])

    # Reshape to [B, C, 1, 1]
    gamma = gamma[:, :, None, None]
    beta = beta[:, :, None, None]

    # Shift and scale operation
    result = norm(h) * (1 + gamma) + beta

    # Check if output matches expected result
    expected = torch.tensor([[[[-3.6833, -1.8944]], [[ 5.3416,  8.0249]]]])
    torch.testing.assert_close(result, expected, atol=1e-4, rtol=1e-4)
