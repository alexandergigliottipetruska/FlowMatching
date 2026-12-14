import torch
import torch.nn as nn
from models.unet import SpatialAttentionBlock
from math import sqrt

torch.manual_seed(42)

def test_16x16_spatial_attention():
    x1 = torch.randn(2, 256, 16, 16, requires_grad=True)

    attn_block = SpatialAttentionBlock(num_channels=256)
    output = attn_block(x1)

    assert output.shape == (2, 256, 16, 16)

    loss = output.square().mean()
    loss.backward()

    for _, param in attn_block.named_parameters():
        assert torch.isfinite(param.grad).all() # verify grads are finite

def test_8x8_spatial_attention():
    x2 = torch.randn(1, 256, 8, 8, requires_grad=True)

    attn_block2 = SpatialAttentionBlock(num_channels=256)
    output2 = attn_block2(x2)

    assert output2.shape == (1, 256, 8, 8)

    loss = output2.square().mean()
    loss.backward()

    for _, param in attn_block2.named_parameters():
        assert torch.isfinite(param.grad).all() # verify grads are finite

def test_attention_reduced_channels():
    x3 = torch.randn(2, 32, 4, 4, requires_grad=True)

    attn_block3 = SpatialAttentionBlock(num_channels=32)
    output3 = attn_block3(x3)

    assert output3.shape == (2, 32, 4, 4)

    loss = output3.square().mean()
    loss.backward()

    for _, param in attn_block3.named_parameters():
        assert torch.isfinite(param.grad).all() # verify grads are finite

def initial_identity_behaviour():
    # output equal input at initialization when output projection zero initialized. 
    x4 = torch.randn(2, 256, 16, 16)

    attn_block4 = SpatialAttentionBlock(num_channels=256)
    output4 = attn_block4(x4)

    torch.testing.assert_close(output4, x4)

def test_attn_normalization():
    # Test attention weights sum to 1 across key dimensions.
    B, N, C = 2, 16, 32

    Q = torch.randn(B, N, C)
    K = torch.randn(B, N, C)
    V = torch.randn(B, N, C)

    softmax = nn.Softmax(dim=-1)

    d_k = C // 1
    attn_weights = softmax((Q @ K.transpose(-1, -2)) / sqrt(d_k))
    

    assert attn_weights.shape == (B, N, N)
    print(attn_weights.sum(dim=-1))
    assert torch.allclose(attn_weights.sum(dim=-1), torch.ones(B, N), atol=1e-6)

def test_uniform_attention():
    B, N, C = 1, 4, 2

    # Test uniform attention, Q and V initialized to 0s, Z tokens should be average of value vectors. 
    Q = torch.zeros(B, N, C)
    K = torch.zeros(B, N, C)   
    V = torch.tensor([[
        [1., 2.],
        [3., 4.],
        [5., 6.],
        [7., 8.]
    ]]) 

    softmax = nn.Softmax(dim=1)

    d_k = C // 1
    attn_weights = softmax((Q @ K.transpose(-1, -2)) / sqrt(d_k))

    z = attn_weights @ V

    assert torch.allclose(z, torch.mean(V, dim=1), atol=1e-4, rtol=1e-4)