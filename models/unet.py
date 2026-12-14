"""A latent 347.8M parameter U-Net velocity network consisting of ResBlocks, spatial self-attention and timestep conditioning."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from math import log, sqrt
import torch.nn.init as init

def sinusoidal_embeddings(t, dim, max_period=10000):
    """Convert a timestep vector to a sinusoidal embedding. 

    Args:
        t: timesteps (B,)
        dim: embedding dimension (even), split equally between cosine and sine terms
        max_period: controls the lowest frequency of the embedding (default 10000)
    Returns:
        Sinusoidal embedding (B, dim)
    """
    # Frequencies
    frequencies = torch.exp(-log(max_period) * torch.arange(start=0, end=(dim // 2)) / (dim // 2)).to(t.device)

    # Calculate sinusoidal embeddings
    # converts timesteps to be of dim [B, dim//2]
    cos_embed = torch.cos(frequencies[None] * t[:, None]) 
    sin_embed = torch.sin(frequencies[None] * t[:, None])

    # Concatenate cosine and sine embeddings
    t_embed = torch.cat([cos_embed, sin_embed], dim=-1)
    return t_embed

class Downsample(nn.Module):
    """Apply 2x2 average pooling for downsampling."""
    def __init__(self, num_channels, stride=2):
        super().__init__()
        self.num_channels = num_channels
        self.avg_pool = nn.AvgPool2d(kernel_size=2, stride=stride)

    def forward(self, x):
        assert x.shape[1] == self.num_channels
        x = self.avg_pool(x)
        return x

class Upsample(nn.Module):
    """2x nearest-neighbor interpolation for upsampling."""
    def __init__(self, num_channels):
        super().__init__()
        self.num_channels = num_channels

    def forward(self, x):
        assert x.shape[1] == self.num_channels
        # Use nearest neighbors to double spatial resolution by factor of x2
        x = F.interpolate(x, scale_factor=2, mode='nearest')

        return x

class ResBlock(nn.Module):
    """A ResBlock using 8-group GroupNorm for normalization and timestep scale-and-shift after second GroupNorm."""
    def __init__(self, num_channels, embed_channels, out_channels, dropout):
        super().__init__()
        # Define terms
        self.out_channels = out_channels
        self.embed_channels = embed_channels
        self.num_channels = num_channels

        # Define main layers 
        self.conv2d_1 = nn.Conv2d(num_channels, out_channels, kernel_size=3, padding=1)
        self.conv2d_2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.SiLU = nn.SiLU()
        self.dropout = nn.Dropout(p=dropout)

        # Normalization
        self.norm1 = nn.GroupNorm(num_groups=8, num_channels=num_channels)
        self.norm2 = nn.GroupNorm(num_groups=8, num_channels=out_channels)

        # Timestep Embedding projection
        self.timestep_proj = nn.Linear(embed_channels, out_channels * 2)

        # Skip connection
        if num_channels == out_channels:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Conv2d(num_channels, out_channels, kernel_size=1)

    def forward(self, x, t):
        """Passes an input feature map and timestep embedding through a ResBlock using
        GroupNorm normalization and scale-and-shift timestep conditioning. 
        
        Args:
            x: input feature map (B, num_channels, H, W)
            t: projected timestep embedding (B, embed_channels)
        Returns:
            Output feature map (B, out_channels, H, W)
        """
        h = self.conv2d_1(self.SiLU(self.norm1(x)))

        # Timestep is of shape [B, embed_channels], project to [B, 2 * out_channels, 1, 1]
        e_t = self.timestep_proj(t).view(h.shape[0], 2 * self.out_channels, 1, 1)

        # Gamma and beta are of shapes [B, out_channels, 1, 1]
        gamma, beta = torch.chunk(e_t, chunks=2, dim=1)

        # Shift and scale
        h = self.norm2(h)
        h = h * (1 + gamma) + beta

        h = self.skip(x) + self.conv2d_2(self.dropout(self.SiLU(h)))
        return h

class SpatialAttentionBlock(nn.Module):
    """Spatial Attention Block with fused 1x1 QKV projection, bidirectional multi-head self-attention, 32-group GroupNorm,
    and zero-initialized 1x1 output mapping."""
    def __init__(self, num_channels, num_heads=1):
        super().__init__()

        # Define hyperparameters
        self.num_channels = num_channels
        self.num_heads = num_heads

        # Initialize layers
        self.norm = nn.GroupNorm(num_groups=32, num_channels=self.num_channels)
        self.softmax = nn.Softmax(dim=-1)
        
        # 1D Convolution with kernel size of 1, apply equivalent linear transformation to every spatial token.
        self.qkv_proj = nn.Conv1d(num_channels, 3 * num_channels, kernel_size=1, stride=1, padding=0) # QKV projection is a 1x1 convolution C -> 3C
        self.out_proj = nn.Conv1d(num_channels, num_channels, kernel_size=1, stride=1, padding=0) # Output projection is 1x1 convolution C --> C
        
        ## Output projection should be zero initialized
        init.zeros_(self.out_proj.weight)
        init.zeros_(self.out_proj.bias)

    def forward(self, x):
        """Passes input feature map into Spatial Attention.
        
        Args:
            x: input feature map (B, C, H, W)
        Returns:
            output feature map after attention (B, C, H, W)
        """
        # Flatten input feature map from [B, C, H, W]
        B, H, W = x.shape[0], x.shape[2], x.shape[3]
        x = x.reshape((B, self.num_channels, H * W))

        # Apply GroupNorm and Linear Q, K, V projections
        qkv = self.qkv_proj(self.norm(x))

        # Chunk into Q, K, V
        Q, K, V = torch.chunk(qkv, chunks=3, dim=1)

        # Split across attention head
        # Reshape [B, C, N] to [B, h, d_k, N] and permute to [B, h, N, d_k]
        Q = Q.view((Q.shape[0], self.num_heads, self.num_channels // self.num_heads, Q.shape[2])).permute((0, 1, 3, 2))
        K = K.view((K.shape[0], self.num_heads, self.num_channels // self.num_heads, K.shape[2])).permute((0, 1, 3, 2))
        V = V.view((V.shape[0], self.num_heads, self.num_channels // self.num_heads, V.shape[2])).permute((0, 1, 3, 2))

        ## Attention is bidirectional (no causal masking)
        # Scaled dot-product self-attention
        d_k = self.num_channels // self.num_heads

        attn_weights = self.softmax((Q @ K.transpose(-1, -2)) / sqrt(d_k))
        z = attn_weights @ V # [B, h, N, d_k]

        ## Output projection + residual (skip connections)
        # Concatenate across head dimensions: Rearrange from [B, h, N, d_k] to [B, h, d_k, N] and restore spatial dim to [B, C, N]
        z = torch.permute(z, (0, 1, 3, 2)).reshape((B, self.num_channels, H * W))

        y = self.out_proj(z) + x
        return y.reshape(B, self.num_channels, H, W)

class UNet(nn.Module):
    """Four-stage latent U-Net velocity network.

    By default, maps 4-channel latents across channel widths 256/512/768/1024 with dropout disabled and spatial self-attention 
    applied at every stage after level 0 as well as the bottleneck.

    Note that timestep_scale defaults to 1.0; latent training and inference set it to 1000.0 for sinusoidal timestep conditioning.
    """

    def __init__(self, in_channels=4, num_channels=256, num_encoder=4, attention_mult = [1, 1.5, 2], num_decoder=4, out_channels=4, num_res_encoder=2, num_res_decoder=3, sin_embed_dim=256, timestep_dim=1024, level_channels=256, attention_heads=8, channel_mult=[1, 2, 3, 4], beta=0.999, timestep_scale=1.0):
        super().__init__()

        self.in_channels = in_channels
        self.num_channels = num_channels
        self.out_channels = out_channels
        self.num_res_encoder = num_res_encoder
        self.num_res_decoder = num_res_decoder
        self.sin_embed_dim = sin_embed_dim
        self.timestep_dim = timestep_dim
        self.level_channels = level_channels
        self.num_encoder = num_encoder
        self.num_decoder = num_decoder
        self.timestep_scale = timestep_scale

        # Input Convolution
        self.conv2d_in = nn.Conv2d(self.in_channels, self.num_channels * channel_mult[0], kernel_size=3, padding=1)

        # Timestep Embedding
        self.timestep_embed = nn.Sequential(
            nn.Linear(self.sin_embed_dim, self.timestep_dim),
            nn.SiLU(), 
            nn.Linear(self.timestep_dim, self.timestep_dim))

        # Encoder
        self.Encoders = nn.ModuleList()

        # Save Encoder channels for Decoder
        self.skip_channels = [self.num_channels * channel_mult[0]]

        for i in range(self.num_encoder):    
            Encoder = nn.ModuleList([])
            current_channels = self.num_channels * channel_mult[i]
            for j in range(self.num_res_encoder):
                if j == 0 and i > 0:
                    Encoder.append(ResBlock(self.num_channels * channel_mult[i-1], self.timestep_dim, self.num_channels * channel_mult[i], dropout=0))
                    self.skip_channels.append(self.num_channels * channel_mult[i])
                else:
                    Encoder.append(ResBlock(current_channels, self.timestep_dim, self.num_channels * channel_mult[i], dropout=0))
                    self.skip_channels.append(self.num_channels * channel_mult[i])
                if i > 0:
                    Encoder.append(SpatialAttentionBlock(current_channels, int(attention_heads * attention_mult[i - 1])))
            if i != self.num_encoder - 1: 
                Encoder.append(Downsample(self.num_channels * channel_mult[i]))
                self.skip_channels.append(self.num_channels * channel_mult[i])

            self.Encoders.append(Encoder)

        # Bottleneck
        self.bottleneck = nn.ModuleList([])
        self.bottleneck.extend([ResBlock(current_channels, self.timestep_dim, current_channels, dropout=0),
                                SpatialAttentionBlock(current_channels, attention_heads * attention_mult[-1]),
                                ResBlock(current_channels, self.timestep_dim, current_channels, dropout=0)])

        # Decoder
        self.Decoders = nn.ModuleList()

        decoder_channel_mult = channel_mult[::-1] # reverses the list.

        current_channels = 1024

        for i in range(self.num_decoder):
            Decoder = nn.ModuleList([])
            for _ in range(self.num_res_decoder):
                Decoder.append(ResBlock(current_channels + self.skip_channels.pop(), self.timestep_dim, self.num_channels * decoder_channel_mult[i], dropout=0))
                current_channels = self.num_channels * decoder_channel_mult[i]
                if i != self.num_decoder - 1:
                    Decoder.append(SpatialAttentionBlock(current_channels, int(attention_heads * attention_mult[-i-1])))

            if i != self.num_decoder - 1:
                Decoder.append(Upsample(current_channels))
            self.Decoders.append(Decoder)
            
        self.conv2d_out = nn.Conv2d(current_channels, self.out_channels, kernel_size=3, padding=1)

        self.norm = nn.GroupNorm(num_groups=32, num_channels=current_channels)

        self.silu = nn.SiLU()

        # For EMA, 0.999 default
        self.beta = beta

    def forward(self, xt, t):
        """Predict the velocity field for an intermediate latent state at timestep t.

        Args:
            xt: Intermediate scaled latent tensor (B, in_channels, H, W).
            t: Timestep vector in [0, 1] (B,).

        Returns:
            Predicted velocity tensor (B, out_channels, H, W).
        """

        x = self.conv2d_in(xt)

        t_sin_embed = sinusoidal_embeddings(t * self.timestep_scale, self.sin_embed_dim)
        t_embed = self.timestep_embed(t_sin_embed)

        # Save skip connections, start with initial value after input projection. 
        h = [x]

        for i, Encoder in enumerate(self.Encoders):
            for j, layer in enumerate(Encoder):
                # Check if layer has attention, if yes, then save after that. 
                if isinstance(layer, ResBlock):
                    x = layer(x, t_embed)
                    # Save ResBlock output at level 0
                    if i == 0:
                        h.append(x)
                elif isinstance(layer, Downsample):
                    x = layer(x)
                    h.append(x)
                elif isinstance(layer, SpatialAttentionBlock):
                    x = layer(x)
                    h.append(x)

        # Pass through the bottleneck
        for _, layer in enumerate(self.bottleneck):
            if isinstance(layer, ResBlock):
                x = layer(x, t_embed)
            elif isinstance(layer, SpatialAttentionBlock):
                x = layer(x)

        for Decoder in self.Decoders:
            for _, layer in enumerate(Decoder):
                if isinstance(layer, ResBlock):
                    x = torch.cat((x, h.pop()), dim=1)
                    x = layer(x, t_embed) # applied to resblock
                elif isinstance(layer, Upsample):
                    x = layer(x)
                elif isinstance(layer, SpatialAttentionBlock):
                    x = layer(x)

        assert len(h) == 0
        x = self.conv2d_out(self.silu(self.norm(x)))

        return x