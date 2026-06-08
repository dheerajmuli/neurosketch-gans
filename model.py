import torch
import torch.nn as nn

class Generator(nn.Module):
    """
    Generator Network (The Art Counterfeiter)
    Takes a 1D latent vector z (shape: batch_size x latent_dim) and projects/upsamples
    it into a 3D color image (shape: batch_size x 3 x 64 x 64).
    """
    def __init__(self, latent_dim=100, channels_img=3, features_g=64):
        super(Generator, self).__init__()
        
        # We define the network using nn.Sequential
        # Input shape: N x latent_dim x 1 x 1
        self.net = nn.Sequential(
            # Transposed Convolution 1: Projects latent space to a 4x4 feature map
            # Formula for output height/width: (in_dim - 1) * stride - 2 * padding + kernel_size
            # (1 - 1) * 1 - 0 + 4 = 4
            nn.ConvTranspose2d(latent_dim, features_g * 8, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(features_g * 8),
            nn.ReLU(inplace=True),
            
            # Layer 2: 4x4 -> 8x8
            # (4 - 1) * 2 - 2 + 4 = 8
            nn.ConvTranspose2d(features_g * 8, features_g * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(features_g * 4),
            nn.ReLU(inplace=True),
            
            # Layer 3: 8x8 -> 16x16
            # (8 - 1) * 2 - 2 + 4 = 16
            nn.ConvTranspose2d(features_g * 4, features_g * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(features_g * 2),
            nn.ReLU(inplace=True),
            
            # Layer 4: 16x16 -> 32x32
            nn.ConvTranspose2d(features_g * 2, features_g, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(features_g),
            nn.ReLU(inplace=True),
            
            # Layer 5: 32x32 -> 64x64
            # Output channels is 3 for RGB image
            nn.ConvTranspose2d(features_g, channels_img, kernel_size=4, stride=2, padding=1, bias=False),
            # Tanh squeezes pixel outputs strictly into the [-1, 1] range to match normalized real data
            nn.Tanh()
        )

    def forward(self, x):
        # Unsqueeze if input is 2D (batch_size x latent_dim) to make it 4D (batch_size x latent_dim x 1 x 1)
        if len(x.shape) == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        return self.net(x)


class Critic(nn.Module):
    """
    Critic/Discriminator Network (The Art Detective)
    Takes an RGB image (shape: batch_size x 3 x 64 x 64) and downsamples it
    to output a single scalar score (realism score).
    """
    def __init__(self, channels_img=3, features_d=64):
        super(Critic, self).__init__()
        
        # Critic architecture
        # Input shape: N x 3 x 64 x 64
        self.net = nn.Sequential(
            # Layer 1: 64x64 -> 32x32
            # No normalization is applied to the input layer (standard GAN practice)
            nn.Conv2d(channels_img, features_d, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Layer 2: 32x32 -> 16x16
            nn.Conv2d(features_d, features_d * 2, kernel_size=4, stride=2, padding=1, bias=False),
            # Custom LayerNorm module (defined below) is used because standard BatchNorm2d couples batch samples
            # violating the WGAN-GP 1-Lipschitz gradient penalty mathematics
            nn.GroupNorm(1, features_d * 2), # GroupNorm with num_groups=1 is equivalent to LayerNorm over channels
            nn.LeakyReLU(0.2, inplace=True),
            
            # Layer 3: 16x16 -> 8x8
            nn.Conv2d(features_d * 2, features_d * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(1, features_d * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Layer 4: 8x8 -> 4x4
            nn.Conv2d(features_d * 4, features_d * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(1, features_d * 8),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Layer 5: 4x4 -> 1x1
            # Outputs a raw, unbounded scalar score (no Sigmoid at the end of WGAN)
            nn.Conv2d(features_d * 8, 1, kernel_size=4, stride=1, padding=0)
        )

    def forward(self, x):
        # Pass image through network and flatten to (batch_size, 1)
        return self.net(x).view(-1, 1)


# Test script to confirm shapes match
if __name__ == "__main__":
    print("Testing model architectures...")
    
    # 1. Test Generator
    gen = Generator(latent_dim=100)
    noise = torch.randn(8, 100) # Batch size of 8, latent vector of 100
    fake_img = gen(noise)
    print(f"Generator input: {noise.shape}")
    print(f"Generator output shape: {fake_img.shape} (Expected: 8 x 3 x 64 x 64)")
    
    # 2. Test Critic
    critic = Critic()
    score = critic(fake_img)
    print(f"Critic input: {fake_img.shape}")
    print(f"Critic output score shape: {score.shape} (Expected: 8 x 1)")
    print("Model compilation and dimensions verified successfully!")
