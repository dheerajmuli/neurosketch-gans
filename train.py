import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.utils as vutils
import os
import argparse
import matplotlib.pyplot as plt
import numpy as np

from dataset import AbstractArtDataset
from model import Generator, Critic

# Helper function to compute gradient penalty for WGAN-GP
def compute_gradient_penalty(critic, real_images, fake_images, device):
    """
    Computes the Gradient Penalty term to enforce the 1-Lipschitz constraint on the Critic.
    GP = E [ ( || grad_x D(x_hat) ||_2 - 1 )^2 ]
    """
    batch_size, c, h, w = real_images.shape
    
    # 1. Sample epsilon from a uniform distribution between 0 and 1
    epsilon = torch.rand((batch_size, 1, 1, 1), device=device)
    
    # 2. Get random interpolates between real and fake images: x_hat = epsilon*x_real + (1-epsilon)*x_fake
    interpolated_images = epsilon * real_images + (1 - epsilon) * fake_images
    
    # Enable gradient tracking for the interpolated images
    interpolated_images.requires_grad_(True)
    
    # 3. Calculate the Critic's score for these interpolates
    mixed_scores = critic(interpolated_images)
    
    # 4. Take the gradient of the scores with respect to the interpolated images
    # We use torch.autograd.grad to calculate gradients mathematically
    gradient = torch.autograd.grad(
        inputs=interpolated_images,
        outputs=mixed_scores,
        grad_outputs=torch.ones_like(mixed_scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    
    # Flatten the gradient matrix to calculate its norm per sample
    gradient = gradient.view(batch_size, -1)
    
    # Calculate the L2 norm (Euclidean norm) of the gradients
    # Adding a small eps (1e-12) to avoid taking the square root of zero (which causes NaNs)
    gradient_norm = gradient.norm(2, dim=1)
    
    # Calculate gradient penalty: the squared difference from 1
    gradient_penalty = torch.mean((gradient_norm - 1) ** 2)
    return gradient_penalty


def train(epochs=10, batch_size=64, lr=1e-4, latent_dim=100, device="cpu", save_interval=5):
    print(f"Starting WGAN-GP training loop on device: {device}")
    
    # Create directories for outputs
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    
    # Initialize Dataset and DataLoader
    dataset = AbstractArtDataset(size=64, dataset_length=3000)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    # Initialize Networks
    gen = Generator(latent_dim=latent_dim).to(device)
    critic = Critic().to(device)
    
    # Initialize Adam Optimizers
    # Setting beta1 = 0 is a standard design decision in WGAN-GP to prevent momentum destabilization.
    opt_gen = optim.Adam(gen.parameters(), lr=lr, betas=(0.0, 0.9))
    opt_critic = optim.Adam(critic.parameters(), lr=lr, betas=(0.0, 0.9))
    
    # Fixed noise vector for tracking Generator progress visually over epochs
    fixed_noise = torch.randn(32, latent_dim, device=device)
    
    # History logs for plotting
    gen_losses = []
    critic_losses = []
    
    # Parameters constant
    LAMBDA_GP = 10
    CRITIC_ITERATIONS = 5
    
    for epoch in range(1, epochs + 1):
        gen.train()
        critic.train()
        
        epoch_g_loss = 0
        epoch_c_loss = 0
        num_batches = 0
        
        for batch_idx, real in enumerate(loader):
            real = real.to(device)
            current_batch_size = real.shape[0]
            
            # ---------------------------------------------------------
            # 1. TRAIN THE CRITIC (D)
            # ---------------------------------------------------------
            # We train the Critic for CRITIC_ITERATIONS times before updating the Generator once.
            for _ in range(CRITIC_ITERATIONS):
                noise = torch.randn(current_batch_size, latent_dim, device=device)
                fake = gen(noise)
                
                # Get scores from Critic
                critic_real = critic(real)
                critic_fake = critic(fake.detach())
                
                # Compute WGAN-GP Gradient Penalty
                gp = compute_gradient_penalty(critic, real, fake, device=device)
                
                # Critic Loss formula:
                # L = E[D(x_fake)] - E[D(x_real)] + lambda * GP
                # Goal: Minimize fake scores and maximize real scores.
                loss_critic = (
                    torch.mean(critic_fake) - torch.mean(critic_real) + (gp * LAMBDA_GP)
                )
                
                critic.zero_grad()
                loss_critic.backward()
                opt_critic.step()
                
                epoch_c_loss += loss_critic.item()
            
            # ---------------------------------------------------------
            # 2. TRAIN THE GENERATOR (G)
            # ---------------------------------------------------------
            # Generator Loss:
            # L = -E[D(x_fake)]
            # Goal: Maximize the score the Critic assigns to fake images.
            noise = torch.randn(current_batch_size, latent_dim, device=device)
            fake = gen(noise)
            output = critic(fake)
            loss_gen = -torch.mean(output)
            
            gen.zero_grad()
            loss_gen.backward()
            opt_gen.step()
            
            epoch_g_loss += loss_gen.item()
            num_batches += 1
            
            if batch_idx % 20 == 0:
                print(
                    f"Epoch [{epoch}/{epochs}] Batch {batch_idx}/{len(loader)} "
                    f"Loss D: {loss_critic.item():.4f}, Loss G: {loss_gen.item():.4f}"
                )
        
        # Log average losses
        avg_g_loss = epoch_g_loss / num_batches
        avg_c_loss = epoch_c_loss / (num_batches * CRITIC_ITERATIONS)
        gen_losses.append(avg_g_loss)
        critic_losses.append(avg_c_loss)
        
        # Save sample progress grid and weights
        if epoch % save_interval == 0 or epoch == epochs:
            gen.eval()
            with torch.no_grad():
                fake_images = gen(fixed_noise)
                # De-normalize back to [0, 1] for saving image grid
                fake_images = fake_images * 0.5 + 0.5
                grid_path = f"outputs/epoch_{epoch}.png"
                vutils.save_image(fake_images, grid_path, nrow=8, normalize=False)
                print(f"--> Saved progress visual to {grid_path}")
            
            # Save Model Checkpoints
            torch.save(gen.state_dict(), "models/generator.pth")
            torch.save(critic.state_dict(), "models/critic.pth")
            print("--> Model checkpoints saved in /models")
            
    # Plot Training Loss Graph
    plt.figure(figsize=(10, 5))
    plt.plot(gen_losses, label="Generator Loss")
    plt.plot(critic_losses, label="Critic Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("WGAN-GP Loss Curves")
    plt.legend()
    plt.grid(True)
    plt.savefig("outputs/loss_curves.png")
    plt.close()
    print("Training finished! Saved final loss curve to outputs/loss_curves.png")
    
    # Save a final sample of generated art as a standalone artwork
    gen.eval()
    with torch.no_grad():
        art = gen(torch.randn(1, latent_dim, device=device))
        art = art * 0.5 + 0.5
        vutils.save_image(art, "outputs/neurosketch_final_artwork.png", normalize=False)
        print("Generated unique final painting to outputs/neurosketch_final_artwork.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train WGAN-GP on Abstract Canvas")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    args = parser.parse_args()
    
    # Select hardware accelerator device (GPU if available, fallback to CPU)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        save_interval=5
    )
