import torch
import torch.optim as optim
from tqdm import tqdm
import numpy as np
import os
from pathlib import Path

class BiGAN_PINN_Trainer:
    """Trainer for BiGAN-PINN hybrid model"""
    
    def __init__(self, model, config, device='cuda'):
        self.model = model
        self.config = config
        self.device = device
        
        # Optimizers
        self.optimizer_G = optim.Adam(model.generator.parameters(), lr=config.learning_rate, betas=(0.5, 0.999))
        self.optimizer_E = optim.Adam(model.encoder.parameters(), lr=config.learning_rate, betas=(0.5, 0.999))
        self.optimizer_D = optim.Adam(model.discriminator.parameters(), lr=config.learning_rate, betas=(0.5, 0.999))
        
        # Training history
        self.history = {
            'total_loss': [], 'adversarial_loss': [], 'physics_loss': [],
            'consistency_loss': [], 'discriminator_loss': []
        }
        
        # Create checkpoints directory
        self.checkpoint_dir = Path('checkpoints')
        self.checkpoint_dir.mkdir(exist_ok=True)
    
    def train_epoch(self, dataloader, collocation_sampler):
        """Train for one epoch"""
        self.model.train()
        epoch_losses = {k: [] for k in self.history.keys()}
        
        for batch_idx, real_data in enumerate(tqdm(dataloader, desc="Training")):
            if isinstance(real_data, (list, tuple)):
                real_data = real_data[0]  # Handle dataset tuples
                
            real_data = real_data.to(self.device)
            
            # Sample latent vectors and collocation points
            z = torch.randn(real_data.size(0), self.model.latent_dim).to(self.device)
            coordinates = collocation_sampler.sample(real_data.size(0), self.device)
            
            # Generate data
            generated_data = self.model.generator(z)
            
            # Update Discriminator
            d_loss = self._update_discriminator(real_data, generated_data, z)
            
            # Update Generator and Encoder with physics constraints
            total_loss, loss_components = self._update_generator_encoder(
                real_data, generated_data, z, coordinates
            )
            
            # Record losses
            for key in epoch_losses:
                if key in loss_components:
                    epoch_losses[key].append(loss_components[key].item())
        
        # Average losses for the epoch
        avg_losses = {k: np.mean(v) for k, v in epoch_losses.items() if v}
        for k, v in avg_losses.items():
            self.history[k].append(v)
            
        return avg_losses
    
    def _update_discriminator(self, real_data, generated_data, latent_z):
        """Update discriminator parameters"""
        self.optimizer_D.zero_grad()
        
        # Real pairs
        with torch.no_grad():
            real_latent = self.model.encoder(real_data)
        real_output = self.model.discriminator(real_data, real_latent)
        real_loss = -torch.log(real_output + 1e-8).mean()
        
        # Generated pairs
        gen_output = self.model.discriminator(generated_data, latent_z)
        gen_loss = -torch.log(1 - gen_output + 1e-8).mean()
        
        d_loss = real_loss + gen_loss
        d_loss.backward()
        self.optimizer_D.step()
        
        return d_loss.item()
    
    def _update_generator_encoder(self, real_data, generated_data, latent_z, coordinates):
        """Update generator and encoder with physics constraints"""
        self.optimizer_G.zero_grad()
        self.optimizer_E.zero_grad()
        
        # FIXED: Correct method call
        total_loss, loss_components = self.model.compute_hybrid_loss(
            real_data, generated_data, latent_z, coordinates
        )
        
        total_loss.backward()
        self.optimizer_G.step()
        self.optimizer_E.step()
        
        return total_loss, loss_components
    
    def save_checkpoint(self, filename):
        """Save model and training state"""
        checkpoint_path = self.checkpoint_dir / filename
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_G_state_dict': self.optimizer_G.state_dict(),
            'optimizer_E_state_dict': self.optimizer_E.state_dict(),
            'optimizer_D_state_dict': self.optimizer_D.state_dict(),
            'history': self.history,
        }
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")
    
    def load_checkpoint(self, filename):
        """Load model and training state"""
        checkpoint_path = self.checkpoint_dir / filename
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
        self.optimizer_E.load_state_dict(checkpoint['optimizer_E_state_dict'])
        self.optimizer_D.load_state_dict(checkpoint['optimizer_D_state_dict'])
        self.history = checkpoint['history']
        print(f"Checkpoint loaded: {checkpoint_path}")
