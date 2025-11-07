import torch
import torch.nn as nn
from .bigan import BiGAN, Generator, Encoder, Discriminator
from physics.constraints import PhysicsConstraint

class BiGAN_PINN_Hybrid(nn.Module):
    """BiGAN-PINN Hybrid Model from Architecture Document"""
    
    def __init__(self, input_dim: int, latent_dim: int, physics_constraint: PhysicsConstraint, config=None):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.physics_constraint = physics_constraint
        
        # BiGAN components
        self.generator = Generator(latent_dim, input_dim)
        self.encoder = Encoder(input_dim, latent_dim)
        self.discriminator = Discriminator(input_dim, latent_dim)
        
        # Loss weights from Architecture document
        self.lambda_physics = config.lambda_physics if config else 0.4
        self.mu_boundary = config.mu_boundary if config else 0.2
        self.mu_consistency = config.mu_consistency if config else 0.1
    
    def forward(self, x: torch.Tensor = None, z: torch.Tensor = None):
        """Forward pass"""
        if x is not None:
            return self.encoder(x)
        elif z is not None:
            return self.generator(z)
        else:
            raise ValueError("Either x or z must be provided")
    
    def compute_adversarial_loss(self, real_data: torch.Tensor, generated_data: torch.Tensor, latent_z: torch.Tensor):
        """Compute BiGAN adversarial loss"""
        # Real pairs: (x, E(x))
        real_latent = self.encoder(real_data)
        real_output = self.discriminator(real_data, real_latent)
        real_loss = -torch.log(real_output + 1e-8).mean()
        
        # Generated pairs: (G(z), z)
        gen_output = self.discriminator(generated_data, latent_z)
        gen_loss = -torch.log(1 - gen_output + 1e-8).mean()
        
        # Discriminator loss
        d_loss = real_loss + gen_loss
        
        # Generator/Encoder loss (fool discriminator)
        real_output_ge = self.discriminator(real_data, real_latent)
        gen_output_ge = self.discriminator(generated_data, latent_z)
        ge_loss = -torch.log(gen_output_ge + 1e-8).mean() - torch.log(real_output_ge + 1e-8).mean()
        
        return d_loss, ge_loss
    
    def compute_physics_loss(self, generated_data: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        """Compute physics-informed loss"""
        pde_loss = self.physics_constraint.compute_residual(generated_data, coordinates)
        bc_loss = self.physics_constraint.boundary_conditions(generated_data, coordinates)
        ic_loss = self.physics_constraint.initial_conditions(generated_data, coordinates)
        
        return pde_loss + bc_loss + ic_loss
    
    def compute_consistency_loss(self, real_data: torch.Tensor, latent_z: torch.Tensor) -> torch.Tensor:
        """Compute consistency losses from Architecture document"""
        # Reconstruction consistency: x ≈ G(E(x))
        encoded_real = self.encoder(real_data)
        reconstructed_real = self.generator(encoded_real)
        reconstruction_loss = torch.mean((real_data - reconstructed_real) ** 2)
        
        # Latent consistency: z ≈ E(G(z))
        generated_data = self.generator(latent_z)
        encoded_generated = self.encoder(generated_data)
        latent_consistency_loss = torch.mean((latent_z - encoded_generated) ** 2)
        
        return reconstruction_loss + latent_consistency_loss
    
    def compute_hybrid_loss(self, real_data: torch.Tensor, generated_data: torch.Tensor, 
                          latent_z: torch.Tensor, coordinates: torch.Tensor):
        """Compute total hybrid loss: L_total = L_GAN + λL_physics + μL_consistency"""
        # Adversarial losses
        d_loss, ge_loss = self.compute_adversarial_loss(real_data, generated_data, latent_z)
        
        # Physics loss
        physics_loss = self.compute_physics_loss(generated_data, coordinates)
        
        # Consistency losses
        consistency_loss = self.compute_consistency_loss(real_data, latent_z)
        
        # Total hybrid loss (Architecture document formulation)
        total_loss = (ge_loss + 
                     self.lambda_physics * physics_loss + 
                     self.mu_consistency * consistency_loss)
        
        loss_components = {
            'total_loss': total_loss,
            'adversarial_loss': ge_loss,
            'physics_loss': physics_loss,
            'consistency_loss': consistency_loss,
            'discriminator_loss': d_loss
        }
        
        return total_loss, loss_components
