import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from config import Config
from models.hybrid import BiGAN_PINN_Hybrid
from physics.constraints import SimplePhysicsConstraint  # CORRECT IMPORT
from training.trainer import BiGAN_PINN_Trainer
from utils.sampling import CollocationSampler

def generate_simple_data(n_samples: int = 1000):
    """Generate simple 2D data for testing"""
    # Simple 2D data: points in [0,1]x[0,1] with random values
    coordinates = torch.rand(n_samples, 2)
    values = torch.sin(2 * np.pi * coordinates[:, 0:1]) * torch.cos(2 * np.pi * coordinates[:, 1:2])
    
    return coordinates, values

def main():
    print("Initializing BiGAN-PINN Hybrid Training...")
    
    # Configuration - use simpler settings
    config = Config(
        input_dim=2,      # (x, y) coordinates
        latent_dim=32,    # Smaller for testing
        batch_size=16,    # Smaller batch size
        num_epochs=10,    # Fewer epochs for testing
        lambda_physics=0.1,  # Lower physics weight initially
        mu_boundary=0.1,
        mu_consistency=0.1
    )
    
    # Set device
    device = torch.device(config.device)
    print(f"Using device: {device}")
    
    # Generate simple data
    print("Generating simple test data...")
    coordinates, values = generate_simple_data(500)  # Even smaller dataset
    
    # Create data loader
    dataset = TensorDataset(coordinates, values)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    
    # Use simple physics constraint first
    physics_constraint = SimplePhysicsConstraint()
    
    # Collocation sampler
    collocation_sampler = CollocationSampler(
        domain_bounds=config.domain_bounds,
        method='uniform'
    )
    
    # Model
    print("Initializing BiGAN-PINN Hybrid model...")
    model = BiGAN_PINN_Hybrid(
        input_dim=config.input_dim,
        latent_dim=config.latent_dim,
        physics_constraint=physics_constraint,
        config=config
    ).to(device)
    
    # Trainer
    trainer = BiGAN_PINN_Trainer(model, config, device)
    
    # Training loop
    print("Starting training...")
    
    try:
        for epoch in range(config.num_epochs):
            losses = trainer.train_epoch(dataloader, collocation_sampler)
            
            print(f"Epoch {epoch}: Total Loss = {losses['total_loss']:.6f}")
            
        print("\nTraining completed successfully!")
        
    except Exception as e:
        print(f"\nTraining failed with error: {e}")
        import traceback
        traceback.print_exc()
    
    print("\nBasic test completed!")

if __name__ == "__main__":
    main()
