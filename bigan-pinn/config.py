import torch
from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class Config:
    # Device configuration
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42
    
    # Model dimensions
    input_dim: int = 2
    latent_dim: int = 64
    hidden_dims: List[int] = None
    
    # Training parameters
    batch_size: int = 32
    learning_rate: float = 1e-4
    num_epochs: int = 1000
    
    # Loss weights from Architecture document
    lambda_physics: float = 0.4
    mu_boundary: float = 0.2
    mu_consistency: float = 0.1
    
    # Physics configuration
    collocation_points: int = 1000
    domain_bounds: List[Tuple[float, float]] = None
    
    def __post_init__(self):
        if self.hidden_dims is None:
            self.hidden_dims = [256, 128, 64]
        if self.domain_bounds is None:
            self.domain_bounds = [(0.0, 1.0), (0.0, 1.0)]  # x, t domains
