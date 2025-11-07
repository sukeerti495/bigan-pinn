import torch
import torch.nn as nn
import torch.nn.functional as F

class Generator(nn.Module):
    """Generator: Z → X (latent space to data space)"""
    def __init__(self, latent_dim: int, output_dim: int, hidden_dims: list = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 256, 512]
            
        layers = []
        dims = [latent_dim] + hidden_dims
        
        for i in range(len(dims) - 1):
            layers.extend([
                nn.Linear(dims[i], dims[i + 1]),
                nn.LeakyReLU(0.2, inplace=True)
            ])
        
        layers.append(nn.Linear(dims[-1], output_dim))
        layers.append(nn.Tanh())
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)

class Encoder(nn.Module):
    """Encoder: X → Z (data space to latent space)"""
    def __init__(self, input_dim: int, latent_dim: int, hidden_dims: list = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 256, 128]
            
        layers = []
        dims = [input_dim] + hidden_dims
        
        for i in range(len(dims) - 1):
            layers.extend([
                nn.Linear(dims[i], dims[i + 1]),
                nn.LeakyReLU(0.2, inplace=True)
            ])
        
        layers.append(nn.Linear(dims[-1], latent_dim))
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class Discriminator(nn.Module):
    """Discriminator: (X, Z) → [0,1]"""
    def __init__(self, input_dim: int, latent_dim: int, hidden_dims: list = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 256, 128]
            
        layers = []
        dims = [input_dim + latent_dim] + hidden_dims
        
        for i in range(len(dims) - 1):
            layers.extend([
                nn.Linear(dims[i], dims[i + 1]),
                nn.LeakyReLU(0.2, inplace=True)
            ])
        
        layers.extend([
            nn.Linear(dims[-1], 1),
            nn.Sigmoid()
        ])
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        xz = torch.cat([x, z], dim=1)
        return self.net(xz)

class BiGAN(nn.Module):
    """Complete BiGAN model"""
    def __init__(self, input_dim: int, latent_dim: int, config=None):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        self.generator = Generator(latent_dim, input_dim)
        self.encoder = Encoder(input_dim, latent_dim)
        self.discriminator = Discriminator(input_dim, latent_dim)
    
    def forward(self, x: torch.Tensor = None, z: torch.Tensor = None):
        if x is not None:
            return self.encoder(x)
        elif z is not None:
            return self.generator(z)
        else:
            raise ValueError("Either x or z must be provided")
