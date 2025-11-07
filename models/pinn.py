import torch
import torch.nn as nn
import torch.nn.functional as F

class PhysicsInformedNetwork(nn.Module):
    """Physics-Informed Neural Network component"""
    
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list = None, 
                 activation: str = 'tanh'):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 128, 64]
            
        layers = []
        dims = [input_dim] + hidden_dims
        
        # Hidden layers
        for i in range(len(dims) - 1):
            layers.extend([
                nn.Linear(dims[i], dims[i + 1]),
                self._get_activation(activation)
            ])
        
        # Output layer
        layers.append(nn.Linear(dims[-1], output_dim))
        
        self.net = nn.Sequential(*layers)
    
    def _get_activation(self, activation: str):
        """Get activation function"""
        activations = {
            'tanh': nn.Tanh(),
            'relu': nn.ReLU(),
            'leaky_relu': nn.LeakyReLU(0.2),
            'sigmoid': nn.Sigmoid(),
            'sin': torch.sin
        }
        return activations.get(activation, nn.Tanh())
    
    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        """Map coordinates to physical field"""
        return self.net(coordinates)

class PhysicsConstraintLayer(nn.Module):
    """Layer that enforces physics constraints on generated data"""
    
    def __init__(self, physics_constraint, lambda_physics: float = 0.4):
        super().__init__()
        self.physics_constraint = physics_constraint
        self.lambda_physics = lambda_physics
    
    def forward(self, generated_data: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        """Compute physics loss for generated data"""
        physics_loss = self.physics_constraint.compute_residual(generated_data, coordinates)
        boundary_loss = self.physics_constraint.boundary_conditions(generated_data, coordinates)
        initial_loss = self.physics_constraint.initial_conditions(generated_data, coordinates)
        
        total_physics_loss = physics_loss + boundary_loss + initial_loss
        return self.lambda_physics * total_physics_loss
    
    def compute_compliance(self, generated_data: torch.Tensor, coordinates: torch.Tensor) -> dict:
        """Compute physics compliance metrics"""
        with torch.no_grad():
            pde_residual = self.physics_constraint.compute_residual(generated_data, coordinates)
            bc_violation = self.physics_constraint.boundary_conditions(generated_data, coordinates)
            ic_violation = self.physics_constraint.initial_conditions(generated_data, coordinates)
            
            return {
                'pde_residual': pde_residual.item(),
                'boundary_violation': bc_violation.item(),
                'initial_violation': ic_violation.item(),
                'total_compliance': (pde_residual + bc_violation + ic_violation).item()
            }
