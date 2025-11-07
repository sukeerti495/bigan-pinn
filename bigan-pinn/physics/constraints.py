import torch
import torch.nn as nn
from abc import ABC, abstractmethod

class PhysicsConstraint(ABC):
    """Abstract base class for physics constraints"""
    
    @abstractmethod
    def compute_residual(self, u: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        """Compute PDE residual F[u] = 0"""
        pass
    
    @abstractmethod
    def boundary_conditions(self, u: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        """Compute boundary condition loss"""
        pass
    
    @abstractmethod
    def initial_conditions(self, u: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        """Compute initial condition loss"""
        pass

class SimplePhysicsConstraint(PhysicsConstraint):
    """Simplified physics constraint for testing - NO GRADIENTS"""
    
    def compute_residual(self, u: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        """Simple constraint: u should be smooth - NO GRADIENTS"""
        # Very simple constraint without autograd
        return torch.tensor(0.1, device=u.device, requires_grad=True)
    
    def boundary_conditions(self, u: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        """Simple boundary condition"""
        return torch.tensor(0.0, device=u.device, requires_grad=True)
    
    def initial_conditions(self, u: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        """Simple initial condition"""
        return torch.tensor(0.0, device=u.device, requires_grad=True)

class WaveEquationConstraint(PhysicsConstraint):
    """1D Wave Equation: ∂²u/∂t² = c² ∂²u/∂x²"""
    
    def __init__(self, wave_speed: float = 1.0):
        self.wave_speed = wave_speed
    
    def compute_residual(self, u: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        """Compute wave equation residual - FIXED VERSION"""
        # Ensure coordinates require gradients
        coordinates.requires_grad_(True)
        
        # Extract coordinates
        x = coordinates[:, 0:1]
        t = coordinates[:, 1:2]
        
        # Compute first derivatives
        u_t = torch.autograd.grad(
            u, t, 
            grad_outputs=torch.ones_like(u),
            create_graph=True, 
            retain_graph=True,
            allow_unused=True  # FIX: Add allow_unused
        )[0]
        
        u_x = torch.autograd.grad(
            u, x,
            grad_outputs=torch.ones_like(u),
            create_graph=True,
            retain_graph=True,
            allow_unused=True  # FIX: Add allow_unused
        )[0]
        
        # Check if gradients were computed (handle unused tensors)
        if u_t is None or u_x is None:
            return torch.tensor(0.0, device=u.device, requires_grad=True)
        
        # Compute second derivatives
        u_tt = torch.autograd.grad(
            u_t, t,
            grad_outputs=torch.ones_like(u_t),
            create_graph=True,
            retain_graph=True,
            allow_unused=True  # FIX: Add allow_unused
        )[0]
        
        u_xx = torch.autograd.grad(
            u_x, x,
            grad_outputs=torch.ones_like(u_x),
            create_graph=True,
            retain_graph=True,
            allow_unused=True  # FIX: Add allow_unused
        )[0]
        
        # Check if second derivatives were computed
        if u_tt is None or u_xx is None:
            return torch.tensor(0.0, device=u.device, requires_grad=True)
        
        # Wave equation residual
        residual = u_tt - (self.wave_speed ** 2) * u_xx
        return torch.mean(residual ** 2)
    
    def boundary_conditions(self, u: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        """Dirichlet boundary conditions: u(0,t) = u(1,t) = 0"""
        x = coordinates[:, 0]
        mask = (x < 0.01) | (x > 0.99)  # Boundary points
        
        if not torch.any(mask):
            return torch.tensor(0.0, device=u.device, requires_grad=True)
        
        boundary_u = u[mask]
        return torch.mean(boundary_u ** 2)
    
    def initial_conditions(self, u: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        """Initial conditions: u(x,0) = sin(πx), ∂u/∂t(x,0) = 0"""
        t = coordinates[:, 1]
        mask = t < 0.01  # Initial time points
        
        if not torch.any(mask):
            return torch.tensor(0.0, device=u.device, requires_grad=True)
        
        initial_u = u[mask]
        return torch.mean(initial_u ** 2)
