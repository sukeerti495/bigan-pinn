import torch
import torch.nn as nn
from typing import List, Tuple, Dict, Any
from .constraints import PhysicsConstraint

class PhysicsEngine:
    """Main physics engine for managing multiple constraints"""
    
    def __init__(self, constraints: Dict[str, PhysicsConstraint] = None):
        self.constraints = constraints or {}
        self.active_constraints = list(self.constraints.keys())
    
    def add_constraint(self, name: str, constraint: PhysicsConstraint):
        """Add a physics constraint"""
        self.constraints[name] = constraint
        if name not in self.active_constraints:
            self.active_constraints.append(name)
    
    def remove_constraint(self, name: str):
        """Remove a physics constraint"""
        if name in self.constraints:
            del self.constraints[name]
        if name in self.active_constraints:
            self.active_constraints.remove(name)
    
    def compute_total_physics_loss(self, u: torch.Tensor, coordinates: torch.Tensor, 
                                 weights: Dict[str, float] = None) -> torch.Tensor:
        """Compute total physics loss from all active constraints"""
        if weights is None:
            weights = {name: 1.0 for name in self.active_constraints}
        
        total_loss = 0.0
        for name in self.active_constraints:
            if name in self.constraints:
                constraint = self.constraints[name]
                loss = (constraint.compute_residual(u, coordinates) +
                       constraint.boundary_conditions(u, coordinates) +
                       constraint.initial_conditions(u, coordinates))
                total_loss += weights.get(name, 1.0) * loss
        
        return total_loss
    
    def evaluate_compliance(self, u: torch.Tensor, coordinates: torch.Tensor) -> Dict[str, float]:
        """Evaluate physics compliance for all constraints"""
        compliance = {}
        for name, constraint in self.constraints.items():
            pde_residual = constraint.compute_residual(u, coordinates).item()
            bc_violation = constraint.boundary_conditions(u, coordinates).item()
            ic_violation = constraint.initial_conditions(u, coordinates).item()
            
            compliance[f"{name}_pde"] = pde_residual
            compliance[f"{name}_boundary"] = bc_violation
            compliance[f"{name}_initial"] = ic_violation
            compliance[f"{name}_total"] = pde_residual + bc_violation + ic_violation
        
        return compliance

class DomainManager:
    """Manages computational domain and boundary conditions"""
    
    def __init__(self, domain_bounds: List[Tuple[float, float]]):
        self.domain_bounds = domain_bounds
        self.dim = len(domain_bounds)
        self.boundary_conditions = {}
    
    def set_boundary_condition(self, boundary_id: str, condition_type: str, value: Any):
        """Set boundary condition for a specific boundary"""
        self.boundary_conditions[boundary_id] = {
            'type': condition_type,
            'value': value
        }
    
    def identify_boundary_points(self, coordinates: torch.Tensor, tolerance: float = 1e-3) -> Dict[str, torch.Tensor]:
        """Identify points on different boundaries"""
        boundary_masks = {}
        
        for dim in range(self.dim):
            low, high = self.domain_bounds[dim]
            
            # Lower boundary in this dimension
            lower_mask = coordinates[:, dim] <= low + tolerance
            boundary_masks[f"dim_{dim}_lower"] = lower_mask
            
            # Upper boundary in this dimension  
            upper_mask = coordinates[:, dim] >= high - tolerance
            boundary_masks[f"dim_{dim}_upper"] = upper_mask
        
        # Corner points (intersection of boundaries)
        for dim1 in range(self.dim):
            for dim2 in range(dim1 + 1, self.dim):
                low1, high1 = self.domain_bounds[dim1]
                low2, high2 = self.domain_bounds[dim2]
                
                # Lower-lower corner
                ll_mask = (coordinates[:, dim1] <= low1 + tolerance) & (coordinates[:, dim2] <= low2 + tolerance)
                boundary_masks[f"corner_{dim1}_{dim2}_ll"] = ll_mask
                
                # Lower-upper corner
                lu_mask = (coordinates[:, dim1] <= low1 + tolerance) & (coordinates[:, dim2] >= high2 - tolerance)
                boundary_masks[f"corner_{dim1}_{dim2}_lu"] = lu_mask
                
                # Upper-lower corner
                ul_mask = (coordinates[:, dim1] >= high1 - tolerance) & (coordinates[:, dim2] <= low2 + tolerance)
                boundary_masks[f"corner_{dim1}_{dim2}_ul"] = ul_mask
                
                # Upper-upper corner
                uu_mask = (coordinates[:, dim1] >= high1 - tolerance) & (coordinates[:, dim2] >= high2 - tolerance)
                boundary_masks[f"corner_{dim1}_{dim2}_uu"] = uu_mask
        
        return boundary_masks
    
    def apply_boundary_conditions(self, u: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        """Apply boundary conditions to the field"""
        boundary_masks = self.identify_boundary_points(coordinates)
        
        # This is a placeholder - in practice, you'd modify u based on boundary conditions
        # For Dirichlet conditions, you might set u to specific values
        # For Neumann conditions, you might modify gradients
        
        return u
    
    def get_domain_volume(self) -> float:
        """Calculate domain volume"""
        volume = 1.0
        for low, high in self.domain_bounds:
            volume *= (high - low)
        return volume
