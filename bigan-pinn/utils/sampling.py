import torch
import numpy as np

class CollocationSampler:
    """Samples collocation points for physics enforcement"""
    
    def __init__(self, domain_bounds: list, method: str = 'uniform'):
        self.domain_bounds = domain_bounds
        self.method = method
        self.dim = len(domain_bounds)
    
    def sample(self, n_points: int, device: str = 'cpu') -> torch.Tensor:
        """Sample collocation points"""
        if self.method == 'uniform':
            points = []
            for i, (low, high) in enumerate(self.domain_bounds):
                points.append(torch.rand(n_points, 1) * (high - low) + low)
            return torch.cat(points, dim=1).to(device)
        
        elif self.method == 'lhs':  # Latin Hypercube Sampling
            points = torch.rand(n_points, self.dim)
            for i in range(self.dim):
                low, high = self.domain_bounds[i]
                points[:, i] = points[:, i] * (high - low) + low
            return points.to(device)
        
        else:
            raise ValueError(f"Unknown sampling method: {self.method}")
    
    def sample_boundary(self, n_points_per_face: int, device: str = 'cpu') -> torch.Tensor:
        """Sample points on domain boundaries"""
        boundary_points = []
        
        for dim in range(self.dim):
            for boundary in [0, 1]:  # lower and upper boundaries
                points = []
                for d in range(self.dim):
                    if d == dim:
                        # Fixed boundary value
                        value = self.domain_bounds[d][boundary]
                        coord = torch.full((n_points_per_face, 1), value)
                    else:
                        # Random sampling in other dimensions
                        low, high = self.domain_bounds[d]
                        coord = torch.rand(n_points_per_face, 1) * (high - low) + low
                    points.append(coord)
                boundary_points.append(torch.cat(points, dim=1))
        
        return torch.cat(boundary_points, dim=0).to(device)
