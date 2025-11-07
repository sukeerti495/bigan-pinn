import torch
import numpy as np
from typing import Dict

class HybridLoss:
    """Enhanced hybrid loss function from Architecture document"""
    
    def __init__(self, lambda_physics: float = 0.4, mu_boundary: float = 0.2, 
                 mu_consistency: float = 0.1, schedule: str = 'constant'):
        self.lambda_physics = lambda_physics
        self.mu_boundary = mu_boundary
        self.mu_consistency = mu_consistency
        self.schedule = schedule
        self.current_step = 0
    
    def step(self):
        """Update step for scheduled weights"""
        self.current_step += 1
    
    def get_weights(self) -> Dict[str, float]:
        """Get current loss weights based on schedule"""
        if self.schedule == 'constant':
            return {
                'physics': self.lambda_physics,
                'boundary': self.mu_boundary,
                'consistency': self.mu_consistency
            }
        elif self.schedule == 'linear':
            # Gradually increase physics weight
            progress = min(1.0, self.current_step / 1000.0)
            physics_weight = self.lambda_physics * progress
            return {
                'physics': physics_weight,
                'boundary': self.mu_boundary,
                'consistency': self.mu_consistency
            }
        else:
            return {
                'physics': self.lambda_physics,
                'boundary': self.mu_boundary,
                'consistency': self.mu_consistency
            }
    
    def __call__(self, adversarial_loss: torch.Tensor, physics_loss: torch.Tensor, 
                 boundary_loss: torch.Tensor, consistency_loss: torch.Tensor) -> torch.Tensor:
        weights = self.get_weights()
        return (adversarial_loss + 
                weights['physics'] * physics_loss +
                weights['boundary'] * boundary_loss +
                weights['consistency'] * consistency_loss)

class AdaptiveLossBalancer:
    """Enhanced adaptive loss balancing for training stability"""
    
    def __init__(self, initial_weights: Dict[str, float], adaptation_rate: float = 0.01,
                 min_weight: float = 0.1, max_weight: float = 1.0):
        self.weights = initial_weights.copy()
        self.adaptation_rate = adaptation_rate
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.loss_history = {k: [] for k in initial_weights.keys()}
        self.smoothing_factor = 0.9
    
    def update_weights(self, current_losses: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Update loss weights based on current losses with smoothing"""
        # Update loss history with exponential smoothing
        for key in self.weights:
            current_loss = current_losses[key].item()
            if self.loss_history[key]:
                smoothed_loss = (self.smoothing_factor * self.loss_history[key][-1] + 
                               (1 - self.smoothing_factor) * current_loss)
            else:
                smoothed_loss = current_loss
            self.loss_history[key].append(smoothed_loss)
        
        # Calculate relative losses
        total_smoothed_loss = sum(self.loss_history[key][-1] for key in self.weights)
        
        if total_smoothed_loss > 0:
            for key in self.weights:
                loss_ratio = self.loss_history[key][-1] / total_smoothed_loss
                # Increase weight for components with higher relative loss
                new_weight = self.weights[key] * (1 + self.adaptation_rate * loss_ratio)
                # Apply bounds
                self.weights[key] = max(self.min_weight, min(self.max_weight, new_weight))
        
        # Normalize weights to maintain overall scale
        weight_sum = sum(self.weights.values())
        normalization = len(self.weights) / weight_sum if weight_sum > 0 else 1.0
        for key in self.weights:
            self.weights[key] *= normalization
        
        return self.weights.copy()
    
    def get_loss_ratios(self) -> Dict[str, float]:
        """Get current loss ratios for monitoring"""
        if not any(self.loss_history.values()):
            return {key: 1.0/len(self.weights) for key in self.weights}
        
        current_losses = {key: values[-1] if values else 1.0 
                         for key, values in self.loss_history.items()}
        total = sum(current_losses.values())
        return {key: loss/total if total > 0 else 1.0/len(self.weights) 
                for key, loss in current_losses.items()}
