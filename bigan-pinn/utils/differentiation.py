import torch

def gradient(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Compute gradient of outputs with respect to inputs"""
    return torch.autograd.grad(
        outputs, 
        inputs, 
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True
    )[0]

def jacobian(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Compute Jacobian matrix"""
    jac = []
    for i in range(outputs.shape[1]):
        grad_i = gradient(outputs[:, i:i+1], inputs)
        jac.append(grad_i)
    return torch.stack(jac, dim=1)

def laplacian(scalar_field: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
    """Compute Laplacian of scalar field"""
    grad = gradient(scalar_field, coordinates)
    laplacian_val = 0.0
    for i in range(coordinates.shape[1]):
        grad_i = gradient(grad[:, i:i+1], coordinates)
        laplacian_val += grad_i[:, i]
    return laplacian_val.unsqueeze(1)
