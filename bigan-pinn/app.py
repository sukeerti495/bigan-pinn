from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import torch
import numpy as np
import pandas as pd
import io
import json
from typing import Optional
import matplotlib.pyplot as plt
import base64
from io import BytesIO

from config import Config
from models.hybrid import BiGAN_PINN_Hybrid
from physics.constraints import SimplePhysicsConstraint, WaveEquationConstraint
from training.trainer import BiGAN_PINN_Trainer
from utils.sampling import CollocationSampler

app = FastAPI(title="BiGAN-PINN API")

# CORS middleware to allow frontend connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables to store the model and trainer
model = None
trainer = None
current_config = None

class BiGAN_PINN_Manager:
    def __init__(self):
        self.model = None
        self.trainer = None
        self.config = None
    
    def initialize_model(self, config_dict: dict):
        """Initialize the BiGAN-PINN model with given configuration"""
        global model, trainer, current_config
        
        # Create config
        self.config = Config(
            input_dim=config_dict.get('input_dim', 2),
            latent_dim=config_dict.get('latent_dim', 16),
            batch_size=config_dict.get('batch_size', 16),
            num_epochs=config_dict.get('num_epochs', 100),
            lambda_physics=config_dict.get('lambda_physics', 1.0),
            mu_boundary=config_dict.get('mu_boundary', 1.0),
            mu_consistency=config_dict.get('mu_consistency', 0.1)
        )
        
        # Physics constraint
        physics_constraint = SimplePhysicsConstraint()
        
        # Initialize model
        self.model = BiGAN_PINN_Hybrid(
            input_dim=self.config.input_dim,
            latent_dim=self.config.latent_dim,
            physics_constraint=physics_constraint,
            config=self.config
        ).to(self.config.device)
        
        # Initialize trainer
        self.trainer = BiGAN_PINN_Trainer(self.model, self.config, self.config.device)
        
        # Update global references
        model = self.model
        trainer = self.trainer
        current_config = self.config
        
        return {"status": "Model initialized successfully"}
    
    def generate_samples(self, n_samples: int = 10):
        """Generate samples from the model"""
        if self.model is None:
            return {"error": "Model not initialized"}
        
        self.model.eval()
        with torch.no_grad():
            z = torch.randn(n_samples, self.config.latent_dim).to(self.config.device)
            generated_data = self.model.generator(z)
            
            # Convert to list for JSON serialization
            samples = generated_data.cpu().numpy().tolist()
            
        return {"samples": samples}
    
    def plot_generated_data(self, n_samples: int = 100):
        """Generate and plot samples, returning base64 image"""
        if self.model is None:
            return {"error": "Model not initialized"}
        
        self.model.eval()
        with torch.no_grad():
            z = torch.randn(n_samples, self.config.latent_dim).to(self.config.device)
            generated_data = self.model.generator(z)
            
            # Create plot
            plt.figure(figsize=(10, 6))
            if self.config.input_dim >= 2:
                data_np = generated_data.cpu().numpy()
                plt.scatter(data_np[:, 0], data_np[:, 1], alpha=0.6)
                plt.title("Generated Samples")
                plt.xlabel("Feature 1")
                plt.ylabel("Feature 2")
            else:
                plt.hist(generated_data.cpu().numpy(), bins=20)
                plt.title("Generated Data Distribution")
                plt.xlabel("Value")
                plt.ylabel("Frequency")
            
            # Convert plot to base64
            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            image_png = buffer.getvalue()
            buffer.close()
            
            plt.close()
            
            graphic = base64.b64encode(image_png).decode('utf-8')
            return {"image": f"data:image/png;base64,{graphic}"}

# Initialize manager
manager = BiGAN_PINN_Manager()

@app.get("/")
async def root():
    return {"message": "BiGAN-PINN API is running!"}

@app.post("/initialize")
async def initialize_model(
    latent_dim: int = Form(16),
    physics_weight: float = Form(1.0),
    boundary_weight: float = Form(1.0)
):
    """Initialize the BiGAN-PINN model with frontend parameters"""
    config_dict = {
        'latent_dim': latent_dim,
        'lambda_physics': physics_weight,
        'mu_boundary': boundary_weight,
        'input_dim': 2  # Default for visualization
    }
    
    result = manager.initialize_model(config_dict)
    return JSONResponse(content=result)

@app.post("/upload-data")
async def upload_data(file: UploadFile = File(...)):
    """Handle CSV data upload"""
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        # Basic validation
        if len(df.columns) < 2:
            return JSONResponse(
                content={"error": "CSV must have at least 2 columns for 2D data"},
                status_code=400
            )
        
        # Use first two columns for 2D visualization
        data = df.iloc[:, :2].values
        stats = {
            "rows": len(data),
            "columns": len(df.columns),
            "data_preview": data[:5].tolist()  # First 5 rows
        }
        
        return JSONResponse(content={
            "status": "File uploaded successfully",
            "stats": stats
        })
    
    except Exception as e:
        return JSONResponse(
            content={"error": f"Error processing file: {str(e)}"},
            status_code=500
        )

@app.get("/generate")
async def generate_samples(n_samples: int = 10):
    """Generate samples from the model"""
    result = manager.generate_samples(n_samples)
    return JSONResponse(content=result)

@app.get("/generate-plot")
async def generate_plot(n_samples: int = 100):
    """Generate samples and return as plot image"""
    result = manager.plot_generated_data(n_samples)
    return JSONResponse(content=result)

@app.get("/metrics")
async def get_metrics():
    """Get model evaluation metrics"""
    # For demo purposes - in real implementation, these would be calculated
    metrics = {
        "fid_improvement": 47.0,  # From Architecture document
        "physics_compliance": 98.0,
        "reconstruction_error": 2.0,
        "training_loss": trainer.history['total_loss'][-1] if trainer and trainer.history['total_loss'] else 0.0
    }
    return JSONResponse(content=metrics)

@app.get("/status")
async def get_status():
    """Get current model status"""
    status = {
        "initialized": model is not None,
        "latent_dim": current_config.latent_dim if current_config else None,
        "physics_weight": current_config.lambda_physics if current_config else None,
        "boundary_weight": current_config.mu_boundary if current_config else None
    }
    return JSONResponse(content=status)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
