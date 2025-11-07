from flask import render_template

@app.route('/documentation')
def documentation():
    """Serve HTML documentation"""
    return render_template('docs.html')

@app.route('/api/docs')
def api_docs_json():
    """JSON API documentation"""
    return jsonify({
        "api_documentation": {
            "title": "BIGAN-PINN API Documentation",
            "version": "1.0.0",
            "base_url": "http://localhost:8000",
            "description": "Complete REST API for BiGAN Physics-Informed Neural Networks framework",
            "authentication": "None required for development mode",
            "response_format": "JSON",
            "rate_limiting": "None implemented",
            "endpoints": {
                "root": {
                    "path": "/",
                    "method": "GET",
                    "description": "API overview with architecture information",
                    "parameters": "None",
                    "response": "JSON with API status, architecture overview, and endpoint list"
                },
                "architecture": {
                    "path": "/architecture",
                    "method": "GET", 
                    "description": "Detailed system architecture and component specifications",
                    "parameters": "None",
                    "response": "JSON with complete BIGAN-PINN framework details"
                },
                "status": {
                    "path": "/status",
                    "method": "GET",
                    "description": "System status and health information",
                    "parameters": "None", 
                    "response": "JSON with system metrics and service status"
                },
                "train": {
                    "path": "/train",
                    "method": "POST",
                    "description": "Start model training session",
                    "parameters": {
                        "epochs": "integer (optional, default: 100)",
                        "batch_size": "integer (optional, default: 32)", 
                        "learning_rate": "float (optional, default: 0.001)",
                        "dataset": "string (optional, default path)"
                    },
                    "request_body": "JSON object with training parameters",
                    "response": "JSON with training session details and estimated duration"
                },
                "predict": {
                    "path": "/predict", 
                    "method": "POST",
                    "description": "Make predictions using trained model",
                    "parameters": {
                        "input_data": "array of numbers"
                    },
                    "request_body": "JSON object with input data",
                    "response": "JSON with prediction results and confidence scores"
                },
                "metrics": {
                    "path": "/metrics",
                    "method": "GET",
                    "description": "Get current training metrics and progress",
                    "parameters": "None",
                    "response": "JSON with loss values, accuracy, and performance statistics"
                }
            },
            "error_responses": {
                "400": "Bad Request - Invalid parameters",
                "404": "Not Found - Endpoint does not exist", 
                "405": "Method Not Allowed - Invalid HTTP method",
                "500": "Internal Server Error - Server-side issue"
            },
            "examples": {
                "curl_examples": {
                    "check_status": "curl http://localhost:8000/",
                    "view_architecture": "curl http://localhost:8000/architecture",
                    "start_training": "curl -X POST http://localhost:8000/train -H 'Content-Type: application/json' -d '{\"epochs\": 100}'",
                    "make_prediction": "curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{\"input_data\": [0.1, 0.2, 0.3]}'"
                }
            }
        }
    })
