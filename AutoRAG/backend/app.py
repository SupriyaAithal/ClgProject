import os

os.environ["CHROMA_TELEMETRY_ENABLED"] = "false"

# Disable proxy settings for requests and urllib3
os.environ["HTTP_PROXY"] = ""
os.environ["HTTPS_PROXY"] = ""

from flask import Flask, jsonify, render_template
from flask_cors import CORS
from api.routes import create_routes
from logging_setup import setup_logging

# Import the blueprint
from api.routes import create_routes
from api.auth import auth_bp
from api.document_routes import document_bp

# Import the unified system routes
try:
    from api.unified_system_routes import unified_system_bp
except ImportError:
    print("Warning: unified_system_routes not available")
    unified_system_bp = None

# Import model comparison routes
try:
    from api.model_comparison_routes import model_comparison_bp
except ImportError:
    print("Warning: model_comparison_routes not available")
    model_comparison_bp = None

# Import synthetic dataset routes
try:
    from api.synthetic_dataset_routes import synthetic_dataset_bp
except ImportError:
    print("Warning: synthetic_dataset_routes not available")
    synthetic_dataset_bp = None

# Import RAG feature orchestration routes
try:
    import sys
    import os
    # Add AutoRAG to path
    AutoRAG_path = os.path.join(os.path.dirname(__file__), '..', '..', 'AutoRAG')
    sys.path.insert(0, AutoRAG_path)
    from api.feature_orchestration_routes import feature_orchestration_bp
except ImportError:
    print("Warning: feature_orchestration_routes not available")
    feature_orchestration_bp = None

def create_app():
    app = Flask(__name__)

    # Configure file upload limits
    app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size

    # Configure CORS (Flask/Jinja UI and API on same origin; adjust if you add a separate web origin)
    CORS(app, origins=['http://localhost:8888', 'http://127.0.0.1:8888'], supports_credentials=True)
    
    # Setup logging
    setup_logging(app)
    
    # Register blueprints
    app.register_blueprint(auth_bp, url_prefix='/api/auth')
    app.register_blueprint(document_bp, url_prefix='/api/documents')
    
    if unified_system_bp:
        app.register_blueprint(unified_system_bp, url_prefix='/api/unified')
    
    if model_comparison_bp:
        app.register_blueprint(model_comparison_bp, url_prefix='/api/model-comparison')
    
    if synthetic_dataset_bp:
        app.register_blueprint(synthetic_dataset_bp)
    
    if feature_orchestration_bp:
        app.register_blueprint(feature_orchestration_bp)
    
    # Create and register routes
    routes_bp = create_routes()
    app.register_blueprint(routes_bp)
    
    return app

app = create_app()

if __name__ == '__main__':
    app.run(debug=True, port=8888, host="0.0.0.0")