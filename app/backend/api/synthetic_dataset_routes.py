"""
API routes for synthetic dataset generation.
"""

import os
from flask import Blueprint, request, jsonify
from werkzeug.exceptions import BadRequest
from ..synthetic_dataset_generator import generate_synthetic_dataset

# Create blueprint
synthetic_dataset_bp = Blueprint('synthetic_dataset', __name__)

@synthetic_dataset_bp.route('/generate', methods=['POST'])
def generate_synthetic_dataset_endpoint():
    """
    Generate synthetic dataset from chunks.
    
    Request body:
    {
        "chunks_path": "/path/to/chunks.json",
        "output_dir": "/path/to/output/directory",
        "chunking_method": "semantic" | "recursive" | "propositional",
        "llm_model": "gpt-4o-mini",
        "max_tokens_per_batch": 1500,  # optional, default 1500
        "eval_size": 50  # optional, default 50
    }
    
    Returns:
    {
        "success": true,
        "message": "Generation completed successfully",
        "output_dir": "/path/to/generated/dataset"
    }
    """
    try:
        # Parse request data
        data = request.get_json()
        if not data:
            raise BadRequest("Request body must be JSON")
        
        # Required parameters
        chunks_path = data.get('chunks_path')
        output_dir = data.get('output_dir')
        chunking_method = data.get('chunking_method')
        llm_model = data.get('llm_model')
        
        if not all([chunks_path, output_dir, chunking_method, llm_model]):
            raise BadRequest("chunks_path, output_dir, chunking_method, and llm_model are required")
        
        # Validate chunking method
        valid_chunking_methods = ['semantic', 'recursive', 'propositional']
        if chunking_method not in valid_chunking_methods:
            raise BadRequest(f"Invalid chunking_method. Must be one of: {valid_chunking_methods}")
        
        # Optional parameters with defaults
        max_tokens_per_batch = data.get('max_tokens_per_batch', 1500)
        eval_size = data.get('eval_size', 50)
        
        # Validate numeric parameters
        if not isinstance(max_tokens_per_batch, int) or max_tokens_per_batch <= 0:
            raise BadRequest("max_tokens_per_batch must be a positive integer")
        if not isinstance(eval_size, int) or eval_size <= 0:
            raise BadRequest("eval_size must be a positive integer")
        
        # Ensure paths exist
        if not os.path.exists(chunks_path):
            raise BadRequest(f"Chunks file not found: {chunks_path}")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate dataset
        generate_synthetic_dataset(
            chunks_path=chunks_path,
            output_dir=output_dir,
            chunking_method=chunking_method,
            llm_model=llm_model,
            max_tokens_per_batch=max_tokens_per_batch,
            eval_size=eval_size
        )
        
        # Get the actual output directory (includes timestamp)
        output_dirs = [d for d in os.listdir(output_dir) 
                      if os.path.isdir(os.path.join(output_dir, d)) and 
                      d.startswith(f"{chunking_method}_")]
        latest_dir = sorted(output_dirs)[-1] if output_dirs else None
        actual_output_dir = os.path.join(output_dir, latest_dir) if latest_dir else output_dir
        
        return jsonify({
            "success": True,
            "message": "Synthetic dataset generation completed successfully",
            "output_dir": actual_output_dir
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500 