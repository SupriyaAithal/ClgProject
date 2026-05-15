"""
REST API routes for the unified system.
Provides endpoints for integrated model comparison and document management.
"""

import os
import sys
import json
import logging
from typing import Dict, List, Optional, Any
from dataclasses import asdict
from pathlib import Path

# Add app/ directory to path to access modules
_current_dir = Path(__file__).parent
_project_root = _current_dir.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
if str(_project_root / 'app') not in sys.path:
    sys.path.insert(0, str(_project_root / 'app'))

from flask import Blueprint, request, jsonify, current_app
from werkzeug.utils import secure_filename

try:
    # Try app/ structure first
    from app.application.services.unified_system import UnifiedSystem, SystemConfig
except ImportError:
    # Fallback to root-level modules
    try:
        from unified_system import UnifiedSystem, SystemConfig
    except ImportError:
        # Last fallback - try AutoRAG prefix
        from AutoRAG.unified_system import UnifiedSystem, SystemConfig

# Create blueprint
unified_system_bp = Blueprint('unified_system', __name__, url_prefix='/api/unified-system')

# Configure logging
logger = logging.getLogger(__name__)

# Global unified system instance
unified_system = None

def get_unified_system() -> UnifiedSystem:
    """Get or create unified system instance."""
    global unified_system
    if unified_system is None:
        config = SystemConfig()
        unified_system = UnifiedSystem(config)
    return unified_system

@unified_system_bp.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint for unified system."""
    try:
        system = get_unified_system()
        status = system.get_system_status()
        return jsonify({
            'status': 'healthy',
            'service': 'unified_system',
            'version': status['system_version'],
            'system_status': status
        })
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return jsonify({
            'status': 'unhealthy',
            'error': str(e)
        }), 500

@unified_system_bp.route('/status', methods=['GET'])
def get_system_status():
    """Get detailed system status."""
    try:
        system = get_unified_system()
        status = system.get_system_status()
        return jsonify({
            'status': 'success',
            'data': status
        })
    except Exception as e:
        logger.error(f"Failed to get system status: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@unified_system_bp.route('/documents/add', methods=['POST'])
def add_documents():
    """
    Add documents to the unified system.
    
    Expected JSON payload:
    {
        "documents": [
            {
                "id": "doc1",
                "title": "Document Title",
                "content": "Document content...",
                "metadata": {...}
            }
        ],
        "chunking_strategy": "recursive"
    }
    
    Or multipart form data with files and JSON config.
    """
    try:
        system = get_unified_system()
        
        # Check if this is a multipart request with files
        if request.files:
            return _handle_multipart_document_upload(system)
        else:
            return _handle_json_document_upload(system)
    
    except Exception as e:
        logger.error(f"Document addition failed: {e}")
        return jsonify({
            'status': 'error',
            'message': f'Document addition failed: {str(e)}'
        }), 500

def _handle_json_document_upload(system: UnifiedSystem):
    """Handle JSON document upload."""
    data = request.get_json()
    
    if not data:
        return jsonify({
            'status': 'error',
            'message': 'No JSON data provided'
        }), 400
    
    if 'documents' not in data:
        return jsonify({
            'status': 'error',
            'message': 'Missing documents field'
        }), 400
    
    documents = data['documents']
    chunking_strategy = data.get('chunking_strategy', 'recursive')
    
    if not isinstance(documents, list):
        return jsonify({
            'status': 'error',
            'message': 'Documents must be a list'
        }), 400
    
    # Add documents
    results = system.add_documents(documents, chunking_strategy)
    
    return jsonify({
        'status': 'success',
        'results': results
    })

def _handle_multipart_document_upload(system: UnifiedSystem):
    """Handle multipart document upload."""
    # Get JSON configuration
    config_json = request.form.get('config', '{}')
    
    try:
        config = json.loads(config_json)
    except json.JSONDecodeError:
        return jsonify({
            'status': 'error',
            'message': 'Invalid JSON configuration'
        }), 400
    
    chunking_strategy = config.get('chunking_strategy', 'recursive')
    
    # Process uploaded files
    documents = []
    files = request.files.getlist('documents')
    
    if files:
        # Create permanent directory for uploaded files
        upload_dir = os.path.join(os.getcwd(), 'uploads')
        os.makedirs(upload_dir, exist_ok=True)
        
        for file in files:
            if file and file.filename:
                filename = secure_filename(file.filename)
                if not filename:
                    logger.warning("Skipping file with empty secure filename")
                    continue
                file_path = os.path.join(upload_dir, filename)
                if os.path.exists(file_path):
                    base_name, ext = os.path.splitext(filename)
                    counter = 1
                    while True:
                        candidate = os.path.join(upload_dir, f"{base_name}_{counter}{ext}")
                        if not os.path.exists(candidate):
                            file_path = candidate
                            break
                        counter += 1
                file.save(file_path)
                
                # Use DocumentManager to process the file properly
                try:
                    from ...infrastructure.docstore.document_manager import DocumentManager
                    doc_manager = DocumentManager()
                except ImportError:
                    try:
                        from app.infrastructure.docstore.document_manager import DocumentManager
                        doc_manager = DocumentManager()
                    except ImportError:
                        from ..document_manager import DocumentManager
                        doc_manager = DocumentManager()
                    
                    # Add document using the proper document manager
                    result = doc_manager.add_document(
                        file_path=file_path,
                        document_name=filename,
                        chunk_types=[chunking_strategy] if chunking_strategy != 'recursive' else ['recursive']
                    )
                    
                    if result.get('status') == 'success':
                        documents.append({
                            'id': filename,
                            'title': filename,
                            'content': f"Document processed: {filename}",
                            'source': 'uploaded_file',
                            'file_path': file_path,
                            'processing_result': result
                        })
                    else:
                        logger.warning(f"Failed to process file {filename}: {result.get('message', 'Unknown error')}")
                        # Document is preserved for manual management regardless of processing result
                        continue
                        
                except Exception as e:
                    logger.error(f"Failed to process file {filename}: {e}")
                    # Document is preserved for manual management regardless of processing result
                    continue
    
    if not documents:
        return jsonify({
            'status': 'error',
            'message': 'No valid documents found or processed'
        }), 400
    
    # Return successful processing results
    return jsonify({
        'status': 'success',
        'results': {
            'documents_processed': len(documents),
            'chunking_strategy': chunking_strategy,
            'processing_results': [doc.get('processing_result', {}) for doc in documents]
        }
    })

@unified_system_bp.route('/documents/remove', methods=['DELETE'])
def remove_documents():
    """
    Remove documents from the unified system.
    
    Expected JSON payload:
    {
        "document_ids": ["doc1", "doc2", "doc3"]
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'document_ids' not in data:
            return jsonify({
                'status': 'error',
                'message': 'Missing document_ids field'
            }), 400
        
        document_ids = data['document_ids']
        
        if not isinstance(document_ids, list):
            return jsonify({
                'status': 'error',
                'message': 'document_ids must be a list'
            }), 400
        
        system = get_unified_system()
        results = system.remove_documents(document_ids)
        
        return jsonify({
            'status': 'success',
            'results': results
        })
    
    except Exception as e:
        logger.error(f"Document removal failed: {e}")
        return jsonify({
            'status': 'error',
            'message': f'Document removal failed: {str(e)}'
        }), 500

@unified_system_bp.route('/documents/update', methods=['PUT'])
def update_documents():
    """
    Update documents in the unified system.
    
    Expected JSON payload:
    {
        "documents": [
            {
                "id": "doc1",
                "title": "Updated Title",
                "content": "Updated content...",
                "metadata": {...}
            }
        ]
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'documents' not in data:
            return jsonify({
                'status': 'error',
                'message': 'Missing documents field'
            }), 400
        
        documents = data['documents']
        
        if not isinstance(documents, list):
            return jsonify({
                'status': 'error',
                'message': 'Documents must be a list'
            }), 400
        
        system = get_unified_system()
        results = system.update_documents(documents)
        
        return jsonify({
            'status': 'success',
            'results': results
        })
    
    except Exception as e:
        logger.error(f"Document update failed: {e}")
        return jsonify({
            'status': 'error',
            'message': f'Document update failed: {str(e)}'
        }), 500

@unified_system_bp.route('/models/evaluate', methods=['POST'])
def evaluate_models():
    """
    Force model evaluation.
    
    Expected JSON payload:
    {
        "topic": "cancer immunotherapy",
        "base_models": ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-large-en-v1.5"]
    }
    """
    try:
        data = request.get_json() or {}
        
        topic = data.get('topic')
        base_models = data.get('base_models')
        
        system = get_unified_system()
        results = system.force_model_evaluation(topic, base_models)
        
        return jsonify({
            'status': 'success',
            'results': results
        })
    
    except Exception as e:
        logger.error(f"Model evaluation failed: {e}")
        return jsonify({
            'status': 'error',
            'message': f'Model evaluation failed: {str(e)}'
        }), 500

@unified_system_bp.route('/models/history', methods=['GET'])
def get_evaluation_history():
    """Get model evaluation history."""
    try:
        system = get_unified_system()
        history = system.get_evaluation_history()
        
        return jsonify({
            'status': 'success',
            'data': history
        })
    
    except Exception as e:
        logger.error(f"Failed to get evaluation history: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@unified_system_bp.route('/query', methods=['POST'])
def query_system():
    """
    Query the unified system.
    
    Expected JSON payload:
    {
        "query": "What are the latest cancer treatments?",
        "top_k": 5
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'query' not in data:
            return jsonify({
                'status': 'error',
                'message': 'Missing query field'
            }), 400
        
        query = data['query']
        top_k = data.get('top_k', 5)
        
        system = get_unified_system()
        results = system.query_system(query, top_k)
        
        return jsonify({
            'status': 'success',
            'results': results
        })
    
    except Exception as e:
        logger.error(f"Query failed: {e}")
        return jsonify({
            'status': 'error',
            'message': f'Query failed: {str(e)}'
        }), 500

@unified_system_bp.route('/interpretability/report', methods=['GET'])
def get_interpretability_report():
    """Get interpretability report for the system."""
    try:
        system = get_unified_system()
        report = system.get_interpretability_report()
        
        return jsonify({
            'status': 'success',
            'data': report
        })
    
    except Exception as e:
        logger.error(f"Failed to get interpretability report: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@unified_system_bp.route('/backup', methods=['POST'])
def create_backup():
    """Create system backup."""
    try:
        system = get_unified_system()
        system._create_backup()
        
        return jsonify({
            'status': 'success',
            'message': 'Backup created successfully'
        })
    
    except Exception as e:
        logger.error(f"Backup creation failed: {e}")
        return jsonify({
            'status': 'error',
            'message': f'Backup creation failed: {str(e)}'
        }), 500

@unified_system_bp.route('/config', methods=['GET', 'PUT'])
def manage_config():
    """Get or update system configuration."""
    try:
        system = get_unified_system()
        
        if request.method == 'GET':
            return jsonify({
                'status': 'success',
                'data': asdict(system.config)
            })
        
        elif request.method == 'PUT':
            data = request.get_json()
            
            if not data:
                return jsonify({
                    'status': 'error',
                    'message': 'No configuration data provided'
                }), 400
            
            # Update configuration (simplified - in practice, you'd want validation)
            for key, value in data.items():
                if hasattr(system.config, key):
                    setattr(system.config, key, value)
            
            return jsonify({
                'status': 'success',
                'message': 'Configuration updated successfully'
            })
    
    except Exception as e:
        logger.error(f"Configuration management failed: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@unified_system_bp.route('/reproducibility/info', methods=['GET'])
def get_reproducibility_info():
    """Get reproducibility information."""
    try:
        system = get_unified_system()
        
        if not system.config.enable_reproducibility:
            return jsonify({
                'status': 'error',
                'message': 'Reproducibility is disabled'
            }), 400
        
        # Load environment info
        env_file = system.reproducibility_dir / "environment.json"
        if env_file.exists():
            with open(env_file, 'r') as f:
                env_info = json.load(f)
        else:
            env_info = {'error': 'Environment info not found'}
        
        return jsonify({
            'status': 'success',
            'data': {
                'reproducibility_enabled': system.config.enable_reproducibility,
                'reproducibility_dir': str(system.reproducibility_dir),
                'environment_info': env_info
            }
        })
    
    except Exception as e:
        logger.error(f"Failed to get reproducibility info: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@unified_system_bp.route('/corpus/analyze', methods=['GET'])
def analyze_corpus():
    """Analyze current corpus."""
    try:
        system = get_unified_system()
        analysis = system._analyze_corpus()
        
        return jsonify({
            'status': 'success',
            'data': analysis
        })
    
    except Exception as e:
        logger.error(f"Corpus analysis failed: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@unified_system_bp.route('/performance/trends', methods=['GET'])
def get_performance_trends():
    """Get model performance trends."""
    try:
        system = get_unified_system()
        trends = system._analyze_performance_trends()
        
        return jsonify({
            'status': 'success',
            'data': trends
        })
    
    except Exception as e:
        logger.error(f"Performance trends analysis failed: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@unified_system_bp.route('/health/assess', methods=['GET'])
def assess_system_health():
    """Assess system health."""
    try:
        system = get_unified_system()
        health = system._assess_system_health()
        
        return jsonify({
            'status': 'success',
            'data': health
        })
    
    except Exception as e:
        logger.error(f"Health assessment failed: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@unified_system_bp.route('/reset', methods=['POST'])
def reset_system():
    """
    Reset the unified system (dangerous operation).
    
    Expected JSON payload:
    {
        "confirm": true
    }
    """
    try:
        data = request.get_json()
        
        if not data or not data.get('confirm'):
            return jsonify({
                'status': 'error',
                'message': 'Confirmation required for system reset'
            }), 400
        
        # This would reset the system state
        # In practice, you'd want to implement proper reset logic
        global unified_system
        unified_system = None
        
        return jsonify({
            'status': 'success',
            'message': 'System reset successfully'
        })
    
    except Exception as e:
        logger.error(f"System reset failed: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500 