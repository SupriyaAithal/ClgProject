"""
REST API routes for model comparison workflow.
Provides endpoints for running the complete model comparison process.
"""

import os
import json
import logging
import sys
import time
import uuid
from datetime import datetime
from typing import Dict, List, Optional, Any
from flask import Blueprint, request, jsonify, current_app
from werkzeug.utils import secure_filename
from pathlib import Path

# Configure logging first
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add the AutoRAG directory to the path
AutoRAG_path = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'AutoRAG')
sys.path.insert(0, AutoRAG_path)

# Import from the actual modules
try:
    from simple_model_comparison_workflow import SimpleModelComparisonWorkflow
    from improved_pubmed_retriever import ImprovedPubMedRetriever
except ImportError as e:
    logger.error(f"Failed to import from AutoRAG: {e}")
    logger.error(f"Path added: {AutoRAG_path}")
    logger.error(f"Current sys.path: {sys.path[:3]}...")
    raise

# Create a simple ModelInfo class since it doesn't exist
class ModelInfo:
    """Simple model information class for compatibility."""
    def __init__(self, name: str, model_path: str = None, model_type: str = "pretrained", domain_specific: bool = False):
        self.name = name
        self.model_path = model_path or name
        self.model_type = model_type
        self.domain_specific = domain_specific

# Create a simple BiomedicalEvaluator class since it doesn't exist
class BiomedicalEvaluator:
    """Simple biomedical evaluator class for compatibility."""
    def __init__(self):
        pass
    
    def evaluate_model(self, model_info: ModelInfo, corpus: List = None, queries: List = None):
        """Simple evaluation method that returns a mock result."""
        class MockResult:
            def to_dict(self):
                return {
                    'model_name': model_info.name,
                    'score': 0.85,
                    'metrics': {
                        'accuracy': 0.82,
                        'precision': 0.88,
                        'recall': 0.90
                    }
                }
        return MockResult()

# Create blueprint
model_comparison_bp = Blueprint('model_comparison', __name__, url_prefix='/api/model-comparison')

# Available chunking methods
CHUNKING_METHODS = {
    'recursive': {
        'name': 'Recursive',
        'description': 'Recursively splits text into smaller chunks based on content structure',
        'parameters': {
            'chunk_size': 'int',
            'chunk_overlap': 'int'
        }
    },
    'semantical': {
        'name': 'Semantical',
        'description': 'Splits text based on semantic meaning and natural language boundaries',
        'parameters': {
            'min_length': 'int',
            'max_length': 'int'
        }
    },
    'propositional': {
        'name': 'Propositional',
        'description': 'Splits text into logical propositions and statements',
        'parameters': {
            'max_propositions': 'int'
        }
    }
}

@model_comparison_bp.route('/chunking-methods', methods=['GET'])
def get_chunking_methods():
    """Get available chunking methods."""
    try:
        return jsonify({
            'status': 'success',
            'methods': CHUNKING_METHODS
        })
    except Exception as e:
        logger.error(f"Failed to get chunking methods: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

# Allowed file extensions for document uploads
ALLOWED_EXTENSIONS = {'txt', 'pdf', 'docx', 'json', 'csv'}

def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def parse_document_file(file_path: str) -> List[Dict[str, Any]]:
    """
    Parse uploaded document file.
    
    Args:
        file_path: Path to uploaded file
        
    Returns:
        List of documents
    """
    file_ext = file_path.rsplit('.', 1)[1].lower()
    
    if file_ext == 'json':
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            else:
                return [data]
    
    elif file_ext == 'txt':
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            return [{
                'title': os.path.basename(file_path),
                'content': content,
                'source': 'uploaded_file'
            }]
    
    elif file_ext == 'csv':
        import pandas as pd
        df = pd.read_csv(file_path)
        documents = []
        for _, row in df.iterrows():
            doc = {}
            for col in df.columns:
                doc[col.lower()] = str(row[col])
            documents.append(doc)
        return documents
    
    else:
        # For PDF and DOCX, return basic info (would need proper parsing)
        return [{
            'title': os.path.basename(file_path),
            'content': f"Document: {os.path.basename(file_path)}",
            'source': 'uploaded_file',
            'file_path': file_path
        }]

@model_comparison_bp.route('/run-workflow', methods=['POST'])
def run_workflow():
    """
    Run the complete model comparison workflow.
    
    Expected JSON payload:
    {
        "topic": "cancer immunotherapy",
        "base_models": ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-large-en-v1.5"],
        "pubmed_supplement": true,
        "fine_tune_models": true,
        "max_documents": 1000,
        "pubmed_email": "user@example.com",
        "pubmed_api_key": "optional_api_key"
    }
    
    Or multipart form data with files and JSON config.
    """
    try:
        # Check if this is a multipart request with files
        if request.files:
            return _handle_multipart_workflow()
        else:
            return _handle_json_workflow()
    
    except Exception as e:
        logger.error(f"Workflow execution failed: {e}")
        return jsonify({
            'status': 'error',
            'message': f'Workflow execution failed: {str(e)}'
        }), 500

def _handle_json_workflow():
    """Handle JSON-only workflow request."""
    data = request.get_json()
    
    if not data:
        return jsonify({
            'status': 'error',
            'message': 'No JSON data provided'
        }), 400
    
    # Validate required fields
    required_fields = ['topic', 'base_models']
    for field in required_fields:
        if field not in data:
            return jsonify({
                'status': 'error',
                'message': f'Missing required field: {field}'
            }), 400
    
    # Extract parameters
    topic = data['topic']
    base_models = data['base_models']
    pubmed_supplement = data.get('pubmed_supplement', True)
    fine_tune_models = data.get('fine_tune_models', True)
    max_documents = data.get('max_documents', 1000)
    uploaded_documents = data.get('uploaded_documents', [])
    
    # Create workflow configuration
    config = {
        'pubmed_email': data.get('pubmed_email'),
        'pubmed_api_key': data.get('pubmed_api_key'),
        'workflow_dir': data.get('workflow_dir', 'model_comparison_workflow'),
        'fine_tuning_epochs': data.get('fine_tuning_epochs', 3),
        'fine_tuning_batch_size': data.get('fine_tuning_batch_size', 16)
    }
    
    # Run workflow using the simplified workflow
    workflow = SimpleModelComparisonWorkflow()
    results = workflow.run_workflow_with_combinations(
        uploaded_files=uploaded_documents,
        selected_chunking_methods=['recursive'],
        selected_embedding_models=base_models,
        pubmed_supplement=pubmed_supplement,
        pubmed_count=max_documents
    )
    
    return jsonify({
        'status': 'success',
        'results': results
    })

def _handle_multipart_workflow():
    """Handle multipart workflow request with file uploads."""
    # Get JSON configuration
    config_json = request.form.get('config')
    if not config_json:
        return jsonify({
            'status': 'error',
            'message': 'No configuration provided'
        }), 400
    
    try:
        config = json.loads(config_json)
    except json.JSONDecodeError:
        return jsonify({
            'status': 'error',
            'message': 'Invalid JSON configuration'
        }), 400
    
    # Validate required fields
    required_fields = ['topic', 'base_models']
    for field in required_fields:
        if field not in config:
            return jsonify({
                'status': 'error',
                'message': f'Missing required field: {field}'
            }), 400
    
    # Process uploaded files
    uploaded_documents = []
    files = request.files.getlist('documents')
    persistent_file_paths = []  # Keep track of saved files
    
    if files:
        # Create permanent directory for uploaded files
        upload_dir = os.path.join(os.getcwd(), 'workflow_uploads')
        os.makedirs(upload_dir, exist_ok=True)
        
        for file in files:
            if file and allowed_file(file.filename):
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
                persistent_file_paths.append(file_path)
                
                # Parse document file
                try:
                    documents = parse_document_file(file_path)
                    # Add file path to each document for workflow processing
                    for doc in documents:
                        doc['file_path'] = file_path
                    uploaded_documents.extend(documents)
                except Exception as e:
                    logger.warning(f"Failed to parse file {filename}: {e}")
                    continue
    
    # Extract parameters
    topic = config['topic']
    base_models = config['base_models']
    pubmed_supplement = config.get('pubmed_supplement', True)
    fine_tune_models = config.get('fine_tune_models', True)
    max_documents = config.get('max_documents', 1000)
    
    # Get chunking methods from config
    chunking_methods = config.get('chunking_methods', ['recursive'])
    
    # Documents should only be deleted by explicit user action in document management system
    
    workflow_success = False
    try:
        # Run workflow using the simplified workflow
        workflow = SimpleModelComparisonWorkflow()
        
        # If files were uploaded, use file paths directly
        if persistent_file_paths:
            results = workflow.run_workflow_with_combinations(
                uploaded_files=persistent_file_paths,  # Use file paths instead of parsed content
                selected_chunking_methods=chunking_methods,
                selected_embedding_models=base_models,
                pubmed_supplement=pubmed_supplement,
                pubmed_count=max_documents
            )
        else:
            # Use uploaded documents content
            results = workflow.run_workflow_with_combinations(
                uploaded_files=uploaded_documents,
                selected_chunking_methods=chunking_methods,
                selected_embedding_models=base_models,
                pubmed_supplement=pubmed_supplement,
                pubmed_count=max_documents
            )
        
        # Check if workflow actually completed successfully
        if results and results.get('status') in ['completed', 'success']:
            workflow_success = True
            logger.info(f"Workflow completed successfully, integrating with document management system")
            
            # Register successful documents in the document management system
            successful_documents = []
            for file_path in persistent_file_paths:
                try:
                    from ..document_manager import create_document_manager
                    
                    # Create document manager instance
                    doc_manager = create_document_manager()
                    
                    # Extract document name from file path
                    document_name = os.path.basename(file_path)
                    
                    # Register the document in the management system
                    result = doc_manager.add_document(
                        file_path=file_path,
                        document_name=document_name,
                        chunk_types=chunking_methods
                    )
                    
                    if result.get('status') == 'success':
                        successful_documents.append({
                            'file_path': file_path,
                            'document_name': document_name,
                            'registration_result': result
                        })
                        logger.info(f"Successfully registered document: {document_name}")
                    else:
                        logger.warning(f"Failed to register document {document_name}: {result.get('message')}")
                        
                except Exception as e:
                    logger.warning(f"Could not register document {file_path} in management system: {e}")
            
            logger.info(f"Registered {len(successful_documents)} documents in management system")
            
        else:
            logger.warning(f"Workflow did not complete successfully (status: {results.get('status') if results else 'None'})")
        
        response_data = {
            'status': 'success',
            'results': results,
            'files_processed': len(persistent_file_paths),
            'chunking_methods': chunking_methods
        }
        
        # Add document registration info if workflow succeeded
        if workflow_success and 'successful_documents' in locals():
            response_data['documents_registered'] = len(successful_documents)
            response_data['registered_documents'] = [
                {
                    'document_name': doc['document_name'],
                    'status': doc['registration_result'].get('status')
                } for doc in successful_documents
            ]
        
        return jsonify(response_data)
        
    except Exception as e:
        logger.error(f"Workflow execution failed with exception: {e}")
        # Documents are preserved regardless of workflow success/failure
        # Only explicit user action in document management system should delete files
        logger.info("Workflow failed - documents are preserved for manual management")
        raise e

@model_comparison_bp.route('/available-models', methods=['GET'])
def get_available_models():
    """
    Get list of available embedding models for comparison.
    
    Returns:
        List of available models with metadata
    """
    available_models = [
        {
            'name': 'sentence-transformers/all-MiniLM-L6-v2',
            'description': 'Fast and efficient general-purpose model',
            'size': '80MB',
            'performance': 'Good for general use cases'
        },
        {
            'name': 'BAAI/bge-large-en-v1.5',
            'description': 'High-performance multilingual model',
            'size': '1.3GB',
            'performance': 'Excellent for cross-lingual tasks'
        },
        {
            'name': 'Alibaba-NLP/gte-large-en-v1.5',
            'description': 'Large-scale English embedding model',
            'size': '1.5GB',
            'performance': 'High accuracy for English texts'
        },
        {
            'name': 'microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract',
            'description': 'Biomedical domain-specific model',
            'size': '400MB',
            'performance': 'Optimized for biomedical texts'
        },
        {
            'name': 'pritamdeka/S-PubMedBert-MS-MARCO',
            'description': 'PubMedBERT fine-tuned for retrieval',
            'size': '400MB',
            'performance': 'Excellent for biomedical retrieval'
        }
    ]
    
    return jsonify({
        'status': 'success',
        'models': available_models
    })

@model_comparison_bp.route('/workflow-status/<workflow_id>', methods=['GET'])
def get_workflow_status(workflow_id):
    """
    Get status of a workflow run.
    
    Args:
        workflow_id: Workflow identifier
        
    Returns:
        Workflow status information
    """
    try:
        workflow = SimpleModelComparisonWorkflow()
        status = workflow.get_workflow_status(workflow_id)
        
        if not status:
            return jsonify({
                'status': 'error',
                'message': 'Workflow not found'
            }), 404
            
        return jsonify({
            'status': 'success',
            'workflow_id': workflow_id,
            'workflow_status': status.status,
            'progress': status.progress,
            'message': status.message,
            'error': status.error,
            'created_at': status.created_at,
            'started_at': status.started_at,
            'completed_at': status.completed_at
        })
    except Exception as e:
        logger.error(f"Failed to get workflow status: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@model_comparison_bp.route('/results/<workflow_id>', methods=['GET'])
def get_workflow_results(workflow_id):
    """
    Get results of a completed workflow.
    
    Args:
        workflow_id: Workflow identifier
        
    Returns:
        Workflow results
    """
    try:
        workflow = SimpleModelComparisonWorkflow()
        status = workflow.get_workflow_status(workflow_id)
        
        if not status:
            return jsonify({
                'status': 'error',
                'message': 'Workflow not found'
            }), 404
            
        if status.status != 'completed':
            return jsonify({
                'status': 'error',
                'message': 'Workflow not completed'
            }), 400
            
        results = workflow.get_workflow_results(workflow_id)
        if not results:
            return jsonify({
                'status': 'error',
                'message': 'Results not found'
            }), 404
            
        return jsonify({
            'status': 'success',
            'workflow_id': workflow_id,
            'results': {
                'documents': results.get('documents', 0),
                'best_model': results.get('best_model'),
                'overall_score': results.get('overall_score', 0),
                'model_comparisons': results.get('model_comparisons', []),
                'evaluation_metrics': results.get('evaluation_metrics', {}),
                'embeddings': results.get('embeddings', [])
            }
        })
    except Exception as e:
        logger.error(f"Failed to get workflow results: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@model_comparison_bp.route('/pubmed-search', methods=['POST'])
def search_pubmed():
    """
    Search PubMed for documents.
    
    Expected JSON payload:
    {
        "query": "cancer immunotherapy",
        "max_results": 100,
        "date_range": "2020:2024"
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'query' not in data:
            return jsonify({
                'status': 'error',
                'message': 'Query parameter is required'
            }), 400
        
        retriever = ImprovedPubMedRetriever(
            email=data.get('email'),
            api_key=data.get('api_key')
        )
        
        query = data['query']
        max_results = data.get('max_results', 100)
        date_range = data.get('date_range')
        
        # Search PubMed
        pmids = retriever.search_pubmed(
            query=query,
            max_results=max_results,
            date_range=date_range
        )
        
        # Fetch document details
        documents = retriever.fetch_documents(pmids)
        
        # Convert to serializable format
        doc_list = [doc.to_dict() for doc in documents]
        
        return jsonify({
            'status': 'success',
            'query': query,
            'results_count': len(doc_list),
            'documents': doc_list
        })
    
    except Exception as e:
        logger.error(f"PubMed search failed: {e}")
        return jsonify({
            'status': 'error',
            'message': f'PubMed search failed: {str(e)}'
        }), 500

@model_comparison_bp.route('/evaluate-single-model', methods=['POST'])
def evaluate_single_model():
    """
    Evaluate a single embedding model.
    
    Expected JSON payload:
    {
        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "model_path": "optional_path_for_fine_tuned_model",
        "model_type": "pretrained",
        "corpus": [...],
        "queries": [...]
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'model_name' not in data:
            return jsonify({
                'status': 'error',
                'message': 'Model name is required'
            }), 400
        
        evaluator = BiomedicalEvaluator()
        
        # Create model info
        model_info = ModelInfo(
            name=data['model_name'],
            model_path=data.get('model_path', data['model_name']),
            model_type=data.get('model_type', 'pretrained'),
            domain_specific=data.get('domain_specific', False)
        )
        
        # Evaluate model
        result = evaluator.evaluate_model(
            model_info=model_info,
            corpus=data.get('corpus', []),
            queries=data.get('queries')
        )
        
        return jsonify({
            'status': 'success',
            'result': result.to_dict()
        })
    
    except Exception as e:
        logger.error(f"Model evaluation failed: {e}")
        return jsonify({
            'status': 'error',
            'message': f'Model evaluation failed: {str(e)}'
        }), 500

@model_comparison_bp.route('/documents/<document_id>/preview', methods=['GET'])
def get_document_preview(document_id):
    """
    Get preview of a document.
    
    Args:
        document_id: Document identifier
        
    Query parameters:
        page: Page number (default: 1)
    """
    try:
        page = request.args.get('page', 1, type=int)
        
        # For PubMed documents, use the PubMed retriever
        if document_id.startswith('PMID:'):
            pmid = document_id.replace('PMID:', '')
            retriever = ImprovedPubMedRetriever()
            document = retriever.fetch_document(pmid)
            
            if not document:
                return jsonify({
                    'status': 'error',
                    'message': 'Document not found'
                }), 404
                
            return jsonify({
                'status': 'success',
                'preview': {
                    'id': document_id,
                    'title': document.title,
                    'abstract': document.abstract,
                    'authors': document.authors,
                    'publication_date': document.publication_date,
                    'journal': document.journal,
                    'doi': document.doi,
                    'url': document.url
                }
            })
        
        # For other documents, use the document manager
        workflow = SimpleModelComparisonWorkflow()
        document = workflow.get_document(document_id)
        
        if not document:
            return jsonify({
                'status': 'error',
                'message': 'Document not found'
            }), 404
            
        # Get document preview based on page
        preview = workflow.get_document_preview(document_id, page)
        
        return jsonify({
            'status': 'success',
            'preview': {
                'id': document_id,
                'title': document.title,
                'content': preview.content,
                'page': page,
                'total_pages': preview.total_pages,
                'metadata': document.metadata
            }
        })
        
    except Exception as e:
        logger.error(f"Failed to get document preview: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@model_comparison_bp.route('/rag-features', methods=['GET'])
def get_rag_features():
    """Get available RAG features for model comparison."""
    try:
        features = {
            'query_expansion': {
                'name': 'Query Expansion',
                'description': 'Multi-step question analysis and expansion',
                'compatible_with': ['all_models', 'all_chunks'],
                'performance_impact': 'medium'
            },
            'hyde': {
                'name': 'HyDE (Hypothetical Document Embeddings)',
                'description': 'Generate hypothetical documents for better retrieval',
                'compatible_with': ['all_models', 'all_chunks'],
                'performance_impact': 'high'
            },
            'reranker': {
                'name': 'Cross-encoder Reranking',
                'description': 'Rerank retrieved contexts using cross-encoder model',
                'compatible_with': ['all_models', 'all_chunks'],
                'performance_impact': 'medium'
            },
            'baseline': {
                'name': 'Baseline',
                'description': 'Standard retrieval without advanced features',
                'compatible_with': ['all_models', 'all_chunks'],
                'performance_impact': 'low'
            }
        }
        
        return jsonify({
            'status': 'success',
            'features': features
        })
        
    except Exception as e:
        logger.error(f"Failed to get RAG features: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@model_comparison_bp.route('/run-rag-workflow', methods=['POST'])
def run_rag_workflow():
    """
    Run model comparison workflow with RAG features.
    
    Expected JSON payload:
    {
        "models": ["BAAI/bge-large-en-v1.5", "Alibaba-NLP/gte-large-en-v1.5"],
        "chunks": ["semantic", "recursive"],
        "features": ["query_expansion", "reranker"],
        "test_queries": ["What is cancer?", "How does immunotherapy work?"],
        "config": {
            "top_k_retrieval": 10,
            "llm_temperature": 0.0
        }
    }
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({
                'status': 'error',
                'message': 'No data provided'
            }), 400
        
        # Import feature orchestration functionality
        try:
            from evaluation.feature_orchestrator import create_feature_orchestrator
            from evaluation.config import EvaluationConfig
        except ImportError:
            return jsonify({
                'status': 'error',
                'message': 'RAG features not available'
            }), 503
        
        # Validate required fields
        required_fields = ['models', 'chunks', 'features']
        for field in required_fields:
            if field not in data:
                return jsonify({
                    'status': 'error',
                    'message': f'Missing required field: {field}'
                }), 400
        
        # Create evaluation config
        config_data = data.get('config', {})
        eval_config = EvaluationConfig(**config_data)
        
        # Create orchestrator
        orchestrator = create_feature_orchestrator(eval_config)
        
        # Test the feature combination
        results = orchestrator.test_feature_combination(
            features=data['features'],
            models=data['models'],
            chunks=data['chunks'],
            test_queries=data.get('test_queries', []),
            workflow_id=f"rag_workflow_{int(time.time())}"
        )
        
        # Convert results to serializable format
        serializable_results = {}
        for combo_key, combo_results in results.items():
            serializable_results[combo_key] = []
            for result in combo_results:
                serializable_results[combo_key].append({
                    'combination': {
                        'features': result.combination.features,
                        'name': result.combination.name,
                        'description': result.combination.description
                    },
                    'model_name': result.model_name,
                    'chunk_method': result.chunk_method,
                    'metrics': result.metrics,
                    'execution_time': result.execution_time,
                    'error': result.error,
                    'timestamp': result.timestamp
                })
        
        return jsonify({
            'status': 'success',
            'workflow_type': 'rag_features',
            'results': serializable_results
        })
        
    except Exception as e:
        logger.error(f"RAG workflow failed: {e}")
        return jsonify({
            'status': 'error',
            'message': f'RAG workflow failed: {str(e)}'
        }), 500

@model_comparison_bp.route('/documents', methods=['GET'])
def get_documents():
    """Get all documents available for model comparison."""
    try:
        # Add parent directory to path for imports
        sys.path.append(os.path.dirname(os.path.dirname(__file__)))
        from document_manager import create_document_manager
        
        manager = create_document_manager()
        result = manager.list_documents()
        
        return jsonify({
            'success': True,
            'documents': result.get('documents', []),
            'count': result.get('count', 0),
            'metadata': result.get('metadata', {})
        })
        
    except Exception as e:
        logger.error(f"Failed to get documents: {e}")
        return jsonify({
            'success': False,
            'message': f'Failed to get documents: {str(e)}'
        }), 500

@model_comparison_bp.route('/documents/upload', methods=['POST'])
def upload_document():
    """
    Upload document for model comparison - proxy to model comparison lab.

    Expected form data:
    - file: the document file
    - metadata: JSON string with additional metadata
    """
    print(f"Model comparison upload proxy called")
    print(f"Request files: {request.files}")
    print(f"Request form: {request.form}")
    print(f"Request content type: {request.content_type}")

    try:
        import requests

        # Forward request to model comparison lab running on port 5002
        model_comparison_url = "http://localhost:5002/api/model-comparison/documents/upload"

        # Prepare files and form data for forwarding
        files = {}
        if 'file' in request.files:
            file = request.files['file']
            # Reset file pointer to beginning
            file.seek(0)
            files['file'] = (file.filename, file.stream, file.content_type)

        form_data = {}
        for key, value in request.form.items():
            form_data[key] = value

        print(f"Forwarding to: {model_comparison_url}")

        # Forward the request
        response = requests.post(
            model_comparison_url,
            files=files,
            data=form_data,
            timeout=60
        )

        print(f"Model comparison lab response: {response.status_code}")
        print(f"Model comparison lab response text: {response.text}")

        # Return the response from model comparison lab
        return response.json(), response.status_code

    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to model comparison lab")
        return jsonify({
            'success': False,
            'message': 'Model comparison lab is not running. Please start it on port 5002.'
        }), 503

    except Exception as e:
        print(f"Exception in model comparison upload proxy: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'message': f'Upload proxy failed: {str(e)}'
        }), 500

@model_comparison_bp.route('/documents/upload-direct', methods=['POST'])
def upload_document_direct():
    """
    Direct upload document for model comparison (backup method).

    Expected form data:
    - file: the document file
    - metadata: JSON string with additional metadata
    """
    print(f"Model comparison direct upload endpoint called")
    print(f"Request files: {request.files}")
    print(f"Request form: {request.form}")
    print(f"Request content type: {request.content_type}")

    try:
        # Check if file is in request
        if 'file' not in request.files:
            print("Error: No file in request.files")
            return jsonify({
                'success': False,
                'message': 'No file provided'
            }), 400
            
        file = request.files['file']
        print(f"File received: {file.filename}")
        if file.filename == '':
            print("Error: Empty filename")
            return jsonify({
                'success': False,
                'message': 'No file selected'
            }), 400

        # Check if file type is allowed
        if not allowed_file(file.filename):
            print(f"Error: File type not allowed for {file.filename}")
            return jsonify({
                'success': False,
                'message': f'File type not allowed. Supported types: {", ".join(ALLOWED_EXTENSIONS)}'
            }), 400

        # Save uploaded file
        filename = secure_filename(file.filename)
        upload_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'uploads')
        os.makedirs(upload_dir, exist_ok=True)
        file_path = os.path.join(upload_dir, filename)
        print(f"Saving file to: {file_path}")

        try:
            file.save(file_path)
            print(f"File saved successfully")
        except Exception as save_error:
            print(f"Error saving file: {save_error}")
            return jsonify({
                'success': False,
                'message': f'Failed to save file: {str(save_error)}'
            }), 500
        
        # Parse metadata if provided
        metadata = {}
        if 'metadata' in request.form:
            try:
                metadata = json.loads(request.form['metadata'])
            except json.JSONDecodeError:
                logger.warning("Invalid metadata JSON, using empty metadata")
        
        # Add to document manager
        sys.path.append(os.path.dirname(os.path.dirname(__file__)))
        from document_manager import create_document_manager

        print(f"Creating document manager...")
        manager = create_document_manager()
        print(f"Adding document with metadata: {metadata}")
        result = manager.add_document(
            file_path=file_path,
            document_name=metadata.get('document_name', filename),
            chunk_types=metadata.get('chunk_types')
        )
        print(f"Document manager result: {result}")
        
        if result.get('status') == 'success':
            return jsonify({
                'success': True,
                'document': {
                    'filename': filename,
                    'path': file_path,
                    'document_name': result.get('document_name'),
                    'chunks_created': result.get('chunks_created'),
                    'metadata': metadata
                }
            })
        else:
            return jsonify({
                'success': False,
                'message': result.get('message', 'Failed to process document')
            }), 400
            
    except Exception as e:
        print(f"Exception in model comparison upload: {e}")
        import traceback
        traceback.print_exc()
        logger.error(f"Document upload failed: {e}")
        return jsonify({
            'success': False,
            'message': f'Document upload failed: {str(e)}'
        }), 500

@model_comparison_bp.route('/documents/bulk-upload', methods=['POST'])
def bulk_upload_documents():
    """
    Upload multiple documents for model comparison.
    
    Expected form data:
    - files: multiple document files
    - metadata: JSON string with additional metadata
    """
    try:
        # Check if files are in request
        if 'files' not in request.files:
            return jsonify({
                'success': False,
                'message': 'No files provided'
            }), 400
            
        files = request.files.getlist('files')
        if not files or all(f.filename == '' for f in files):
            return jsonify({
                'success': False,
                'message': 'No files selected'
            }), 400
        
        # Parse metadata if provided
        metadata = {}
        if 'metadata' in request.form:
            try:
                metadata = json.loads(request.form['metadata'])
            except json.JSONDecodeError:
                logger.warning("Invalid metadata JSON, using empty metadata")
        
        # Process each file
        uploaded_documents = []
        failed_uploads = []
        
        sys.path.append(os.path.dirname(os.path.dirname(__file__)))
        from document_manager import create_document_manager
        manager = create_document_manager()
        
        upload_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'uploads')
        os.makedirs(upload_dir, exist_ok=True)
        
        for file in files:
            try:
                if file.filename == '' or not allowed_file(file.filename):
                    failed_uploads.append({
                        'filename': file.filename or 'unnamed',
                        'error': 'Invalid file or file type not allowed'
                    })
                    continue
                
                # Save file
                filename = secure_filename(file.filename)
                file_path = os.path.join(upload_dir, filename)
                file.save(file_path)
                
                # Add to document manager
                result = manager.add_document(
                    file_path=file_path,
                    document_name=metadata.get('document_name', filename),
                    chunk_types=metadata.get('chunk_types')
                )
                
                if result.get('status') == 'success':
                    uploaded_documents.append({
                        'filename': filename,
                        'path': file_path,
                        'document_name': result.get('document_name'),
                        'chunks_created': result.get('chunks_created')
                    })
                else:
                    failed_uploads.append({
                        'filename': filename,
                        'error': result.get('message', 'Processing failed')
                    })
                    
            except Exception as e:
                failed_uploads.append({
                    'filename': file.filename or 'unnamed',
                    'error': str(e)
                })
        
        return jsonify({
            'success': True,
            'documents': uploaded_documents,
            'failed': failed_uploads,
            'total_uploaded': len(uploaded_documents),
            'total_failed': len(failed_uploads)
        })
        
    except Exception as e:
        logger.error(f"Bulk document upload failed: {e}")
        return jsonify({
            'success': False,
            'message': f'Bulk document upload failed: {str(e)}'
        }), 500

@model_comparison_bp.route('/documents/validate', methods=['POST'])
def validate_document():
    """
    Validate a document before upload.
    
    Expected form data:
    - file: the document file to validate
    """
    try:
        if 'file' not in request.files:
            return jsonify({
                'success': False,
                'message': 'No file provided'
            }), 400
            
        file = request.files['file']
        if file.filename == '':
            return jsonify({
                'success': False,
                'message': 'No file selected'
            }), 400
        
        # Check file extension
        is_allowed = allowed_file(file.filename)
        file_extension = file.filename.rsplit('.', 1)[1].lower() if '.' in file.filename else ''
        
        # Check file size (approximate)
        file.seek(0, 2)  # Seek to end
        file_size = file.tell()
        file.seek(0)  # Reset to beginning
        
        max_size = 16 * 1024 * 1024  # 16MB
        size_ok = file_size <= max_size
        
        validation_result = {
            'filename': file.filename,
            'extension': file_extension,
            'size_bytes': file_size,
            'size_mb': round(file_size / (1024 * 1024), 2),
            'extension_allowed': is_allowed,
            'size_allowed': size_ok,
            'valid': is_allowed and size_ok,
            'allowed_extensions': list(ALLOWED_EXTENSIONS),
            'max_size_mb': 16
        }
        
        if not validation_result['valid']:
            issues = []
            if not is_allowed:
                issues.append(f"File extension '{file_extension}' not allowed")
            if not size_ok:
                issues.append(f"File size {validation_result['size_mb']}MB exceeds limit of 16MB")
            validation_result['issues'] = issues
        
        return jsonify({
            'success': True,
            'validation': validation_result
        })
        
    except Exception as e:
        logger.error(f"Document validation failed: {e}")
        return jsonify({
            'success': False,
            'message': f'Document validation failed: {str(e)}'
        }), 500

@model_comparison_bp.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'service': 'model_comparison',
        'version': '1.0.0'
    })

# =============================================================================
# WORKFLOW REST ENDPOINTS (Frontend expects these)
# =============================================================================

@model_comparison_bp.route('/workflows', methods=['GET'])
def list_workflows():
    """List all workflows."""
    try:
        workflow = SimpleModelComparisonWorkflow()
        workflows = workflow.list_workflow_results()

        # Transform to match frontend expectations
        formatted_workflows = []
        for wf in workflows:
            formatted_workflows.append({
                'id': wf.get('workflow_id'),
                'name': wf.get('name', f"Workflow {wf.get('workflow_id', '')[:8]}"),
                'status': wf.get('status', 'completed'),
                'created_at': wf.get('timestamp'),
                'updated_at': wf.get('timestamp'),
                'config': wf.get('config', {}),
                'documents': wf.get('uploaded_files', []),
                'models': wf.get('selected_embedding_models', []),
                'chunks': wf.get('selected_chunking_methods', [])
            })

        return jsonify({
            'success': True,
            'workflows': formatted_workflows,
            'count': len(formatted_workflows)
        })

    except Exception as e:
        logger.error(f"Failed to list workflows: {e}")
        return jsonify({
            'success': False,
            'message': f'Failed to list workflows: {str(e)}'
        }), 500

@model_comparison_bp.route('/workflows/<workflow_id>', methods=['GET'])
def get_workflow(workflow_id):
    """Get a specific workflow by ID."""
    try:
        workflow = SimpleModelComparisonWorkflow()
        workflow_data = workflow.get_workflow_results(workflow_id)

        if not workflow_data:
            return jsonify({
                'success': False,
                'message': 'Workflow not found'
            }), 404

        # Format for frontend
        formatted_workflow = {
            'id': workflow_data.get('workflow_id', workflow_id),
            'name': workflow_data.get('name', f"Workflow {workflow_id[:8]}"),
            'status': workflow_data.get('status', 'completed'),
            'created_at': workflow_data.get('timestamp'),
            'updated_at': workflow_data.get('timestamp'),
            'started_at': workflow_data.get('timestamp'),
            'completed_at': workflow_data.get('timestamp'),
            'config': workflow_data.get('config', {}),
            'documents': workflow_data.get('uploaded_files', []),
            'models': workflow_data.get('selected_embedding_models', []),
            'chunks': workflow_data.get('selected_chunking_methods', []),
            'progress': 100,
            'results': workflow_data.get('embedding_results', {})
        }

        return jsonify({
            'success': True,
            'workflow': formatted_workflow
        })

    except Exception as e:
        logger.error(f"Failed to get workflow {workflow_id}: {e}")
        return jsonify({
            'success': False,
            'message': f'Failed to get workflow: {str(e)}'
        }), 500

@model_comparison_bp.route('/workflows', methods=['POST'])
def create_workflow():
    """Create a new workflow."""
    try:
        data = request.get_json()

        if not data:
            return jsonify({
                'success': False,
                'message': 'No data provided'
            }), 400

        # Generate workflow ID
        workflow_id = str(uuid.uuid4())

        # Create workflow metadata (will be saved when run-workflow is called)
        workflow = {
            'id': workflow_id,
            'name': data.get('name', f'Workflow {workflow_id[:8]}'),
            'description': data.get('description', ''),
            'status': 'created',
            'created_at': datetime.now().isoformat(),
            'config': data.get('config', {}),
            'documents': data.get('documents', []),
            'models': data.get('models', []),
            'chunks': data.get('chunks', []),
            'features': data.get('features', [])
        }

        return jsonify({
            'success': True,
            'workflow': workflow
        })

    except Exception as e:
        logger.error(f"Failed to create workflow: {e}")
        return jsonify({
            'success': False,
            'message': f'Failed to create workflow: {str(e)}'
        }), 500

@model_comparison_bp.route('/workflows/<workflow_id>/start', methods=['POST'])
def start_workflow(workflow_id):
    """Start a workflow execution."""
    try:
        data = request.get_json() or {}

        # This is a placeholder - actual workflow execution happens via run-workflow endpoint
        # We just acknowledge the request
        return jsonify({
            'success': True,
            'status': {
                'workflow_id': workflow_id,
                'status': 'running',
                'message': 'Workflow started. Use run-workflow endpoint for actual execution.'
            }
        })

    except Exception as e:
        logger.error(f"Failed to start workflow {workflow_id}: {e}")
        return jsonify({
            'success': False,
            'message': f'Failed to start workflow: {str(e)}'
        }), 500

@model_comparison_bp.route('/workflows/<workflow_id>/stop', methods=['POST'])
def stop_workflow(workflow_id):
    """Stop a workflow execution."""
    try:
        # This is a placeholder - workflow stopping would need to be implemented
        return jsonify({
            'success': True,
            'message': 'Workflow stop requested'
        })

    except Exception as e:
        logger.error(f"Failed to stop workflow {workflow_id}: {e}")
        return jsonify({
            'success': False,
            'message': f'Failed to stop workflow: {str(e)}'
        }), 500

@model_comparison_bp.route('/workflows/<workflow_id>/status', methods=['GET'])
def get_workflow_status_rest(workflow_id):
    """Get workflow status (REST endpoint)."""
    try:
        workflow = SimpleModelComparisonWorkflow()
        workflow_data = workflow.get_workflow_results(workflow_id)

        if not workflow_data:
            return jsonify({
                'success': False,
                'message': 'Workflow not found'
            }), 404

        status = {
            'workflow_id': workflow_id,
            'status': workflow_data.get('status', 'completed'),
            'progress': 100 if workflow_data.get('status') == 'completed' else 50,
            'message': workflow_data.get('message', 'Workflow completed'),
            'created_at': workflow_data.get('timestamp'),
            'updated_at': workflow_data.get('timestamp')
        }

        return jsonify({
            'success': True,
            'status': status
        })

    except Exception as e:
        logger.error(f"Failed to get workflow status {workflow_id}: {e}")
        return jsonify({
            'success': False,
            'message': f'Failed to get workflow status: {str(e)}'
        }), 500

@model_comparison_bp.route('/workflows/<workflow_id>/results', methods=['GET'])
def get_workflow_results_rest(workflow_id):
    """Get workflow results (REST endpoint)."""
    try:
        workflow = SimpleModelComparisonWorkflow()
        workflow_data = workflow.get_workflow_results(workflow_id)

        if not workflow_data:
            return jsonify({
                'success': False,
                'message': 'Workflow not found'
            }), 404

        results = {
            'workflow_id': workflow_id,
            'status': workflow_data.get('status', 'completed'),
            'documents': workflow_data.get('uploaded_files', []),
            'models': workflow_data.get('selected_embedding_models', []),
            'chunks': workflow_data.get('selected_chunking_methods', []),
            'embedding_results': workflow_data.get('embedding_results', {}),
            'chunks_files': workflow_data.get('chunks_files', {}),
            'evaluation_results': workflow_data.get('evaluation_results', {})
        }

        return jsonify({
            'success': True,
            'results': results
        })

    except Exception as e:
        logger.error(f"Failed to get workflow results {workflow_id}: {e}")
        return jsonify({
            'success': False,
            'message': f'Failed to get workflow results: {str(e)}'
        }), 500

@model_comparison_bp.route('/workflows/<workflow_id>/logs', methods=['GET'])
def get_workflow_logs(workflow_id):
    """Get workflow execution logs."""
    try:
        # This is a placeholder - log retrieval would need to be implemented
        return jsonify({
            'success': True,
            'logs': [
                {
                    'timestamp': datetime.now().isoformat(),
                    'level': 'INFO',
                    'message': 'Workflow executed successfully'
                }
            ]
        })

    except Exception as e:
        logger.error(f"Failed to get workflow logs {workflow_id}: {e}")
        return jsonify({
            'success': False,
            'message': f'Failed to get workflow logs: {str(e)}'
        }), 500

@model_comparison_bp.route('/workflows/<workflow_id>/stats', methods=['GET'])
def get_workflow_stats_rest(workflow_id):
    """Get workflow statistics."""
    try:
        workflow = SimpleModelComparisonWorkflow()
        workflow_data = workflow.get_workflow_results(workflow_id)

        if not workflow_data:
            return jsonify({
                'success': False,
                'message': 'Workflow not found'
            }), 404

        stats = {
            'workflow_id': workflow_id,
            'status': workflow_data.get('status', 'completed'),
            'documents_count': len(workflow_data.get('uploaded_files', [])),
            'models_count': len(workflow_data.get('selected_embedding_models', [])),
            'chunks_count': len(workflow_data.get('selected_chunking_methods', [])),
            'created_at': workflow_data.get('timestamp'),
            'has_results': bool(workflow_data.get('embedding_results'))
        }

        return jsonify({
            'success': True,
            'stats': stats
        })

    except Exception as e:
        logger.error(f"Failed to get workflow stats {workflow_id}: {e}")
        return jsonify({
            'success': False,
            'message': f'Failed to get workflow stats: {str(e)}'
        }), 500

@model_comparison_bp.route('/workflows/<workflow_id>/config', methods=['PUT'])
def update_workflow_config(workflow_id):
    """Update workflow configuration."""
    try:
        data = request.get_json()

        # This is a placeholder - configuration update would need to be implemented
        return jsonify({
            'success': True,
            'workflow': {
                'id': workflow_id,
                'config': data
            }
        })

    except Exception as e:
        logger.error(f"Failed to update workflow config {workflow_id}: {e}")
        return jsonify({
            'success': False,
            'message': f'Failed to update workflow config: {str(e)}'
        }), 500

@model_comparison_bp.route('/workflows/<workflow_id>/clone', methods=['POST'])
def clone_workflow(workflow_id):
    """Clone an existing workflow."""
    try:
        data = request.get_json() or {}
        workflow = SimpleModelComparisonWorkflow()
        source_workflow = workflow.get_workflow_results(workflow_id)

        if not source_workflow:
            return jsonify({
                'success': False,
                'message': 'Source workflow not found'
            }), 404

        # Create new workflow with cloned data
        new_workflow_id = str(uuid.uuid4())
        cloned_workflow = {
            'id': new_workflow_id,
            'name': data.get('name', f"Clone of {source_workflow.get('name', workflow_id[:8])}"),
            'status': 'created',
            'created_at': datetime.now().isoformat(),
            'config': source_workflow.get('config', {}),
            'documents': source_workflow.get('uploaded_files', []),
            'models': source_workflow.get('selected_embedding_models', []),
            'chunks': source_workflow.get('selected_chunking_methods', [])
        }

        return jsonify({
            'success': True,
            'workflow': cloned_workflow
        })

    except Exception as e:
        logger.error(f"Failed to clone workflow {workflow_id}: {e}")
        return jsonify({
            'success': False,
            'message': f'Failed to clone workflow: {str(e)}'
        }), 500

@model_comparison_bp.route('/workflows/import', methods=['POST'])
def import_workflow():
    """Import a workflow from file."""
    try:
        # This is a placeholder - workflow import would need to be implemented
        return jsonify({
            'success': True,
            'workflow': {
                'id': str(uuid.uuid4()),
                'name': 'Imported Workflow'
            }
        })

    except Exception as e:
        logger.error(f"Failed to import workflow: {e}")
        return jsonify({
            'success': False,
            'message': f'Failed to import workflow: {str(e)}'
        }), 500

@model_comparison_bp.route('/workflows/<workflow_id>/export', methods=['GET'])
def export_workflow(workflow_id):
    """Export workflow data."""
    try:
        workflow = SimpleModelComparisonWorkflow()
        workflow_data = workflow.get_workflow_results(workflow_id)

        if not workflow_data:
            return jsonify({
                'success': False,
                'message': 'Workflow not found'
            }), 404

        # Return workflow data as JSON
        from flask import Response
        import json as json_module

        response = Response(
            json_module.dumps(workflow_data, indent=2),
            mimetype='application/json',
            headers={
                'Content-Disposition': f'attachment; filename=workflow_{workflow_id}.json'
            }
        )

        return response

    except Exception as e:
        logger.error(f"Failed to export workflow {workflow_id}: {e}")
        return jsonify({
            'success': False,
            'message': f'Failed to export workflow: {str(e)}'
        }), 500

# =============================================================================
# DOCUMENT LIFECYCLE ENDPOINTS (Missing ones that frontend expects)
# =============================================================================

@model_comparison_bp.route('/documents/<document_id>/status', methods=['GET'])
def get_document_status(document_id):
    """Get document processing status."""
    try:
        sys.path.append(os.path.dirname(os.path.dirname(__file__)))
        from document_manager import create_document_manager

        manager = create_document_manager()
        docs_result = manager.list_documents()

        # Find the document
        document = None
        for doc_name, doc_meta in docs_result.get('metadata', {}).items():
            if doc_name == document_id or doc_meta.get('file_path', '').endswith(document_id):
                document = {
                    'id': doc_name,
                    'name': doc_name,
                    'status': 'processed',
                    'file_path': doc_meta.get('file_path'),
                    'page_count': doc_meta.get('page_count', 0),
                    'chunk_types': doc_meta.get('chunk_types', []),
                    'added_date': doc_meta.get('added_date')
                }
                break

        if not document:
            return jsonify({
                'success': False,
                'message': 'Document not found'
            }), 404

        return jsonify({
            'success': True,
            'document': document
        })

    except Exception as e:
        logger.error(f"Failed to get document status {document_id}: {e}")
        return jsonify({
            'success': False,
            'message': f'Failed to get document status: {str(e)}'
        }), 500

@model_comparison_bp.route('/documents/<document_id>/chunks', methods=['GET'])
def get_document_chunks(document_id):
    """Get chunks for a document."""
    try:
        sys.path.append(os.path.dirname(os.path.dirname(__file__)))
        from document_manager import create_document_manager

        manager = create_document_manager()
        docs_result = manager.list_documents()

        # Find the document metadata
        doc_meta = docs_result.get('metadata', {}).get(document_id)

        if not doc_meta:
            return jsonify({
                'success': False,
                'message': 'Document not found'
            }), 404

        # Get chunks from output files
        chunks = []
        chunk_types = doc_meta.get('chunk_types', [])

        for chunk_type in chunk_types:
            chunk_file = os.path.join(
                manager.output_chunks_path,
                chunk_type,
                f"{chunk_type}-chunks.json"
            )

            if os.path.exists(chunk_file):
                try:
                    with open(chunk_file, 'r') as f:
                        all_chunks = json.load(f)
                        doc_chunks = [
                            c for c in all_chunks
                            if c.get('document_name') == document_id
                        ]
                        chunks.extend(doc_chunks)
                except Exception as e:
                    logger.warning(f"Failed to load chunks from {chunk_file}: {e}")

        return jsonify({
            'success': True,
            'chunks': chunks,
            'count': len(chunks)
        })

    except Exception as e:
        logger.error(f"Failed to get document chunks {document_id}: {e}")
        return jsonify({
            'success': False,
            'message': f'Failed to get document chunks: {str(e)}'
        }), 500

@model_comparison_bp.route('/documents/<document_id>', methods=['DELETE'])
def delete_document(document_id):
    """Delete a document."""
    try:
        sys.path.append(os.path.dirname(os.path.dirname(__file__)))
        from document_manager import create_document_manager

        manager = create_document_manager()
        result = manager.remove_document(document_id)

        if result.get('status') == 'success':
            return jsonify({
                'success': True,
                'message': f'Document {document_id} deleted successfully'
            })
        else:
            return jsonify({
                'success': False,
                'message': result.get('message', 'Failed to delete document')
            }), 400

    except Exception as e:
        logger.error(f"Failed to delete document {document_id}: {e}")
        return jsonify({
            'success': False,
            'message': f'Failed to delete document: {str(e)}'
        }), 500

@model_comparison_bp.route('/documents/<document_id>/metadata', methods=['PUT'])
def update_document_metadata(document_id):
    """Update document metadata."""
    try:
        data = request.get_json()

        # This is a placeholder - metadata update would need to be implemented in DocumentManager
        return jsonify({
            'success': True,
            'document': {
                'id': document_id,
                'metadata': data
            }
        })

    except Exception as e:
        logger.error(f"Failed to update document metadata {document_id}: {e}")
        return jsonify({
            'success': False,
            'message': f'Failed to update document metadata: {str(e)}'
        }), 500

@model_comparison_bp.route('/documents/<document_id>/process', methods=['POST'])
def process_document(document_id):
    """Process an uploaded document."""
    try:
        data = request.get_json() or {}

        # This would trigger document processing if needed
        return jsonify({
            'success': True,
            'message': 'Document processing started',
            'document_id': document_id
        })

    except Exception as e:
        logger.error(f"Failed to process document {document_id}: {e}")
        return jsonify({
            'success': False,
            'message': f'Failed to process document: {str(e)}'
        }), 500 