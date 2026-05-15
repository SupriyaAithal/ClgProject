"""
Enhanced Document Management API Routes

This module provides comprehensive API endpoints for document management:
- List all documents with detailed information
- Get specific document details
- Remove documents (with cleanup)
- Replace documents (with reprocessing)
- System statistics and available options
"""

import os
import sys
import json
import logging
from typing import Dict, List, Any, Optional
from pathlib import Path
import tempfile
import uuid
from datetime import datetime

# Add app/ directory to path to access modules
_current_dir = Path(__file__).parent
_project_root = _current_dir.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
if str(_project_root / 'app') not in sys.path:
    sys.path.insert(0, str(_project_root / 'app'))

from flask import Blueprint, request, jsonify, current_app
from werkzeug.utils import secure_filename
from werkzeug.datastructures import FileStorage

try:
    # Try app/ structure first
    from app.infrastructure.docstore.enhanced_document_manager import (
        EnhancedDocumentManager,
        create_enhanced_document_manager
    )
    from app.infrastructure.parsing.unified_processor import UnifiedDocumentProcessor
    from app.shared.utils.workflow_paths import get_root
except ImportError:
    # Fallback to root-level modules
    try:
        from core.enhanced_document_manager import EnhancedDocumentManager, create_enhanced_document_manager
        from core.unified_processor import UnifiedDocumentProcessor
        from utils.workflow_paths import get_root
    except ImportError:
        # Last fallback - try AutoRAG prefix
        from AutoRAG.core.enhanced_document_manager import EnhancedDocumentManager, create_enhanced_document_manager
        from AutoRAG.core.unified_processor import UnifiedDocumentProcessor
        from AutoRAG.utils.workflow_paths import get_root

logger = logging.getLogger(__name__)

# Import vector database manager and workflow utilities
try:
    from AutoRAG.vector_db_manager import VectorDatabaseManager
    from AutoRAG.simple_model_comparison_workflow import SimpleModelComparisonWorkflow
except ImportError:
    try:
        from vector_db_manager import VectorDatabaseManager
        from simple_model_comparison_workflow import SimpleModelComparisonWorkflow
    except ImportError:
        VectorDatabaseManager = None
        SimpleModelComparisonWorkflow = None

# Create Blueprint
enhanced_document_bp = Blueprint('enhanced_documents', __name__, url_prefix='/api/enhanced-documents')

# Global document manager instance
document_manager = None
DEFAULT_WORKFLOW_ROOT = str(get_root(Path('./workflow_results')))


def get_document_manager() -> EnhancedDocumentManager:
    """Get or create enhanced document manager instance"""
    global document_manager
    if document_manager is None:
        # Use configuration from app if available
        base_output_dir = getattr(current_app, 'config', {}).get('WORKFLOW_OUTPUT_DIR', DEFAULT_WORKFLOW_ROOT)
        chroma_db_path = getattr(current_app, 'config', {}).get('CHROMA_DB_PATH', './simple_vector_db')
        uploads_dir = getattr(current_app, 'config', {}).get('UPLOADS_DIR', './simple_uploads')

        document_manager = create_enhanced_document_manager(
            base_output_dir=base_output_dir,
            chroma_db_path=chroma_db_path,
            uploads_dir=uploads_dir
        )

    return document_manager


def allowed_file(filename: str) -> bool:
    """Check if file extension is allowed"""
    allowed_extensions = {'pdf', 'docx', 'doc', 'txt'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions


@enhanced_document_bp.route('/list', methods=['GET'])
def list_documents():
    """
    List all documents in the system.
    
    Query parameters:
    - detailed: if 'true', returns detailed information for each document
    """
    try:
        detailed = request.args.get('detailed', 'false').lower() == 'true'
        doc_manager = get_document_manager()
        
        result = doc_manager.list_documents(detailed=detailed)
        
        return jsonify({
            'status': 'success',
            'data': result
        })
        
    except Exception as e:
        logger.error(f"Error listing documents: {e}")
        return jsonify({'error': str(e)}), 500


@enhanced_document_bp.route('/<document_id>', methods=['GET'])
def get_document_details(document_id: str):
    """Get detailed information about a specific document."""
    try:
        doc_manager = get_document_manager()
        result = doc_manager.get_document_details(document_id)
        
        if 'error' in result:
            return jsonify(result), 404
        
        return jsonify({
            'status': 'success',
            'data': result
        })
        
    except Exception as e:
        logger.error(f"Error getting document details: {e}")
        return jsonify({'error': str(e)}), 500


@enhanced_document_bp.route('/<document_id>/remove', methods=['DELETE'])
def remove_document(document_id: str):
    """Remove a document and all its associated data from the system."""
    try:
        doc_manager = get_document_manager()
        result = doc_manager.remove_document(document_id)
        
        if 'error' in result:
            return jsonify(result), 400
        
        return jsonify({
            'status': 'success',
            'data': result
        })
        
    except Exception as e:
        logger.error(f"Error removing document: {e}")
        return jsonify({'error': str(e)}), 500


@enhanced_document_bp.route('/<document_id>/replace', methods=['POST'])
def replace_document(document_id: str):
    """
    Replace a document with new content and reprocess it.

    Expects JSON payload:
    {
        "new_file": file upload (for uploaded documents),
        "new_pubmed_doc": {...} (for PubMed documents),
        "chunking_methods": ["recursive", "semantic", "propositional"],
        "embedding_models": ["gte-large", "bge-large", "pubmed-bert", "med-gte-hybrid"]
    }
    """
    try:
        doc_manager = get_document_manager()
        
        # Get current document details to determine source type
        current_doc = doc_manager.get_document_details(document_id)
        if 'error' in current_doc:
            return jsonify(current_doc), 404
        
        source_type = current_doc.get('source', 'unknown')
        
        # Parse request parameters
        chunking_methods = request.form.get('chunking_methods')
        embedding_models = request.form.get('embedding_models')
        
        if chunking_methods:
            try:
                chunking_methods = json.loads(chunking_methods)
            except json.JSONDecodeError:
                return jsonify({'error': 'Invalid chunking_methods JSON'}), 400
        
        if embedding_models:
            try:
                embedding_models = json.loads(embedding_models)
            except json.JSONDecodeError:
                return jsonify({'error': 'Invalid embedding_models JSON'}), 400
        
        new_file_path = None
        new_pubmed_doc = None
        
        if source_type == 'upload':
            # Handle file upload
            if 'new_file' not in request.files:
                return jsonify({'error': 'No new file provided for uploaded document replacement'}), 400
            
            file = request.files['new_file']
            if file.filename == '':
                return jsonify({'error': 'No file selected'}), 400
            
            if not allowed_file(file.filename):
                return jsonify({'error': 'File type not allowed'}), 400
            
            # Save uploaded file
            filename = secure_filename(file.filename)
            temp_dir = Path(tempfile.mkdtemp())
            file_path = temp_dir / filename
            file.save(str(file_path))
            new_file_path = str(file_path)
            
        elif source_type == 'pubmed':
            # Handle PubMed document
            new_pubmed_doc_str = request.form.get('new_pubmed_doc')
            if not new_pubmed_doc_str:
                return jsonify({'error': 'No new PubMed document provided'}), 400
            
            try:
                new_pubmed_doc = json.loads(new_pubmed_doc_str)
            except json.JSONDecodeError:
                return jsonify({'error': 'Invalid new_pubmed_doc JSON'}), 400
        
        # Replace the document
        result = doc_manager.replace_document(
            document_id=document_id,
            new_file_path=new_file_path,
            new_pubmed_doc=new_pubmed_doc,
            chunking_methods=chunking_methods,
            embedding_models=embedding_models
        )
        
        if 'error' in result:
            return jsonify(result), 400
        
        return jsonify({
            'status': 'success',
            'data': result
        })
        
    except Exception as e:
        logger.error(f"Error replacing document: {e}")
        return jsonify({'error': str(e)}), 500


@enhanced_document_bp.route('/options', methods=['GET'])
def get_available_options():
    """Get available chunking methods and embedding models."""
    try:
        doc_manager = get_document_manager()
        options = doc_manager.get_available_options()
        
        return jsonify({
            'status': 'success',
            'data': options
        })
        
    except Exception as e:
        logger.error(f"Error getting available options: {e}")
        return jsonify({'error': str(e)}), 500


@enhanced_document_bp.route('/stats', methods=['GET'])
def get_system_stats():
    """Get system statistics."""
    try:
        doc_manager = get_document_manager()
        stats = doc_manager.get_system_stats()
        
        return jsonify({
            'status': 'success',
            'data': stats
        })
        
    except Exception as e:
        logger.error(f"Error getting system stats: {e}")
        return jsonify({'error': str(e)}), 500


@enhanced_document_bp.route('/pubmed/search', methods=['POST'])
def search_pubmed():
    """
    Search PubMed for document replacement.
    
    Expects JSON:
    - query: Search query string
    - count: Number of documents to return (default: 10)
    - search_field: Search field (default: "Title/Abstract")
    - date_range: Date range filter (optional)
    """
    try:
        data = request.get_json()
        
        if not data or 'query' not in data:
            return jsonify({'error': 'Search query is required'}), 400
        
        query = data['query'].strip()
        if not query:
            return jsonify({'error': 'Search query cannot be empty'}), 400
        
        count = data.get('count', 10)
        search_field = data.get('search_field', 'Title/Abstract')
        date_range = data.get('date_range', '').strip() or None
        
        logger.info(f"PubMed search: {query}, count: {count}, field: {search_field}")
        
        # Create document processor for PubMed search
        doc_processor = UnifiedDocumentProcessor()
        
        # Search PubMed
        results = doc_processor.search_pubmed(
            query=query,
            count=count,
            search_field=search_field,
            date_range=date_range
        )
        
        logger.info(f"Found {len(results)} PubMed documents")
        
        return jsonify({
            'status': 'success',
            'data': {
                'results': results,
                'query': query,
                'count': len(results),
                'search_field': search_field
            }
        })
        
    except Exception as e:
        logger.error(f"PubMed search error: {e}")
        return jsonify({'error': str(e)}), 500


@enhanced_document_bp.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    try:
        doc_manager = get_document_manager()
        stats = doc_manager.get_system_stats()
        
        return jsonify({
            'status': 'healthy',
            'total_documents': stats['total_documents'],
            'timestamp': str(datetime.now())
        })
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return jsonify({
            'status': 'unhealthy',
            'error': str(e)
        }), 500


@enhanced_document_bp.route('/add-to-workflow', methods=['POST'])
def add_documents_to_workflow():
    """
    Add new documents to an existing workflow.

    The system will automatically use the same chunking methods and embedding models
    that were used when the workflow was originally created.

    Expects form data:
    - workflow_id: ID of the existing workflow to add documents to
    - files: One or more files to upload

    Returns:
    - success: Whether the operation succeeded
    - workflow_id: The workflow ID
    - added_documents: List of documents that were added
    - settings_used: The chunking methods and embedding models used
    """
    try:
        if VectorDatabaseManager is None or SimpleModelComparisonWorkflow is None:
            return jsonify({
                'error': 'Required modules not available (VectorDatabaseManager or SimpleModelComparisonWorkflow)'
            }), 500

        # Get workflow ID from form data
        workflow_id = request.form.get('workflow_id')
        if not workflow_id:
            return jsonify({'error': 'workflow_id is required'}), 400

        # Get workflow configuration
        chroma_db_path = getattr(current_app, 'config', {}).get('CHROMA_DB_PATH', './simple_vector_db')
        workflow_output_dir = getattr(current_app, 'config', {}).get('WORKFLOW_OUTPUT_DIR', DEFAULT_WORKFLOW_ROOT)

        # Initialize workflow manager to get workflow settings
        workflow_manager = SimpleModelComparisonWorkflow(output_dir=workflow_output_dir, vector_db_path=chroma_db_path)
        workflow_results = workflow_manager.get_workflow_results(workflow_id)

        if not workflow_results:
            return jsonify({'error': f'Workflow {workflow_id} not found'}), 404

        # Extract original workflow settings
        chunking_methods = (
            workflow_results.get("chunking_methods")
            or workflow_results.get("selected_chunking_methods")
            or []
        )
        embedding_models = (
            workflow_results.get("embedding_models")
            or workflow_results.get("selected_embedding_models")
            or []
        )

        if not chunking_methods:
            return jsonify({
                'error': 'Could not determine chunking methods from workflow. Workflow may be incomplete.'
            }), 400

        if not embedding_models:
            return jsonify({
                'error': 'Could not determine embedding models from workflow. Workflow may be incomplete.'
            }), 400

        # Get uploaded files
        if 'files' not in request.files:
            return jsonify({'error': 'No files provided'}), 400

        files = request.files.getlist('files')
        if not files or files[0].filename == '':
            return jsonify({'error': 'No files selected'}), 400

        # Save uploaded files to temp directory
        temp_dir = Path(tempfile.mkdtemp())
        saved_files = []

        for file in files:
            if file and file.filename and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                file_path = temp_dir / filename
                file.save(str(file_path))
                saved_files.append(str(file_path))
            elif file and file.filename:
                logger.warning(f"Skipping file with disallowed extension: {file.filename}")

        if not saved_files:
            return jsonify({'error': 'No valid files to process'}), 400

        # Initialize vector DB manager
        vector_db = VectorDatabaseManager(chroma_db_path)

        # Analyze documents for reuse (check if they already exist)
        analysis = vector_db.analyze_documents_for_reuse(
            file_paths=saved_files,
            requested_chunking_methods=chunking_methods,
            requested_embedding_models=embedding_models
        )

        # Check for version conflicts
        version_conflicts = [n for n in analysis.get("notifications", []) if n.get("action_type") == "version_conflict"]
        if version_conflicts:
            return jsonify({
                'success': False,
                'error': 'Version conflicts detected',
                'notifications': analysis.get("notifications", []),
                'summary': analysis.get("summary", {}),
                'message': 'Some documents have different content than existing versions. Use Document Management to replace them.'
            }), 409  # Conflict status

        # Process new documents
        doc_manager = get_document_manager()
        added_documents = []

        for file_path in saved_files:
            try:
                # Process the document using the workflow's settings
                result = doc_manager.add_document(
                    file_path=file_path,
                    workflow_id=workflow_id,
                    chunking_methods=chunking_methods,
                    embedding_models=embedding_models
                )

                if result and result.get("success"):
                    doc_id = result.get("document_id")
                    if doc_id:
                        # Link document to workflow
                        vector_db.link_document_to_workflow(doc_id, workflow_id)
                        added_documents.append({
                            "document_id": doc_id,
                            "filename": Path(file_path).name,
                            "status": "added"
                        })
                else:
                    added_documents.append({
                        "filename": Path(file_path).name,
                        "status": "failed",
                        "error": result.get("error", "Unknown error") if result else "Processing failed"
                    })

            except Exception as e:
                logger.error(f"Error processing file {file_path}: {e}")
                added_documents.append({
                    "filename": Path(file_path).name,
                    "status": "failed",
                    "error": str(e)
                })

        # Clean up temp directory
        try:
            import shutil
            shutil.rmtree(temp_dir)
        except Exception as e:
            logger.warning(f"Failed to clean up temp directory: {e}")

        # Determine overall success
        successful = [d for d in added_documents if d.get("status") == "added"]
        failed = [d for d in added_documents if d.get("status") == "failed"]

        return jsonify({
            'success': len(successful) > 0,
            'workflow_id': workflow_id,
            'added_documents': added_documents,
            'settings_used': {
                'chunking_methods': chunking_methods,
                'embedding_models': embedding_models
            },
            'summary': {
                'total': len(added_documents),
                'successful': len(successful),
                'failed': len(failed)
            }
        })

    except Exception as e:
        logger.error(f"Error adding documents to workflow: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return jsonify({'error': str(e)}), 500


@enhanced_document_bp.route('/workflows', methods=['GET'])
def list_workflows_for_document_add():
    """
    List all workflows that documents can be added to.

    Returns a list of workflows with their IDs, names, and settings.
    """
    try:
        if SimpleModelComparisonWorkflow is None:
            return jsonify({'error': 'SimpleModelComparisonWorkflow not available'}), 500

        chroma_db_path = getattr(current_app, 'config', {}).get('CHROMA_DB_PATH', './simple_vector_db')
        workflow_output_dir = getattr(current_app, 'config', {}).get('WORKFLOW_OUTPUT_DIR', DEFAULT_WORKFLOW_ROOT)

        workflow_manager = SimpleModelComparisonWorkflow(output_dir=workflow_output_dir, vector_db_path=chroma_db_path)
        all_results = workflow_manager.get_all_workflow_results()

        workflows = []
        for result in all_results:
            workflow_id = result.get("workflow_id")
            if workflow_id:
                chunking_methods = (
                    result.get("chunking_methods")
                    or result.get("selected_chunking_methods")
                    or []
                )
                embedding_models = (
                    result.get("embedding_models")
                    or result.get("selected_embedding_models")
                    or []
                )

                workflows.append({
                    "workflow_id": workflow_id,
                    "topic": result.get("topic", result.get("research_topic", "Unknown")),
                    "timestamp": result.get("timestamp", ""),
                    "status": result.get("status", "unknown"),
                    "chunking_methods": chunking_methods,
                    "embedding_models": embedding_models,
                    "document_count": len(result.get("documents", []))
                })

        return jsonify({
            'success': True,
            'workflows': workflows
        })

    except Exception as e:
        logger.error(f"Error listing workflows: {e}")
        return jsonify({'error': str(e)}), 500


# Error handlers
@enhanced_document_bp.errorhandler(400)
def bad_request(error):
    return jsonify({'error': 'Bad request'}), 400


@enhanced_document_bp.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Not found'}), 404


@enhanced_document_bp.errorhandler(500)
def internal_error(error):
    logger.error(f"Internal error: {error}")
    return jsonify({'error': 'Internal server error'}), 500
