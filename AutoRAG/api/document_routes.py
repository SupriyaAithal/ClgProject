import os
import sys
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
from typing import Dict, List

try:
    # Try app/ structure first
    from app.infrastructure.docstore.document_manager import DocumentManager, create_document_manager
except ImportError:
    # Fallback to root-level modules
    try:
        from document_manager import DocumentManager, create_document_manager
    except ImportError:
        # Last fallback - try AutoRAG prefix
        from AutoRAG.document_manager import DocumentManager, create_document_manager

# Create blueprint for document management routes
document_bp = Blueprint('documents', __name__, url_prefix='/api/documents')

# Global document manager instance
doc_manager = None

def get_document_manager() -> DocumentManager:
    """Get or create document manager instance."""
    global doc_manager
    if doc_manager is None:
        doc_manager = create_document_manager()
    return doc_manager

@document_bp.route('/add', methods=['POST'])
def add_document():
    """
    Add a new document to the vector database.

    Expected JSON payload:
    {
        "file_path": "/path/to/document.pdf",
        "document_name": "optional_name",
        "chunk_types": ["recursive", "semantical", "propositional"]  // optional
    }

    Or multipart/form-data with file upload:
    - file: the document file
    - document_name: optional name
    - chunk_types: comma-separated chunk types
    """
    print(f"Add document endpoint called. Request method: {request.method}")
    print(f"Request files: {request.files}")
    print(f"Request form: {request.form}")
    print(f"Request content type: {request.content_type}")

    try:
        manager = get_document_manager()
        
        # Handle file upload
        if 'file' in request.files:
            file = request.files['file']
            if file.filename == '':
                return jsonify({"error": "No file selected"}), 400
            
            # Save uploaded file
            filename = secure_filename(file.filename)
            # Use consistent uploads directory path inside app folder
            uploads_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'uploads'))
            os.makedirs(uploads_dir, exist_ok=True)
            upload_path = os.path.join(uploads_dir, filename)
            print(f"Saving uploaded file to: {upload_path}")  # Debug log
            file.save(upload_path)
            
            file_path = upload_path
            document_name = request.form.get('document_name', filename)
            chunk_types_str = request.form.get('chunk_types', '')
            chunk_types = [ct.strip() for ct in chunk_types_str.split(',') if ct.strip()] if chunk_types_str else None
            
        # Handle JSON payload
        else:
            data = request.get_json()
            if not data or 'file_path' not in data:
                return jsonify({"error": "file_path is required"}), 400
            
            file_path = data['file_path']
            document_name = data.get('document_name')
            chunk_types = data.get('chunk_types')
        
        # Validate file exists
        if not os.path.exists(file_path):
            return jsonify({"error": f"File not found: {file_path}"}), 404
        
        # Add document
        result = manager.add_document(file_path, document_name, chunk_types)
        
        if result['status'] == 'success':
            return jsonify(result), 200
        else:
            return jsonify(result), 400
            
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@document_bp.route('/remove/<document_name>', methods=['DELETE'])
def remove_document(document_name: str):
    """
    Remove a document from the vector database.
    
    Args:
        document_name: Name of the document to remove
    """
    try:
        manager = get_document_manager()
        result = manager.remove_document(document_name)
        
        if result['status'] == 'success':
            return jsonify(result), 200
        else:
            return jsonify(result), 404
            
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@document_bp.route('/update', methods=['PUT'])
def update_document():
    """
    Update an existing document in the vector database.
    
    Expected JSON payload:
    {
        "file_path": "/path/to/updated_document.pdf",
        "document_name": "optional_name"
    }
    
    Or multipart/form-data with file upload:
    - file: the updated document file
    - document_name: optional name
    """
    try:
        manager = get_document_manager()
        
        # Handle file upload
        if 'file' in request.files:
            file = request.files['file']
            if file.filename == '':
                return jsonify({"error": "No file selected"}), 400
            
            # Save uploaded file
            filename = secure_filename(file.filename)
            # Use consistent uploads directory path inside app folder
            uploads_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'uploads'))
            os.makedirs(uploads_dir, exist_ok=True)
            upload_path = os.path.join(uploads_dir, filename)
            print(f"Saving uploaded file to: {upload_path}")  # Debug log
            file.save(upload_path)
            
            file_path = upload_path
            document_name = request.form.get('document_name', filename)
            
        # Handle JSON payload
        else:
            data = request.get_json()
            if not data or 'file_path' not in data:
                return jsonify({"error": "file_path is required"}), 400
            
            file_path = data['file_path']
            document_name = data.get('document_name')
        
        # Validate file exists
        if not os.path.exists(file_path):
            return jsonify({"error": f"File not found: {file_path}"}), 404
        
        # Update document
        result = manager.update_document(file_path, document_name)
        
        return jsonify(result), 200
            
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@document_bp.route('/list', methods=['GET'])
def list_documents():
    """
    List all documents in the vector database.
    
    Query parameters:
    - detailed: if 'true', returns detailed metadata for each document
    """
    try:
        manager = get_document_manager()
        detailed = request.args.get('detailed', 'false').lower() == 'true'
        
        result = manager.list_documents()
        
        if not detailed:
            # Return just document names and count
            return jsonify({
                "documents": result["documents"],
                "count": result["count"]
            }), 200
        else:
            # Return full metadata
            return jsonify(result), 200
            
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@document_bp.route('/stats', methods=['GET'])
def get_collection_stats():
    """
    Get statistics about vector database collections.
    """
    try:
        manager = get_document_manager()
        result = manager.get_collection_stats()
        return jsonify(result), 200
            
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@document_bp.route('/cleanup', methods=['POST'])
def cleanup_orphaned_chunks():
    """
    Clean up orphaned chunks from vector database collections.
    These are chunks that exist in collections but don't have corresponding document metadata.
    """
    try:
        manager = get_document_manager()
        result = manager.cleanup_orphaned_chunks()
        return jsonify(result), 200
            
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@document_bp.route('/check/<document_name>', methods=['GET'])
def check_document_status(document_name: str):
    """
    Check if a document exists and get its metadata.
    
    Args:
        document_name: Name of the document to check
    """
    try:
        manager = get_document_manager()
        documents = manager.list_documents()
        
        if document_name in documents['metadata']:
            return jsonify({
                "exists": True,
                "metadata": documents['metadata'][document_name]
            }), 200
        else:
            return jsonify({
                "exists": False,
                "message": "Document not found"
            }), 404
            
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@document_bp.route('/batch/add', methods=['POST'])
def batch_add_documents():
    """
    Add multiple documents to the vector database in batch.
    
    Expected JSON payload:
    {
        "documents": [
            {
                "file_path": "/path/to/document1.pdf",
                "document_name": "optional_name1",
                "chunk_types": ["recursive", "semantical"]
            },
            {
                "file_path": "/path/to/document2.pdf",
                "document_name": "optional_name2"
            }
        ]
    }
    """
    try:
        data = request.get_json()
        if not data or 'documents' not in data:
            return jsonify({"error": "documents array is required"}), 400
        
        manager = get_document_manager()
        results = []
        
        for doc_info in data['documents']:
            if 'file_path' not in doc_info:
                results.append({
                    "file_path": doc_info.get('file_path', 'unknown'),
                    "status": "error",
                    "message": "file_path is required"
                })
                continue
            
            try:
                result = manager.add_document(
                    doc_info['file_path'],
                    doc_info.get('document_name'),
                    doc_info.get('chunk_types')
                )
                results.append({
                    "file_path": doc_info['file_path'],
                    **result
                })
            except Exception as e:
                results.append({
                    "file_path": doc_info['file_path'],
                    "status": "error",
                    "message": str(e)
                })
        
        # Calculate summary
        successful = sum(1 for r in results if r.get('status') == 'success')
        failed = len(results) - successful
        
        return jsonify({
            "summary": {
                "total": len(results),
                "successful": successful,
                "failed": failed
            },
            "results": results
        }), 200
            
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@document_bp.route('/batch/remove', methods=['DELETE'])
def batch_remove_documents():
    """
    Remove multiple documents from the vector database in batch.
    
    Expected JSON payload:
    {
        "document_names": ["doc1", "doc2", "doc3"]
    }
    """
    try:
        data = request.get_json()
        if not data or 'document_names' not in data:
            return jsonify({"error": "document_names array is required"}), 400
        
        manager = get_document_manager()
        results = []
        
        for doc_name in data['document_names']:
            try:
                result = manager.remove_document(doc_name)
                results.append({
                    "document_name": doc_name,
                    **result
                })
            except Exception as e:
                results.append({
                    "document_name": doc_name,
                    "status": "error",
                    "message": str(e)
                })
        
        # Calculate summary
        successful = sum(1 for r in results if r.get('status') == 'success')
        failed = len(results) - successful
        
        return jsonify({
            "summary": {
                "total": len(results),
                "successful": successful,
                "failed": failed
            },
            "results": results
        }), 200
            
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Error handlers
@document_bp.errorhandler(413)
def too_large(e):
    return jsonify({"error": "File too large"}), 413

@document_bp.errorhandler(400)
def bad_request(e):
    return jsonify({"error": "Bad request"}), 400

@document_bp.errorhandler(500)
def internal_error(e):
    return jsonify({"error": "Internal server error"}), 500 