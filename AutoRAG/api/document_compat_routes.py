"""
Legacy document management routes that adapt the enhanced document API
responses to the expectations of the existing frontend.
"""

import json
import logging
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from flask import Blueprint, jsonify, request
from werkzeug.utils import secure_filename

try:
    from . import enhanced_document_routes as enhanced_routes
except ImportError:  # pragma: no cover - fallback for script execution
    import enhanced_document_routes as enhanced_routes  # type: ignore

logger = logging.getLogger(__name__)

document_compat_bp = Blueprint('document_compat', __name__, url_prefix='/api/documents')


def _get_document_manager():
    """Reuse the enhanced document manager instance."""
    return enhanced_routes.get_document_manager()


def _transform_document(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Transform enhanced document metadata to the legacy frontend shape."""
    workflow_id = doc.get('workflow_id') or ''
    processed_at = doc.get('last_updated') or doc.get('added_date')
    filename = doc.get('document_name') or doc.get('title') or doc.get('document_id')

    return {
        'id': doc.get('document_id') or doc.get('document_name'),
        'document_id': doc.get('document_id'),
        'filename': filename,
        'document_name': doc.get('document_name'),
        'source': doc.get('source', 'unknown'),
        'title': doc.get('title') or doc.get('document_name'),
        'pmid': doc.get('pmid'),
        'journal': doc.get('journal'),
        'authors': doc.get('authors', []),
        'processed_at': processed_at,
        'added_date': doc.get('added_date'),
        'workflow_id': workflow_id,
        'workflow_id_short': workflow_id[:8] if workflow_id else '',
        'status': doc.get('status', 'unknown'),
        'chunking_methods': doc.get('chunking_methods', []),
        'embedding_models': doc.get('embedding_models', []),
        'total_chunks': doc.get('total_chunks', 0),
        'total_embeddings': doc.get('total_embeddings', 0),
        'chunks_by_method': doc.get('chunks_by_method', {}),
        'embeddings_by_model': doc.get('embeddings_by_model', {}),
        'chroma_collections': doc.get('chroma_collections', {}),
        'file_path': doc.get('file_path'),
        'file_size': doc.get('file_size'),
    }


@document_compat_bp.route('', methods=['GET'])
def legacy_list_documents():
    """Return documents in the format expected by the legacy frontend."""
    try:
        manager = _get_document_manager()
        detailed_docs = manager.list_documents(detailed=True)
        transformed = [_transform_document(doc) for doc in detailed_docs.get('documents', [])]

        response = {
            'documents': transformed,
            'count': detailed_docs.get('count', len(transformed)),
            'total_chunks': detailed_docs.get('total_chunks', 0),
            'total_embeddings': detailed_docs.get('total_embeddings', 0),
            'last_updated': detailed_docs.get('last_updated', ''),
        }
        return jsonify(response)
    except Exception as exc:  # pragma: no cover - defensive logging
        logger.exception("Legacy document list failed: %s", exc)
        return jsonify({'error': str(exc)}), 500


@document_compat_bp.route('/stats', methods=['GET'])
def legacy_document_stats():
    """Expose document statistics without the enhanced API wrapper."""
    try:
        manager = _get_document_manager()
        stats = manager.get_system_stats()
        return jsonify(stats)
    except Exception as exc:  # pragma: no cover - defensive logging
        logger.exception("Legacy document stats failed: %s", exc)
        return jsonify({'error': str(exc)}), 500


@document_compat_bp.route('/<document_id>/workflows', methods=['GET'])
def legacy_document_workflows(document_id: str):
    """Return the workflows associated with a document (legacy shape)."""
    manager = _get_document_manager()
    details = manager.get_document_details(document_id)
    if 'error' in details:
        return jsonify({'error': details['error']}), 404

    workflow_id = details.get('workflow_id')
    workflows: List[str] = [workflow_id] if workflow_id else []
    return jsonify({
        'document_id': document_id,
        'workflows': workflows,
    })


@document_compat_bp.route('/<document_id>', methods=['DELETE'])
def legacy_delete_document(document_id: str):
    """Delete a document using the enhanced manager but legacy response."""
    manager = _get_document_manager()
    result = manager.remove_document(document_id)

    if 'error' in result:
        status_code = 404 if 'not found' in result['error'].lower() else 400
        return jsonify({'error': result['error']}), status_code

    # Delete workflows with no remaining documents (runs before response so workflow list is consistent)
    if result.get("workflows_marked_for_deletion"):
        try:
            from AutoRAG.api.scientist_routes import _async_cleanup_marked_workflows
            _async_cleanup_marked_workflows()
            logger.info(f"Cleaned up marked workflows: {result.get('workflows_marked_for_deletion')}")
        except Exception as e:
            logger.error(f"Failed to cleanup marked workflows: {e}")

    return jsonify({
        'status': 'success',
        'message': result.get('message', 'Document removed'),
        'removed_chunks': result.get('removed_chunks', 0),
        'removed_embeddings': result.get('removed_embeddings', 0),
        'removed_collections': result.get('removed_collections', []),
        'workflows_marked_for_deletion': result.get('workflows_marked_for_deletion', []),
        'auto_deletion_pending': result.get('auto_deletion_pending', False)
    })


def _parse_replacement_parameters() -> Tuple[List[str], List[str]]:
    """Parse chunking and embedding parameters from the legacy form."""
    chunking_method = request.form.get('chunking_method')
    chunking_methods = [chunking_method] if chunking_method else []

    embedding_models_raw = request.form.get('embedding_models')
    if embedding_models_raw:
        try:
            embedding_models = json.loads(embedding_models_raw)
            if not isinstance(embedding_models, list):
                raise ValueError("embedding_models must be a list")
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"Invalid embedding_models payload: {exc}") from exc
    else:
        embedding_models = []

    return chunking_methods, embedding_models


@document_compat_bp.route('/<document_id>/replace', methods=['POST'])
def legacy_replace_document(document_id: str):
    """Replace a document using legacy form fields."""
    manager = _get_document_manager()
    details = manager.get_document_details(document_id)
    if 'error' in details:
        return jsonify({'error': details['error']}), 404

    source_type = details.get('source', 'unknown')

    try:
        chunking_methods, embedding_models = _parse_replacement_parameters()
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400

    if source_type == 'upload':
        if 'file' not in request.files:
            return jsonify({'error': 'File upload is required for replacement'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        filename = secure_filename(file.filename)
        temp_dir = Path(tempfile.mkdtemp())
        temp_path = temp_dir / filename
        file.save(str(temp_path))

        result = manager.replace_document(
            document_id=document_id,
            new_file_path=str(temp_path),
            chunking_methods=chunking_methods or None,
            embedding_models=embedding_models or None,
        )
        if 'error' in result:
            return jsonify({'error': result['error']}), 400
        return jsonify(result)

    if source_type == 'pubmed':
        return jsonify({'error': 'Replacing PubMed documents is not supported via this interface'}), 400

    return jsonify({'error': f'Unsupported document source: {source_type}'}), 400


@document_compat_bp.route('/delete-all', methods=['DELETE'])
def legacy_delete_all_documents():
    """Remove all documents and report aggregate counts."""
    manager = _get_document_manager()
    detailed_docs = manager.list_documents(detailed=True)
    documents = detailed_docs.get('documents', [])

    removed_docs = 0
    removed_chunks = 0
    removed_embeddings = 0
    affected_workflows: Set[str] = set()
    workflows_marked: Set[str] = set()
    errors: List[Dict[str, Any]] = []

    for doc in documents:
        doc_id = doc.get('document_id')
        if not doc_id:
            continue

        result = manager.remove_document(doc_id)
        if 'error' in result:
            errors.append({'document_id': doc_id, 'error': result['error']})
            continue

        removed_docs += 1
        removed_chunks += result.get('removed_chunks', 0)
        removed_embeddings += result.get('removed_embeddings', 0)
        workflow_id = doc.get('workflow_id')
        if workflow_id:
            affected_workflows.add(workflow_id)

        # Collect workflows marked for deletion
        marked = result.get('workflows_marked_for_deletion', [])
        workflows_marked.update(marked)

    if workflows_marked:
        try:
            from AutoRAG.api.scientist_routes import _async_cleanup_marked_workflows
            _async_cleanup_marked_workflows()
            logger.info(f"Cleaned up {len(workflows_marked)} marked workflows")
        except Exception as e:
            logger.error(f"Failed to cleanup marked workflows: {e}")

    status = 200 if not errors else 207  # 207 Multi-Status for partial success
    return jsonify({
        'status': 'success' if not errors else 'partial_success',
        'deleted_documents_count': removed_docs,
        'deleted_chunks_count': removed_chunks,
        'deleted_embeddings_count': removed_embeddings,
        'affected_workflows_count': len(affected_workflows),
        'workflows_marked_for_deletion': list(workflows_marked),
        'auto_deletion_pending': len(workflows_marked) > 0,
        'errors': errors,
    }), status


@document_compat_bp.route('/register-existing', methods=['POST'])
def register_existing_workflows():
    """
    Register documents from existing completed workflows.
    This is useful for retroactively populating the document management system.
    """
    try:
        import json
        from pathlib import Path
        from datetime import datetime

        # Import workflow manager
        try:
            from AutoRAG.simple_model_comparison_workflow import SimpleModelComparisonWorkflow
        except ImportError:
            from simple_model_comparison_workflow import SimpleModelComparisonWorkflow

        manager = _get_document_manager()

        # Import workflow utilities to read from workflow_results
        try:
            from AutoRAG.utils.workflow_paths import get_root, list_workflows
        except ImportError:
            from utils.workflow_paths import get_root, list_workflows

        # Use the new workflow_results directory
        workflow_root = get_root(Path('./workflow_results'), create=False)

        # Find completed workflows from workflow_results directory
        completed_workflows = []
        for workflow_id in list_workflows(workflow_root):
            workflow_result_file = workflow_root / workflow_id / "workflow_result.json"
            if not workflow_result_file.exists():
                continue
            try:
                with open(workflow_result_file, 'r') as f:
                    workflow_data = json.load(f)
                if workflow_data.get('status') == 'completed':
                    completed_workflows.append((workflow_id, workflow_data))
            except Exception as e:
                logger.warning(f"Failed to load workflow {workflow_id}: {e}")
                continue

        logger.info(f"Found {len(completed_workflows)} completed workflows to register")

        total_registered = 0
        registration_errors = []

        for workflow_id, workflow_data in completed_workflows:
            # Extract documents from workflow data (new structure)
            documents = []

            # Add processed documents
            processed_docs = workflow_data.get('processed_documents', [])
            for doc in processed_docs:
                source = doc.get('source', 'upload')
                if source == 'upload':
                    file_path = doc.get('file_path') or doc.get('filepath')
                    documents.append({
                        'id': doc.get('document_id') or doc.get('id'),
                        'file_name': doc.get('filename') or doc.get('file_name'),
                        'source': 'upload',
                        'file_path': file_path or f'./simple_uploads/{doc.get("filename", "")}',
                        'processed_at': workflow_data.get('started_at')
                    })
                elif source == 'pubmed':
                    documents.append({
                        'id': doc.get('document_id') or doc.get('id') or doc.get('pmid', ''),
                        'file_name': doc.get('filename') or doc.get('title', ''),
                        'source': 'pubmed',
                        'title': doc.get('title') or doc.get('metadata', {}).get('title'),
                        'pmid': doc.get('pmid') or doc.get('metadata', {}).get('pmid'),
                        'journal': doc.get('journal') or doc.get('metadata', {}).get('journal'),
                        'authors': doc.get('authors', []) or doc.get('metadata', {}).get('authors', []),
                        'processed_at': workflow_data.get('started_at')
                    })

            if not documents:
                continue

            # Register documents using document manager directly
            try:
                registered_count = 0
                
                # Get chunking methods and embedding models from workflow
                chunking_methods = workflow_data.get('chunking_methods', [])
                embedding_models = workflow_data.get('embedding_models', [])
                
                # Get chunks and embeddings info from workflow
                chunks_by_method = workflow_data.get('chunks_by_method', {})
                embeddings_by_model = workflow_data.get('embeddings_by_model', {})
                
                for doc in documents:
                    try:
                        document_id = doc.get('id', '')
                        if not document_id:
                            logger.warning(f"Skipping document with no ID in workflow {workflow_id[:8]}")
                            continue
                        
                        # Build document registry entry
                        file_path = doc.get('file_path', '')
                        
                        # Calculate total chunks and embeddings for this document
                        total_chunks = sum(chunks_by_method.values()) if len(documents) == 1 else 0
                        total_embeddings = sum(embeddings_by_model.values()) if len(documents) == 1 else 0
                        
                        # Register document in the enhanced document manager's registry
                        if document_id not in manager.document_registry.get('documents', {}):
                            manager.document_registry.setdefault('documents', {})[document_id] = {
                                'document_id': document_id,
                                'document_name': doc.get('file_name', ''),
                                'source': doc.get('source', 'upload'),
                                'file_path': file_path,
                                'file_size': doc.get('metadata', {}).get('file_size', 0) if isinstance(doc.get('metadata'), dict) else 0,
                                'added_date': doc.get('processed_at', datetime.now().isoformat()),
                                'last_updated': datetime.now().isoformat(),
                                'chunking_methods': chunking_methods,
                                'embedding_models': embedding_models,
                                'total_chunks': total_chunks,
                                'total_embeddings': total_embeddings,
                                'chunks_by_method': chunks_by_method if len(documents) == 1 else {},
                                'embeddings_by_model': embeddings_by_model if len(documents) == 1 else {},
                                'workflow_id': workflow_id,
                                'status': 'completed',
                                'title': doc.get('title'),
                                'pmid': doc.get('pmid'),
                                'journal': doc.get('journal'),
                                'authors': doc.get('authors', [])
                            }
                            registered_count += 1
                            logger.info(f"Registered document {document_id} from workflow {workflow_id[:8]}")
                        else:
                            logger.info(f"Document {document_id} already registered, skipping")
                            
                    except Exception as e:
                        logger.warning(f"Failed to register document {doc.get('id')}: {e}")

                # Save the updated registry
                if registered_count > 0:
                    manager._save_registry()
                    total_registered += registered_count
                    logger.info(f"Registered {registered_count} documents from workflow {workflow_id[:8]}...")
                else:
                    logger.info(f"Workflow {workflow_id[:8]}: No new documents to register")

            except Exception as e:
                error_msg = f"Workflow {workflow_id[:8]}: {str(e)}"
                logger.error(error_msg)
                registration_errors.append(error_msg)

        return jsonify({
            'status': 'success' if total_registered > 0 else 'error',
            'message': f'Registered {total_registered} documents from {len(completed_workflows)} workflows',
            'total_workflows_processed': len(completed_workflows),
            'total_documents_registered': total_registered,
            'errors': registration_errors
        })

    except Exception as e:
        logger.exception("Failed to register existing workflows")
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 500
