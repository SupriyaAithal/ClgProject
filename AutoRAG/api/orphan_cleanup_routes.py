#!/usr/bin/env python3
"""
Orphan Cleanup API Routes
API endpoints for identifying and cleaning up orphaned chunks/embeddings.
"""

import os
import sys
import logging
from pathlib import Path

# Add app/ directory to path to access modules
_current_dir = Path(__file__).parent
_project_root = _current_dir.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
if str(_project_root / 'app') not in sys.path:
    sys.path.insert(0, str(_project_root / 'app'))

from flask import Blueprint, jsonify, request
from typing import Optional

logger = logging.getLogger(__name__)

# Create Blueprint
orphan_cleanup_bp = Blueprint('orphan_cleanup', __name__, url_prefix='/api/orphan-cleanup')

# Global cleanup manager instance
_cleanup_manager = None


def get_cleanup_manager():
    """Get or create cleanup manager instance."""
    global _cleanup_manager
    if _cleanup_manager is None:
        try:
            # Try app/ structure first
            from app.infrastructure.vectorstores.vector_db_manager import VectorDatabaseManager
            from app.infrastructure.docstore.orphan_cleanup_manager import OrphanCleanupManager
            
            vector_db = VectorDatabaseManager()
            _cleanup_manager = OrphanCleanupManager(vector_db)
            logger.info("Orphan cleanup manager initialized")
        except ImportError:
            # Fallback to root-level modules
            try:
                from vector_db_manager import VectorDatabaseManager
                from core.orphan_cleanup_manager import OrphanCleanupManager
                vector_db = VectorDatabaseManager()
                _cleanup_manager = OrphanCleanupManager(vector_db)
                logger.info("Orphan cleanup manager initialized")
            except ImportError:
                # Last fallback - try AutoRAG prefix
                try:
                    from AutoRAG.vector_db_manager import VectorDatabaseManager
                    from AutoRAG.core.orphan_cleanup_manager import OrphanCleanupManager
                    vector_db = VectorDatabaseManager()
                    _cleanup_manager = OrphanCleanupManager(vector_db)
                    logger.info("Orphan cleanup manager initialized")
                except Exception as e:
                    logger.error(f"Failed to initialize cleanup manager: {e}")
                    raise
    
    return _cleanup_manager


@orphan_cleanup_bp.route('/scan', methods=['GET'])
def scan_for_orphans():
    """
    Scan for orphaned chunks without deleting them.
    
    Returns detailed report of orphaned data.
    """
    try:
        manager = get_cleanup_manager()
        report = manager.get_cleanup_report()
        
        return jsonify({
            'status': 'success',
            'data': report
        })
        
    except Exception as e:
        logger.error(f"Error scanning for orphans: {e}")
        return jsonify({
            'status': 'error',
            'error': str(e)
        }), 500


@orphan_cleanup_bp.route('/cleanup', methods=['POST'])
def cleanup_orphans():
    """
    Clean up orphaned chunks and embeddings.
    
    Query parameters:
    - dry_run: If 'true', only identify without deleting
    """
    try:
        dry_run = request.args.get('dry_run', 'false').lower() == 'true'
        
        manager = get_cleanup_manager()
        result = manager.cleanup_orphans(dry_run=dry_run)
        
        return jsonify({
            'status': 'success',
            'data': result
        })
        
    except Exception as e:
        logger.error(f"Error during cleanup: {e}")
        return jsonify({
            'status': 'error',
            'error': str(e)
        }), 500


@orphan_cleanup_bp.route('/status', methods=['GET'])
def get_cleanup_status():
    """Get current status of orphan cleanup system."""
    try:
        manager = get_cleanup_manager()
        
        # Quick check for orphans
        orphan_info = manager.identify_orphans()
        
        return jsonify({
            'status': 'operational',
            'orphan_count': orphan_info['total_orphaned_chunks'],
            'orphaned_embeddings': orphan_info['total_orphaned_embeddings'],
            'orphaned_documents': len(orphan_info['orphaned_document_ids']),
            'last_check': orphan_info['timestamp']
        })
        
    except Exception as e:
        logger.error(f"Error getting cleanup status: {e}")
        return jsonify({
            'status': 'error',
            'error': str(e)
        }), 500


@orphan_cleanup_bp.route('/register', methods=['POST'])
def register_orphans():
    """
    Register orphaned chunks as documents instead of deleting them.
    This creates document registry entries for orphaned data.
    
    Query parameters:
    - dry_run: If 'true', only identify without registering
    """
    try:
        try:
            from ...infrastructure.docstore.enhanced_document_manager import (
                EnhancedDocumentManager,
                create_enhanced_document_manager
            )
        except ImportError:
            try:
                from app.infrastructure.docstore.enhanced_document_manager import (
                    EnhancedDocumentManager,
                    create_enhanced_document_manager
                )
            except ImportError:
                from AutoRAG.core.enhanced_document_manager import create_enhanced_document_manager
        from datetime import datetime
        import json
        
        dry_run = request.args.get('dry_run', 'false').lower() == 'true'
        
        # Identify orphans
        manager = get_cleanup_manager()
        orphan_info = manager.identify_orphans()
        
        orphaned_doc_ids = orphan_info.get('orphaned_document_ids', [])
        
        if not orphaned_doc_ids:
            return jsonify({
                'status': 'success',
                'message': 'No orphans found to register',
                'registered_count': 0
            })
        
        if dry_run:
            return jsonify({
                'status': 'dry_run',
                'message': f'Would register {len(orphaned_doc_ids)} orphaned documents',
                'orphaned_document_ids': orphaned_doc_ids,
                'total_chunks': orphan_info['total_orphaned_chunks'],
                'total_embeddings': orphan_info['total_orphaned_embeddings']
            })
        
        # Register orphans
        doc_manager = create_enhanced_document_manager()
        registered_count = 0
        errors = []
        
        for doc_id in orphaned_doc_ids:
            try:
                # Extract info from document_id
                # Format: {workflow_id}_upload_{i} or {workflow_id}_pubmed_{i}
                parts = doc_id.split('_')
                
                # Get metadata from first collection that has this doc_id
                metadata = None
                chunks_count = 0
                embeddings_count = 0
                
                for (model_name, chunk_type), collection_name in manager.vector_db.GLOBAL_COLLECTIONS.items():
                    try:
                        collection = manager.vector_db.client.get_collection(collection_name)
                        result = collection.get(
                            where={"document_id": doc_id},
                            include=['metadatas']
                        )
                        
                        if result['ids']:
                            metadata = result['metadatas'][0] if result['metadatas'] else {}
                            chunks_count = max(chunks_count, len(result['ids']))
                            embeddings_count += len(result['ids'])
                            break
                    except Exception as e:
                        logger.debug(f"Could not query {collection_name}: {e}")
                        continue
                
                if not metadata:
                    logger.warning(f"No metadata found for orphaned document {doc_id}")
                    continue
                
                # Create document registry entry
                doc_name = metadata.get('file_name') or metadata.get('document_name') or doc_id
                source = metadata.get('source', 'upload')
                
                doc_manager.document_registry.setdefault('documents', {})[doc_id] = {
                    'document_id': doc_id,
                    'document_name': doc_name,
                    'source': source,
                    'file_path': metadata.get('file_path', ''),
                    'file_size': metadata.get('file_size', 0),
                    'file_hash': '',
                    'added_date': datetime.now().isoformat(),
                    'last_updated': datetime.now().isoformat(),
                    'chunking_methods': [metadata.get('chunking_method', metadata.get('chunk_method', 'unknown'))],
                    'embedding_models': list(manager.vector_db.GLOBAL_COLLECTIONS.keys()),
                    'total_chunks': chunks_count,
                    'total_embeddings': embeddings_count,
                    'chunks_by_method': {metadata.get('chunking_method', 'unknown'): chunks_count},
                    'embeddings_by_model': {model: embeddings_count // 3 for model in manager.vector_db.GLOBAL_COLLECTIONS.keys()},
                    'status': 'registered_from_orphan',
                    'chroma_collections': manager.vector_db.GLOBAL_COLLECTIONS,
                    'workflow_id': '_'.join(parts[:-2]) if len(parts) >= 3 else 'unknown',
                    # PubMed-specific fields if applicable
                    'title': metadata.get('title', ''),
                    'pmid': metadata.get('pmid', ''),
                    'journal': metadata.get('journal', ''),
                    'authors': metadata.get('authors', [])
                }
                
                doc_manager._save_registry()
                registered_count += 1
                logger.info(f"Registered orphaned document: {doc_name} (ID: {doc_id})")
                
            except Exception as e:
                error_msg = f"Failed to register orphaned document {doc_id}: {e}"
                logger.error(error_msg)
                errors.append(error_msg)
        
        result = {
            'status': 'success',
            'registered_count': registered_count,
            'total_orphaned_documents': len(orphaned_doc_ids),
            'total_chunks': orphan_info['total_orphaned_chunks'],
            'total_embeddings': orphan_info['total_orphaned_embeddings'],
            'errors': errors,
            'timestamp': datetime.now().isoformat()
        }
        
        logger.info(f"Orphan registration complete: {registered_count}/{len(orphaned_doc_ids)} documents registered")
        
        return jsonify({
            'status': 'success',
            'data': result
        })
        
    except Exception as e:
        logger.error(f"Error registering orphans: {e}")
        return jsonify({
            'status': 'error',
            'error': str(e)
        }), 500


@orphan_cleanup_bp.route('/auto-cleanup/enable', methods=['POST'])
def enable_auto_cleanup():
    """Enable automatic orphan cleanup on startup."""
    try:
        # This would set a flag in configuration
        # For now, just return success
        return jsonify({
            'status': 'success',
            'message': 'Auto-cleanup will be enabled (feature pending full implementation)'
        })
        
    except Exception as e:
        logger.error(f"Error enabling auto-cleanup: {e}")
        return jsonify({
            'status': 'error',
            'error': str(e)
        }), 500

