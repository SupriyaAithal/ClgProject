#!/usr/bin/env python3
"""
Orphan Cleanup Manager
Regularly cleans up orphaned chunks and embeddings from ChromaDB collections.
"""

import logging
from typing import Dict, List, Any, Set
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


class OrphanCleanupManager:
    """
    Manages cleanup of orphaned chunks and embeddings in vector database.
    Orphans are chunks that exist in ChromaDB but don't belong to any registered document.
    """
    
    def __init__(self, vector_db_manager, document_registry_path: str = "./simple_vector_db/document_registry.json"):
        """
        Initialize the orphan cleanup manager.
        
        Args:
            vector_db_manager: VectorDatabaseManager instance
            document_registry_path: Path to document registry file
        """
        self.vector_db = vector_db_manager
        self.registry_path = Path(document_registry_path)
        
        logger.info("OrphanCleanupManager initialized")
    
    def identify_orphans(self) -> Dict[str, Any]:
        """
        Identify orphaned chunks across all collections.
        
        Returns:
            Dictionary with orphan information per collection
        """
        logger.info("Starting orphan identification...")
        
        # Get registered document IDs
        registered_doc_ids = self._get_registered_document_ids()
        logger.info(f"Found {len(registered_doc_ids)} registered documents")
        
        orphans = {}
        total_orphaned_chunks = 0
        total_orphaned_embeddings = 0
        
        # Check each collection
        for (model_name, chunk_type), collection_name in self.vector_db.GLOBAL_COLLECTIONS.items():
            try:
                collection = self.vector_db.client.get_collection(collection_name)
                
                # Get all chunks in this collection
                all_results = collection.get(include=['metadatas'])
                
                if not all_results['ids']:
                    logger.info(f"Collection {collection_name} is empty")
                    continue
                
                # Find orphaned chunks (document_id not in registry)
                orphaned_ids = []
                orphaned_doc_ids = set()
                
                for i, chunk_id in enumerate(all_results['ids']):
                    metadata = all_results['metadatas'][i] if all_results['metadatas'] else {}
                    doc_id = metadata.get('document_id')
                    
                    if doc_id and doc_id not in registered_doc_ids:
                        orphaned_ids.append(chunk_id)
                        orphaned_doc_ids.add(doc_id)
                
                orphan_count = len(orphaned_ids)
                total_orphaned_chunks += orphan_count
                total_orphaned_embeddings += orphan_count
                
                orphans[collection_name] = {
                    'model_name': model_name,
                    'total_chunks': len(all_results['ids']),
                    'orphaned_chunk_ids': orphaned_ids,
                    'orphaned_count': orphan_count,
                    'orphaned_document_ids': list(orphaned_doc_ids),
                    'orphaned_doc_count': len(orphaned_doc_ids)
                }
                
                logger.info(f"Collection {collection_name}: {orphan_count}/{len(all_results['ids'])} orphaned chunks from {len(orphaned_doc_ids)} deleted documents")
                
            except Exception as e:
                logger.error(f"Error checking collection {collection_name}: {e}")
                orphans[collection_name] = {
                    'error': str(e)
                }
        
        result = {
            'timestamp': datetime.now().isoformat(),
            'registered_documents': len(registered_doc_ids),
            'collections_checked': len(orphans),
            'total_orphaned_chunks': total_orphaned_chunks // 3,  # Divide by 3 since same chunks in all collections
            'total_orphaned_embeddings': total_orphaned_embeddings,
            'orphaned_document_ids': self._get_all_orphaned_doc_ids(orphans),
            'collections': orphans
        }
        
        logger.info(f"Orphan scan complete: {result['total_orphaned_chunks']} orphaned chunks, {result['total_orphaned_embeddings']} orphaned embeddings")
        
        return result
    
    def cleanup_orphans(self, dry_run: bool = False) -> Dict[str, Any]:
        """
        Remove orphaned chunks from all collections.
        
        Args:
            dry_run: If True, only identify orphans without deleting
            
        Returns:
            Dictionary with cleanup results
        """
        logger.info(f"Starting orphan cleanup (dry_run={dry_run})...")
        
        # First identify orphans
        orphan_info = self.identify_orphans()
        
        if dry_run:
            logger.info("Dry run complete - no changes made")
            return {
                'status': 'dry_run',
                'would_delete': orphan_info,
                'total_chunks_to_delete': orphan_info['total_orphaned_chunks'],
                'total_embeddings_to_delete': orphan_info['total_orphaned_embeddings']
            }
        
        # Actually delete orphans
        deleted_count = 0
        deleted_embeddings = 0
        errors = []
        
        for collection_name, orphan_data in orphan_info['collections'].items():
            if 'error' in orphan_data:
                continue
            
            orphaned_ids = orphan_data.get('orphaned_chunk_ids', [])
            if not orphaned_ids:
                continue
            
            try:
                collection = self.vector_db.client.get_collection(collection_name)
                
                # Delete in batches to avoid overwhelming the database
                batch_size = 100
                for i in range(0, len(orphaned_ids), batch_size):
                    batch = orphaned_ids[i:i + batch_size]
                    collection.delete(ids=batch)
                    deleted_embeddings += len(batch)
                
                logger.info(f"Deleted {len(orphaned_ids)} orphaned chunks from {collection_name}")
                
            except Exception as e:
                error_msg = f"Error cleaning {collection_name}: {e}"
                logger.error(error_msg)
                errors.append(error_msg)
        
        # Calculate unique chunks deleted (same chunks across 3 collections)
        deleted_count = deleted_embeddings // 3 if deleted_embeddings > 0 else 0
        
        result = {
            'status': 'completed',
            'timestamp': datetime.now().isoformat(),
            'orphaned_documents_removed': len(orphan_info['orphaned_document_ids']),
            'orphaned_chunks_deleted': deleted_count,
            'orphaned_embeddings_deleted': deleted_embeddings,
            'collections_cleaned': len([c for c in orphan_info['collections'].values() if 'error' not in c]),
            'errors': errors
        }
        
        logger.info(f"Cleanup complete: Removed {deleted_count} chunks, {deleted_embeddings} embeddings from {len(orphan_info['orphaned_document_ids'])} orphaned documents")
        
        return result
    
    def _get_registered_document_ids(self) -> Set[str]:
        """Get set of document IDs from the registry."""
        import json

        if not self.registry_path.exists():
            logger.warning(f"Registry file not found: {self.registry_path}")
            return set()

        try:
            with open(self.registry_path, 'r') as f:
                registry = json.load(f)

            # Get document IDs from document_hashes (primary source)
            registered_ids = set(registry.get('document_hashes', {}).keys())

            # Include document IDs from the documents registry (enhanced manager)
            documents_section = registry.get('documents', {})
            if isinstance(documents_section, dict):
                registered_ids.update(documents_section.keys())

            # Also collect document IDs from global_collections as fallback
            for collection_name, collection_info in registry.get('global_collections', {}).items():
                if isinstance(collection_info, dict) and 'documents' in collection_info:
                    registered_ids.update(collection_info['documents'].keys())

            return registered_ids

        except Exception as e:
            logger.error(f"Error reading registry: {e}")
            return set()
    
    def _get_all_orphaned_doc_ids(self, orphans: Dict[str, Any]) -> List[str]:
        """Extract all unique orphaned document IDs from orphan data."""
        orphaned_doc_ids = set()
        
        for orphan_data in orphans.values():
            if 'orphaned_document_ids' in orphan_data:
                orphaned_doc_ids.update(orphan_data['orphaned_document_ids'])
        
        return sorted(list(orphaned_doc_ids))
    
    def get_cleanup_report(self) -> Dict[str, Any]:
        """
        Generate a detailed report of orphaned data without cleaning up.
        
        Returns:
            Detailed report of orphans
        """
        orphan_info = self.identify_orphans()
        
        report = {
            'summary': {
                'registered_documents': orphan_info['registered_documents'],
                'orphaned_documents': len(orphan_info['orphaned_document_ids']),
                'orphaned_chunks': orphan_info['total_orphaned_chunks'],
                'orphaned_embeddings': orphan_info['total_orphaned_embeddings'],
                'collections_affected': len([c for c in orphan_info['collections'].values() if c.get('orphaned_count', 0) > 0])
            },
            'orphaned_document_ids': orphan_info['orphaned_document_ids'],
            'collections': {
                name: {
                    'model': data.get('model_name'),
                    'total_chunks': data.get('total_chunks', 0),
                    'orphaned_count': data.get('orphaned_count', 0),
                    'orphaned_doc_count': data.get('orphaned_doc_count', 0)
                }
                for name, data in orphan_info['collections'].items()
                if 'error' not in data
            },
            'timestamp': datetime.now().isoformat()
        }
        
        return report


def create_orphan_cleanup_manager(vector_db_manager, document_registry_path: str = None):
    """Create an orphan cleanup manager instance."""
    if document_registry_path is None:
        document_registry_path = "./simple_vector_db/document_registry.json"
    
    return OrphanCleanupManager(vector_db_manager, document_registry_path)

