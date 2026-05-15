#!/usr/bin/env python3
"""
Vector Database Manager for Global Model Collections
Handles document management across 3 global collections (one per embedding model)
"""

import os
import json
import hashlib
import logging
import re
from typing import Dict, List, Any, Optional
from pathlib import Path
from datetime import datetime
import numpy as np
from contextlib import contextmanager
import traceback
import tempfile
import shutil
from collections import defaultdict
try:
    from AutoRAG.utils.workflow_paths import get_root, get_workflow_dirs
except ImportError:
    from utils.workflow_paths import get_root, get_workflow_dirs

logger = logging.getLogger(__name__)

_CHROMADB_MODULE = None
_CHROMADB_SETTINGS = None


def _ensure_chromadb_import():
    """Lazy import of chromadb to avoid initialization issues during capability checks."""
    global _CHROMADB_MODULE, _CHROMADB_SETTINGS
    if _CHROMADB_MODULE is None or _CHROMADB_SETTINGS is None:
        import chromadb  # type: ignore
        from chromadb.config import Settings  # type: ignore
        _CHROMADB_MODULE = chromadb
        _CHROMADB_SETTINGS = Settings
    return _CHROMADB_MODULE, _CHROMADB_SETTINGS




# Restore the original VectorDatabaseManager class (remove BaseVectorDBManager, ChromaDBManager, and get_vector_db_manager)
# Paste the original VectorDatabaseManager class definition here, as it was before abstraction.
# Remove any references to get_vector_db_manager or ChromaDBManager.
# The rest of the file remains unchanged.

class VectorDatabaseManager:
    """
    Manages global vector database collections - one per embedding model.
    All documents from all workflows are stored in these 3 global collections.
    """

    # Class-level client cache to prevent multiple instances with different settings
    _client_cache = {}
    _client_lock = None  # For thread-safe client creation

    # Per-(model, chunk_type) collection names — matches notebook architecture
    # where each collection only contains one chunk type, giving clean HNSW indices.
    CHUNK_TYPES = ["recursive", "semantic", "propositional"]

    MODEL_SHORT_NAMES = {
        "neuml/pubmedbert-base-embeddings": "pubmedbert",
        "BAAI/bge-large-en-v1.5": "bge_large",
        "Alibaba-NLP/gte-large-en-v1.5": "gte_large",
        "MedAI-HS/med-gte-hybrid": "med_gte_hybrid",
    }

    GLOBAL_COLLECTIONS = {
        # PubMedBERT
        ("neuml/pubmedbert-base-embeddings", "recursive"): "pubmedbert_recursive",
        ("neuml/pubmedbert-base-embeddings", "semantic"): "pubmedbert_semantic",
        ("neuml/pubmedbert-base-embeddings", "propositional"): "pubmedbert_propositional",
        # BGE-Large
        ("BAAI/bge-large-en-v1.5", "recursive"): "bge_large_recursive",
        ("BAAI/bge-large-en-v1.5", "semantic"): "bge_large_semantic",
        ("BAAI/bge-large-en-v1.5", "propositional"): "bge_large_propositional",
        # GTE-Large
        ("Alibaba-NLP/gte-large-en-v1.5", "recursive"): "gte_large_recursive",
        ("Alibaba-NLP/gte-large-en-v1.5", "semantic"): "gte_large_semantic",
        ("Alibaba-NLP/gte-large-en-v1.5", "propositional"): "gte_large_propositional",
        # Med-GTE Hybrid
        ("MedAI-HS/med-gte-hybrid", "recursive"): "med_gte_hybrid_recursive",
        ("MedAI-HS/med-gte-hybrid", "semantic"): "med_gte_hybrid_semantic",
        ("MedAI-HS/med-gte-hybrid", "propositional"): "med_gte_hybrid_propositional",
    }

    @classmethod
    def reset_client_cache(cls):
        """Reset the client cache. Call this to clear all ChromaDB clients."""
        cls._client_cache.clear()
        logger.info("ChromaDB client cache cleared")

    @classmethod
    def get_or_create_client(cls, db_path: str):
        """
        Get or create a ChromaDB client for the given path.
        Uses caching to prevent 'different settings' errors.

        Args:
            db_path: Path to the ChromaDB storage directory

        Returns:
            ChromaDB client instance
        """
        # Normalize path for consistent cache keys
        cache_key = str(Path(db_path).absolute())
        if cache_key in cls._client_cache:
            logger.debug(f"Reusing cached ChromaDB client for {db_path}")
            return cls._client_cache[cache_key]

        path_obj = Path(db_path)
        path_obj.mkdir(parents=True, exist_ok=True)

        chromadb, Settings = _ensure_chromadb_import()

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = path_obj.parent / f"{path_obj.name}_legacy_{timestamp}"

        for attempt in range(2):
            try:
                client = chromadb.PersistentClient(
                    path=str(path_obj),
                    settings=Settings(
                        anonymized_telemetry=False,
                        allow_reset=True
                    )
                )
                cls._client_cache[cache_key] = client
                logger.info(f"Created persistent ChromaDB client at {path_obj}")
                return client
            except ValueError as e:
                message = str(e).lower()
                if "deprecated configuration" in message and attempt == 0:
                    logger.warning(
                        "Detected legacy ChromaDB data at %s. Moving to backup: %s",
                        path_obj,
                        backup_path
                    )
                    try:
                        if backup_path.exists():
                            shutil.rmtree(backup_path)
                        shutil.move(str(path_obj), str(backup_path))
                        path_obj.mkdir(parents=True, exist_ok=True)
                        logger.info(
                            "Legacy ChromaDB store moved to %s. Creating fresh store.", backup_path
                        )
                        continue
                    except Exception as backup_error:
                        logger.error(
                            "Failed to backup legacy ChromaDB directory: %s", backup_error
                        )
                        break
                else:
                    logger.error("ChromaDB client initialization error for %s: %s", db_path, e)
                    break
            except Exception as persistent_error:
                logger.error("Failed to initialize persistent ChromaDB client: %s", persistent_error)
                break

        try:
            memory_client = chromadb.Client(Settings(anonymized_telemetry=False))
            cls._client_cache[cache_key] = memory_client
            logger.warning(
                "Falling back to in-memory Chroma client for %s. "
                "Embeddings will not persist across restarts.",
                db_path
            )
            return memory_client
        except Exception as fallback_error:
            logger.critical("Failed to create in-memory Chroma client: %s", fallback_error)
            raise RuntimeError(
                "Unable to initialize any ChromaDB client. Vector storage is unavailable."
            ) from fallback_error
    
    @staticmethod
    def _normalize_model_key(model_name: str) -> str:
        """Normalize model identifiers for consistent comparisons."""
        if not model_name:
            return ""
        return re.sub(r'[^a-z0-9]+', '', model_name.lower())

    def _get_global_collection_name(self, model_name: str, chunk_method: Optional[str] = None) -> Optional[str]:
        """
        Resolve the configured collection name for a given model and optional chunk method.

        Args:
            model_name: Model identifier (flexible casing/formatting)
            chunk_method: Chunking method ('recursive', 'semantic', 'propositional').
                          Required for the per-(model, chunk_type) collection lookup.

        Returns:
            The collection name or None if the combination is unknown.
        """
        if not model_name:
            return None

        if chunk_method:
            # Direct lookup with (model, chunk_method) tuple key
            key = (model_name, chunk_method)
            if key in self.GLOBAL_COLLECTIONS:
                return self.GLOBAL_COLLECTIONS[key]

            # Normalized fuzzy lookup
            normalized_model = self._normalize_model_key(model_name)
            normalized_chunk = chunk_method.lower().strip()
            for (cfg_model, cfg_chunk), collection_name in self.GLOBAL_COLLECTIONS.items():
                if (self._normalize_model_key(cfg_model) == normalized_model
                        and cfg_chunk.lower() == normalized_chunk):
                    return collection_name
            return None

        # No chunk_method: return the first matching collection for this model (backward compat)
        normalized_target = self._normalize_model_key(model_name)
        for (cfg_model, _cfg_chunk), collection_name in self.GLOBAL_COLLECTIONS.items():
            if self._normalize_model_key(cfg_model) == normalized_target:
                return collection_name
        return None

    def get_collections_for_model(self, model_name: str) -> Dict[str, str]:
        """Return {chunk_type: collection_name} for all chunk types of a given model."""
        result = {}
        normalized_target = self._normalize_model_key(model_name)
        for (cfg_model, cfg_chunk), collection_name in self.GLOBAL_COLLECTIONS.items():
            if (cfg_model == model_name
                    or self._normalize_model_key(cfg_model) == normalized_target):
                result[cfg_chunk] = collection_name
        return result

    def get_all_model_names(self) -> list:
        """Return deduplicated list of model names from GLOBAL_COLLECTIONS."""
        return list(self.MODEL_SHORT_NAMES.keys())
    
    def __init__(self, db_path: str = "./simple_vector_db"):
        """
        Initialize the vector database manager with global collections.

        Args:
            db_path: Path to the ChromaDB storage directory
        """
        self.db_path = Path(db_path)
        self.db_path.mkdir(exist_ok=True)

        # Use the class method to get or create client (handles caching)
        self.client = VectorDatabaseManager.get_or_create_client(str(self.db_path))
        
        # Document registry to track what's in each collection
        self.registry_file = self.db_path / "document_registry.json"
        self.registry = self._load_registry()
        
        # Initialize global collections
        self._initialize_global_collections()
        
        # Transaction support
        self._transaction_backup_dir = self.db_path / "transaction_backups"
        self._transaction_backup_dir.mkdir(exist_ok=True)

        logger.info(f"Vector database manager initialized at {self.db_path} with global collections")

    def _load_registry(self) -> Dict[str, Any]:
        """Load the document registry from disk."""
        if self.registry_file.exists():
            with open(self.registry_file, 'r') as f:
                registry = json.load(f)
            # Migrate to new many-to-many format if needed
            registry = self._migrate_registry_format(registry)
            return registry
        return {
            "global_collections": {},  # collection_name -> {documents, metadata}
            "document_hashes": {},     # document_id -> content_hash
            "document_workflows": {},  # document_id -> [workflow_ids] (many-to-many)
            "workflow_documents": {},  # workflow_id -> [document_ids] (reverse index)
            "document_details": {},    # document_id -> {chunking_methods, embedding_models, etc.}
            "last_updated": datetime.now().isoformat()
        }

    def _migrate_registry_format(self, registry: Dict[str, Any]) -> Dict[str, Any]:
        """
        Migrate registry from one-to-one to many-to-many format.
        Converts document_workflows from {doc: workflow_id} to {doc: [workflow_ids]}
        and builds the reverse index workflow_documents.
        """
        # Ensure ALL required keys exist
        if "global_collections" not in registry:
            registry["global_collections"] = {}
        if "document_hashes" not in registry:
            registry["document_hashes"] = {}
        if "document_workflows" not in registry:
            registry["document_workflows"] = {}
        if "workflow_documents" not in registry:
            registry["workflow_documents"] = {}
        if "document_details" not in registry:
            registry["document_details"] = {}

        # Migrate document_workflows from string to list format
        doc_workflows = registry.get("document_workflows", {})
        workflow_documents = registry["workflow_documents"]

        for doc_id, workflow_value in list(doc_workflows.items()):
            # Convert string to list if legacy format
            if isinstance(workflow_value, str):
                doc_workflows[doc_id] = [workflow_value]
                workflow_value = [workflow_value]

            # Build/update reverse index
            for wf_id in workflow_value:
                if wf_id not in workflow_documents:
                    workflow_documents[wf_id] = []
                if doc_id not in workflow_documents[wf_id]:
                    workflow_documents[wf_id].append(doc_id)

        # Migrate old EnhancedDocumentManager "documents" to "document_details"
        if "documents" in registry and "document_details" not in registry:
            logger.info("Migrating legacy 'documents' section to 'document_details'")
            registry["document_details"] = registry.pop("documents")

        # Ensure document_details exists
        if "document_details" not in registry:
            registry["document_details"] = {}

        return registry
    
    def _save_registry_atomic(self):
        """Save registry atomically using temp file + rename"""
        import tempfile
        import os

        self.registry["last_updated"] = datetime.now().isoformat()

        # Write to temp file in same directory (ensures same filesystem)
        registry_dir = self.registry_file.parent
        fd, temp_path = tempfile.mkstemp(
            dir=registry_dir,
            prefix='.registry_',
            suffix='.tmp'
        )

        try:
            with os.fdopen(fd, 'w') as f:
                json.dump(self.registry, f, indent=2, default=str)

            # Atomic rename (POSIX guarantees atomicity)
            os.replace(temp_path, self.registry_file)

        except Exception as e:
            # Cleanup temp file on error
            try:
                os.unlink(temp_path)
            except:
                pass
            logger.error(f"Failed to save registry atomically: {e}")
            raise

    def _save_registry(self):
        """Save the document registry to disk atomically."""
        self._save_registry_atomic()

    def _link_document_to_workflow(self, doc_id: str, workflow_id: str, save: bool = False) -> bool:
        """
        Internal helper to link a document to a workflow (many-to-many).
        Updates both document_workflows and workflow_documents indices.

        Args:
            doc_id: Document identifier
            workflow_id: Workflow identifier
            save: Whether to save registry after linking (default False for batch operations)

        Returns:
            True if link was created (new), False if already existed
        """
        # Get existing workflows for this document
        existing = self.registry["document_workflows"].get(doc_id, [])
        if isinstance(existing, str):  # Migrate legacy format on-the-fly
            existing = [existing]
            self.registry["document_workflows"][doc_id] = existing

        # Add workflow if not already linked
        is_new = workflow_id not in existing
        if is_new:
            existing.append(workflow_id)
            self.registry["document_workflows"][doc_id] = existing

        # Update reverse index (workflow_documents)
        if "workflow_documents" not in self.registry:
            self.registry["workflow_documents"] = {}
        if workflow_id not in self.registry["workflow_documents"]:
            self.registry["workflow_documents"][workflow_id] = []
        if doc_id not in self.registry["workflow_documents"][workflow_id]:
            self.registry["workflow_documents"][workflow_id].append(doc_id)

        if save:
            self._save_registry()

        return is_new

    def link_document_to_workflow(
        self,
        doc_id: str = None,
        workflow_id: str = None,
        existing_doc_id: str = None,
        new_workflow_id: str = None,
        reuse_config: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Public method to link an existing document to a workflow.
        Used when reusing a document that already exists in the vector database.

        Supports two calling conventions:
        - Simple: link_document_to_workflow(doc_id, workflow_id)
        - Legacy: link_document_to_workflow(existing_doc_id=..., new_workflow_id=..., reuse_config=...)

        Args:
            doc_id: Document identifier (simple form)
            workflow_id: Workflow identifier (simple form)
            existing_doc_id: Existing document ID (legacy form)
            new_workflow_id: New workflow ID (legacy form)
            reuse_config: Optional configuration for reuse (legacy form)

        Returns:
            Result with status and linked workflows
        """
        # Handle legacy parameter names
        actual_doc_id = doc_id or existing_doc_id
        actual_workflow_id = workflow_id or new_workflow_id

        if not actual_doc_id or not actual_workflow_id:
            return {
                "success": False,
                "status": "error",
                "error": "Both document_id and workflow_id are required"
            }

        is_new = self._link_document_to_workflow(actual_doc_id, actual_workflow_id, save=True)

        # Get original workflow if available
        existing_workflows = self.registry["document_workflows"].get(actual_doc_id, [])
        original_workflow_id = existing_workflows[0] if existing_workflows and len(existing_workflows) > 1 else None

        result = {
            "success": True,
            "status": "success",
            "document_id": actual_doc_id,
            "workflow_id": actual_workflow_id,
            "new_workflow_id": actual_workflow_id,
            "is_new_link": is_new,
            "all_workflows": existing_workflows,
            "original_workflow_id": original_workflow_id
        }

        # Include reuse config info if provided
        if reuse_config:
            result["linked_combinations"] = reuse_config.get("reusable_combinations", [])
            result["chunks_available"] = reuse_config.get("reusable_embedding_count", 0)

        return result

    def get_documents_for_workflow(self, workflow_id: str) -> List[str]:
        """
        Get all document IDs associated with a specific workflow.

        Args:
            workflow_id: The workflow identifier

        Returns:
            List of document IDs belonging to this workflow
        """
        return self.registry.get("workflow_documents", {}).get(workflow_id, [])

    def get_chunks_for_workflow(
        self,
        workflow_id: str,
        collection_name: str,
        chunking_method: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve all chunks from a collection that belong to a workflow's documents.

        Args:
            workflow_id: The workflow identifier
            collection_name: The ChromaDB collection to query
            chunking_method: Optional filter for specific chunking method

        Returns:
            List of chunks with id, content, and metadata
        """
        doc_ids = self.get_documents_for_workflow(workflow_id)
        if not doc_ids:
            logger.warning(f"No documents found for workflow {workflow_id}")
            return []

        try:
            collection = self.client.get_collection(collection_name)

            # Build where filter
            if chunking_method:
                where_filter = {
                    "$and": [
                        {"document_id": {"$in": doc_ids}},
                        {"chunking_method": chunking_method}
                    ]
                }
            else:
                where_filter = {"document_id": {"$in": doc_ids}}

            results = collection.get(
                where=where_filter,
                include=["documents", "metadatas"]
            )

            chunks = []
            if results and results.get("ids"):
                for i, chunk_id in enumerate(results["ids"]):
                    chunks.append({
                        "id": chunk_id,
                        "chunk_id": chunk_id,
                        "content": results["documents"][i] if results.get("documents") else "",
                        "metadata": results["metadatas"][i] if results.get("metadatas") else {}
                    })

            logger.info(f"Retrieved {len(chunks)} chunks for workflow {workflow_id} from {collection_name}")
            return chunks

        except Exception as e:
            logger.error(f"Error getting chunks for workflow {workflow_id}: {e}")
            return []

    def get_workflows_for_document(self, doc_id: str) -> List[str]:
        """
        Get all workflow IDs that reference a specific document.

        Args:
            doc_id: Document identifier

        Returns:
            List of workflow IDs
        """
        workflows = self.registry.get("document_workflows", {}).get(doc_id, [])
        if isinstance(workflows, str):  # Legacy format
            return [workflows]
        return workflows

    def analyze_documents_for_reuse(
        self,
        documents: List[Dict[str, Any]],
        requested_chunking_methods: List[str],
        requested_embedding_models: List[str],
        target_workflow_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Analyze documents for potential reuse before processing.

        This method checks each document against the registry to determine:
        - If the document already exists (same content hash)
        - If a different version exists (same filename, different hash) -> version conflict
        - Which chunking/embedding combinations already exist vs need processing

        Args:
            documents: List of documents with 'filename' and 'content' keys
            requested_chunking_methods: List of chunking methods requested
            requested_embedding_models: List of embedding models requested
            target_workflow_id: Optional workflow ID for linking

        Returns:
            Analysis result with notifications for frontend
        """
        result = {
            "success": True,
            "requires_confirmation": False,
            "can_proceed": True,
            "documents": [],
            "notifications": [],
            "summary": {
                "new_documents": 0,
                "reused_documents": 0,
                "partial_reuse_documents": 0,
                "version_conflicts": 0,
                "total_documents": len(documents)
            }
        }

        for doc in documents:
            filename = doc.get("filename", doc.get("file_name", "unknown"))
            content = doc.get("content", "")
            new_hash = self._compute_document_hash(content) if content else None

            doc_analysis = {
                "filename": filename,
                "new_hash": new_hash,
                "status": "new",
                "notification": None,
                "existing_doc_id": None,
                "existing_workflow_ids": [],
                "reusable_combinations": [],
                "missing_combinations": [],
                "version_info": {
                    "existing_hash": None,
                    "is_different_version": False
                }
            }

            # Check if document exists by hash
            existing_by_hash = None
            for doc_id, stored_hash in self.registry.get("document_hashes", {}).items():
                if stored_hash == new_hash:
                    existing_by_hash = doc_id
                    break

            # Check if document exists by filename (for version conflict detection)
            existing_by_name = filename in self.registry.get("document_hashes", {})
            existing_name_hash = self.registry.get("document_hashes", {}).get(filename)

            if existing_by_hash:
                # Same content exists - can reuse
                doc_analysis["existing_doc_id"] = existing_by_hash
                doc_analysis["existing_workflow_ids"] = self.get_workflows_for_document(existing_by_hash)

                # Check what chunking/embedding combos already exist
                existing_methods = set()
                existing_models = set()

                for collection_name, collection_info in self.registry.get("global_collections", {}).items():
                    if existing_by_hash in collection_info.get("documents", {}):
                        doc_info = collection_info["documents"][existing_by_hash]
                        existing_methods.update(doc_info.get("chunking_methods", []))
                        # Get model from collection mapping
                        for (model, _chunk_type), coll_name in self.GLOBAL_COLLECTIONS.items():
                            if coll_name == collection_name:
                                existing_models.add(model)

                # Determine reusable vs missing combinations
                for method in requested_chunking_methods:
                    for model in requested_embedding_models:
                        combo = {"chunking_method": method, "embedding_model": model}
                        if method in existing_methods and model in existing_models:
                            doc_analysis["reusable_combinations"].append(combo)
                        else:
                            doc_analysis["missing_combinations"].append(combo)

                if doc_analysis["missing_combinations"]:
                    doc_analysis["status"] = "partial_reuse"
                    result["summary"]["partial_reuse_documents"] += 1
                    doc_analysis["notification"] = {
                        "type": "info",
                        "title": f"Partial Match: {filename}",
                        "message": f"Document exists with {len(doc_analysis['reusable_combinations'])} matching combination(s). Will process {len(doc_analysis['missing_combinations'])} additional combination(s).",
                        "document": filename,
                        "action_type": "partial_reuse"
                    }
                else:
                    doc_analysis["status"] = "full_reuse"
                    result["summary"]["reused_documents"] += 1
                    result["requires_confirmation"] = True
                    doc_analysis["notification"] = {
                        "type": "info",
                        "title": f"Document Already Exists: {filename}",
                        "message": f"This document is already processed in {len(doc_analysis['existing_workflow_ids'])} workflow(s). Click Continue to reuse existing embeddings.",
                        "document": filename,
                        "action_type": "reuse"
                    }

            elif existing_by_name and existing_name_hash != new_hash:
                # Same filename but different content - VERSION CONFLICT
                doc_analysis["status"] = "version_conflict"
                doc_analysis["version_info"]["existing_hash"] = existing_name_hash
                doc_analysis["version_info"]["is_different_version"] = True
                doc_analysis["existing_workflow_ids"] = self.get_workflows_for_document(filename)

                result["summary"]["version_conflicts"] += 1
                result["can_proceed"] = False
                result["requires_confirmation"] = True

                doc_analysis["notification"] = {
                    "type": "error",
                    "title": f"Version Conflict: {filename}",
                    "message": "A different version of this file exists. Remove this file or use Document Management to replace the existing version.",
                    "document": filename,
                    "action": {"label": "Go to Document Management", "url": "/document-management"},
                    "blocks_proceed": True
                }

            else:
                # New document
                doc_analysis["status"] = "new"
                result["summary"]["new_documents"] += 1
                # All combinations are new
                for method in requested_chunking_methods:
                    for model in requested_embedding_models:
                        doc_analysis["missing_combinations"].append({
                            "chunking_method": method,
                            "embedding_model": model
                        })

            if doc_analysis["notification"]:
                result["notifications"].append(doc_analysis["notification"])

            result["documents"].append(doc_analysis)

        # Set requires_confirmation if any documents need user attention
        if result["summary"]["reused_documents"] > 0 or result["summary"]["partial_reuse_documents"] > 0:
            result["requires_confirmation"] = True

        return result

    def _compute_document_hash(self, content: str) -> str:
        """Compute SHA-256 hash of document content for change detection."""
        return hashlib.sha256(content.encode('utf-8')).hexdigest()
    
    def _get_model_dimension(self, model_name: str) -> int:
        """Get expected dimension for embedding model."""
        if "pubmed" in model_name.lower() or "bert-base" in model_name.lower():
            return 768
        elif "bge-large" in model_name.lower() or "gte-large" in model_name.lower():
            return 1024
        else:
            return 384  # Default for smaller models
    
    def _check_collection_dimension_compatibility(self, collection_name: str, model_name: str) -> bool:
        """Check if a collection is compatible with the expected model dimension."""
        try:
            collection = self.client.get_collection(collection_name)
            expected_dim = self._get_model_dimension(model_name)
            
            # Check if collection has metadata about expected dimension
            collection_metadata = collection.metadata or {}
            stored_dim = collection_metadata.get("expected_dimension")
            
            if stored_dim is not None:
                return int(stored_dim) == expected_dim
            
            # If no metadata, check by sampling existing embeddings (if any)
            try:
                sample = collection.get(limit=1, include=['embeddings'])
                if sample['embeddings'] and len(sample['embeddings']) > 0:
                    actual_dim = len(sample['embeddings'][0])
                    return actual_dim == expected_dim
            except Exception:
                pass
            
            # If collection is empty, it's compatible
            return True
            
        except Exception as e:
            logger.error(f"Error checking collection dimension compatibility: {e}")
            return False
    
    def _create_dimension_specific_collection(self, base_name: str, model_name: str) -> str:
        """Create a dimension-specific collection name to avoid conflicts."""
        expected_dim = self._get_model_dimension(model_name)
        dimension_suffix = f"_{expected_dim}d"
        return f"{base_name}{dimension_suffix}"
    
    def _initialize_global_collections(self):
        """Initialize per-(model, chunk_type) collections if they don't exist."""
        for (model_name, chunk_type), collection_name in self.GLOBAL_COLLECTIONS.items():
            try:
                # Get expected dimension for this model
                expected_dim = self._get_model_dimension(model_name)

                # Create or get collection
                collection = self.client.get_or_create_collection(
                    name=collection_name,
                    metadata={
                        "model": model_name,
                        "chunk_type": chunk_type,
                        "type": "per_model_chunk_type",
                        "created_at": datetime.now().isoformat(),
                        "expected_dimension": expected_dim
                    }
                )

                # Initialize in registry if not exists
                if collection_name not in self.registry["global_collections"]:
                    self.registry["global_collections"][collection_name] = {
                        "model": model_name,
                        "chunk_type": chunk_type,
                        "documents": {},
                        "chunking_methods": [chunk_type],
                        "created_at": datetime.now().isoformat()
                    }
                else:
                    # Ensure legacy key is normalised
                    collection_info = self.registry["global_collections"][collection_name]
                    if "chunking_method" in collection_info:
                        collection_info.pop("chunking_method", None)
                    collection_info.setdefault("chunking_methods", [])
                
                logger.info(f"Initialized global collection: {collection_name} for {model_name}")
                
            except Exception as e:
                logger.error(f"Failed to create global collection {collection_name}: {e}")
                raise
        
        self._save_registry()
    
    @contextmanager
    def _atomic_transaction(self, operation_name: str):
        """
        Context manager for atomic operations with rollback capability.
        
        Args:
            operation_name: Name of the operation for logging
        """
        transaction_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        backup_path = self._transaction_backup_dir / f"backup_{transaction_id}"
        
        try:
            # Create backup before operation
            logger.info(f"Starting atomic transaction: {operation_name} (ID: {transaction_id})")
            self._create_registry_backup(backup_path)
            
            yield transaction_id
            
            # Transaction completed successfully - clean up backup
            if backup_path.exists():
                shutil.rmtree(backup_path)
            logger.info(f"Transaction completed successfully: {operation_name}")
            
        except Exception as e:
            # Transaction failed - rollback
            logger.error(f"Transaction failed: {operation_name} - {e}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            
            try:
                self._restore_registry_backup(backup_path)
                logger.info(f"Successfully rolled back transaction: {operation_name}")
            except Exception as rollback_error:
                logger.critical(f"CRITICAL: Failed to rollback transaction {operation_name}: {rollback_error}")
                logger.critical("Manual intervention may be required to restore database consistency")
            
            # Re-raise the original exception
            raise
    
    def _create_registry_backup(self, backup_path: Path) -> None:
        """
        Create a backup of the registry for rollback purposes.
        
        Args:
            backup_path: Path to store the backup
        """
        try:
            backup_path.mkdir(exist_ok=True)
            
            # Backup registry file
            if self.registry_file.exists():
                shutil.copy2(self.registry_file, backup_path / "document_registry.json")
            
            # Store current registry state in memory backup
            backup_registry_path = backup_path / "registry_state.json"
            with open(backup_registry_path, 'w') as f:
                json.dump(self.registry, f, indent=2, default=str)
                
            logger.debug(f"Created registry backup at {backup_path}")
            
        except Exception as e:
            logger.error(f"Failed to create registry backup: {e}")
            raise
    
    def _restore_registry_backup(self, backup_path: Path) -> None:
        """
        Restore registry from backup.
        
        Args:
            backup_path: Path to the backup
        """
        try:
            if not backup_path.exists():
                logger.error(f"Backup path does not exist: {backup_path}")
                return
            
            # Restore registry file
            backup_registry_file = backup_path / "document_registry.json"
            if backup_registry_file.exists():
                shutil.copy2(backup_registry_file, self.registry_file)
            
            # Restore in-memory registry state
            backup_state_file = backup_path / "registry_state.json"
            if backup_state_file.exists():
                with open(backup_state_file, 'r') as f:
                    self.registry = json.load(f)
            
            logger.info(f"Restored registry from backup: {backup_path}")
            
        except Exception as e:
            logger.error(f"Failed to restore registry backup: {e}")
            raise
    
    def _validate_registry_consistency(self) -> bool:
        """
        Validate that the registry is in a consistent state.

        Returns:
            True if registry is consistent
        """
        try:
            # Check basic structure (including new keys)
            required_keys = ["global_collections", "document_hashes", "document_workflows", "last_updated"]
            for key in required_keys:
                if key not in self.registry:
                    logger.error(f"Registry missing required key: {key}")
                    return False

            # Ensure new optional keys exist
            if "workflow_documents" not in self.registry:
                self.registry["workflow_documents"] = {}
            if "document_details" not in self.registry:
                self.registry["document_details"] = {}

            # Check consistency between different registry sections
            for doc_id in self.registry["document_hashes"]:
                if doc_id not in self.registry["document_workflows"]:
                    logger.warning(f"Document {doc_id} has hash but no workflow - auto-fixing")
                    self.registry["document_workflows"][doc_id] = []

            for doc_id in self.registry["document_workflows"]:
                if doc_id not in self.registry["document_hashes"]:
                    logger.warning(f"Document {doc_id} has workflow but no hash - skipping")
                    # Don't fail, just log warning

            return True

        except Exception as e:
            logger.error(f"Error validating registry consistency: {e}")
            return False
    
    def add_documents_to_global_collections(self, workflow_id: str, documents: List[Dict[str, Any]],
                                          chunks: List[Dict[str, Any]],
                                          embeddings: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """
        Add documents and their embeddings to the global collections.

        Args:
            workflow_id: Workflow identifier (for tracking document origins)
            documents: List of document metadata
            chunks: List of text chunks with metadata
            embeddings: Dictionary mapping model names to embedding arrays

        Returns:
            Results of the add operation
        """
        with self._atomic_transaction(f"add_documents_workflow_{workflow_id}"):
            results = {"added_documents": [], "skipped_documents": [], "errors": []}
            
            # Validate inputs before proceeding
            if not documents:
                logger.warning("No documents provided to add")
                return results
            
            if not chunks:
                logger.warning("No chunks provided to add")
                return results
            
            if not embeddings:
                logger.warning("No embeddings provided to add")
                return results
            
            # Group chunks by document
            chunks_by_doc = {}
            for chunk in chunks:
                doc_id = chunk.get("document_id")
                if not doc_id:
                    doc_id = chunk.get("document_name", "unknown")
                    logger.warning(f"Chunk missing document_id, using document_name: {doc_id}")
                
                if doc_id not in chunks_by_doc:
                    chunks_by_doc[doc_id] = []
                chunks_by_doc[doc_id].append(chunk)
            
            logger.info(f"Grouped {len(chunks)} chunks into {len(chunks_by_doc)} documents: {list(chunks_by_doc.keys())}")
            
            for document in documents:
                doc_id = document.get("id") or document.get("file_name", "unknown")
                content = document.get("content", "")
                content_hash = self._compute_document_hash(content)
                
                try:
                    # Get document chunks first
                    doc_chunks = chunks_by_doc.get(doc_id, [])
                    if not doc_chunks:
                        logger.warning(f"No chunks found for document {doc_id}")
                        continue
                    
                    # Collect ALL unique chunking methods from the chunks (not just the first one)
                    all_chunking_methods = sorted(set(
                        chunk.get("chunking_method", "default") for chunk in doc_chunks
                    )) if doc_chunks else ["default"]

                    # For backward compatibility, keep single method reference (first one)
                    chunking_method = all_chunking_methods[0] if all_chunking_methods else "default"

                    logger.debug(f"Document {doc_id} has chunking methods: {all_chunking_methods}")

                    # Track whether we actually added any data for this document
                    doc_added = False
                    doc_skip_reasons = []

                    # Add to the configured global collection for each embedding model
                    for model_name, model_embeddings in embeddings.items():
                        collection_name = self._get_global_collection_name(model_name)
                        if not collection_name:
                            logger.warning(f"No configured global collection for model '{model_name}'. Skipping document {doc_id}.")
                            continue
                        
                        # Fetch the global collection, creating it if needed (should already exist from initialization)
                        try:
                            collection = self.client.get_collection(collection_name)
                        except Exception:
                            expected_dim = self._get_model_dimension(model_name)
                            collection = self.client.get_or_create_collection(
                                name=collection_name,
                                metadata={
                                    "model": model_name,
                                    "type": "global_knowledge_base",
                                    "created_at": datetime.now().isoformat(),
                                    "expected_dimension": expected_dim
                                }
                            )
                            logger.info(f"Created global collection '{collection_name}' for model '{model_name}' on demand.")

                        # Prepare vectors and metadata for this document
                        chunk_ids: List[str] = []
                        chunk_embeddings: List[List[float]] = []
                        chunk_metadata: List[Dict[str, Any]] = []
                        chunk_texts: List[str] = []

                        collection_info = self.registry["global_collections"].setdefault(
                            collection_name,
                            {
                                "model": model_name,
                                "documents": {},
                                "chunking_methods": [],
                                "created_at": datetime.now().isoformat()
                            }
                        )

                        existing_doc_entry = collection_info["documents"].get(doc_id)
                        existing_methods = set(existing_doc_entry.get("chunking_methods", [])) if existing_doc_entry else set()
                        existing_hash = existing_doc_entry.get("content_hash") if existing_doc_entry else None

                        # Check which methods are new vs already stored
                        new_methods = set(all_chunking_methods) - existing_methods

                        # If ALL methods are already stored with identical content, skip to avoid duplicates
                        if not new_methods and existing_hash == content_hash:
                            reason = (f"All chunking methods {all_chunking_methods} already stored for model '{model_name}' "
                                      f"with identical content")
                            logger.info(f"{reason}; skipping document {doc_id} for {collection_name}")
                            doc_skip_reasons.append(reason)
                            continue

                        if new_methods:
                            logger.info(f"Document {doc_id}: Adding new methods {new_methods} to {collection_name} "
                                       f"(existing: {existing_methods})")

                        for i, chunk in enumerate(doc_chunks):
                            chunk_method = chunk.get("chunking_method", chunking_method)
                            safe_doc_id = re.sub(r'[^a-zA-Z0-9_-]', '_', str(doc_id))
                            safe_model_key = self._normalize_model_key(model_name) or "model"
                            safe_method_key = self._normalize_model_key(chunk_method) or "default"
                            chunk_id = f"{safe_doc_id}_{safe_model_key}_{safe_method_key}_chunk_{i}"
                            if i >= len(model_embeddings):
                                logger.warning(f"Missing embedding for chunk {i} in document {doc_id} (model {model_name})")
                                continue

                            embedding = model_embeddings[i]
                            chunk_ids.append(chunk_id)
                            chunk_embeddings.append(embedding.tolist())

                            metadata = {
                                "document_id": doc_id,
                                "chunk_index": i,
                                "chunk_id": chunk.get("chunk_id", i),
                                "model_name": model_name,
                                "collection_name": collection_name,
                                "chunking_method": chunk_method,
                                "workflow_id": workflow_id,
                                "content_hash": content_hash,
                                "added_at": datetime.now().isoformat(),
                                "source_workflow": workflow_id
                            }

                            if document:
                                if document.get("title"):
                                    metadata["title"] = document["title"]
                                if document.get("pmid"):
                                    metadata["pmid"] = document["pmid"]
                                if document.get("source"):
                                    metadata["source"] = document["source"]
                                if document.get("authors"):
                                    authors = document["authors"]
                                    if isinstance(authors, list):
                                        metadata["authors"] = ', '.join(authors)
                                    else:
                                        metadata["authors"] = str(authors)
                                if document.get("journal"):
                                    metadata["journal"] = document["journal"]
                                if document.get("publication_date"):
                                    metadata["publication_date"] = document["publication_date"]
                                if document.get("doi"):
                                    metadata["doi"] = document["doi"]

                            chunk_metadata.append(metadata)
                            chunk_content = chunk.get("content", "")
                            if not chunk_content:
                                logger.warning(f"Chunk {chunk_id} has empty content field. Chunk keys: {list(chunk.keys())}")
                            else:
                                logger.debug(f"Chunk {chunk_id} has content of length {len(chunk_content)}")
                            chunk_texts.append(chunk_content)

                        if chunk_embeddings:
                            collection.add(
                                ids=chunk_ids,
                                embeddings=chunk_embeddings,
                                metadatas=chunk_metadata,
                                documents=chunk_texts
                            )
                            logger.info(
                                f"Added {len(chunk_embeddings)} chunks for document {doc_id} to global collection {collection_name}"
                            )

                            # Update collection-level chunking methods with ALL methods
                            collection_methods = collection_info.setdefault("chunking_methods", [])
                            for method in all_chunking_methods:
                                if method not in collection_methods:
                                    collection_methods.append(method)

                            if not existing_doc_entry:
                                existing_doc_entry = {
                                    "added_at": datetime.now().isoformat(),
                                    "chunk_count": 0,
                                    "workflow_id": workflow_id,
                                    "chunking_methods": []
                                }

                            existing_doc_entry["content_hash"] = content_hash
                            existing_doc_entry["workflow_id"] = workflow_id
                            existing_doc_entry["chunk_count"] = len(doc_chunks)
                            existing_doc_entry["updated_at"] = datetime.now().isoformat()

                            # Update document-level chunking methods with ALL methods
                            doc_methods = existing_doc_entry.setdefault("chunking_methods", [])
                            for method in all_chunking_methods:
                                if method not in doc_methods:
                                    doc_methods.append(method)

                            collection_info["documents"][doc_id] = existing_doc_entry
                            doc_added = True
                        else:
                            reason = f"No embeddings available for model '{model_name}' ({len(doc_chunks)} chunks)"
                            logger.warning(reason)
                            doc_skip_reasons.append(reason)

                    if doc_added:
                        self.registry["document_hashes"][doc_id] = content_hash
                        # Use many-to-many linking
                        self._link_document_to_workflow(doc_id, workflow_id)

                        doc_chunk_methods = sorted({chunk.get("chunking_method", "unknown") for chunk in doc_chunks}) or ["unknown"]
                        results["added_documents"].append({
                            "document_id": doc_id,
                            "chunk_count": len(doc_chunks),
                            "models": list(embeddings.keys()),
                            "chunking_methods": doc_chunk_methods,
                            "workflow_id": workflow_id
                        })
                    else:
                        skip_reason = "; ".join(sorted(set(doc_skip_reasons))) if doc_skip_reasons else "No embeddings added"
                        results["skipped_documents"].append({
                            "document_id": doc_id,
                            "reason": skip_reason
                        })

                except Exception as e:
                    error_msg = f"Failed to add document {doc_id}: {e}"
                    logger.error(error_msg)
                    results["errors"].append({"document_id": doc_id, "error": str(e)})
                    # Don't just log - track critical failures

            # CRITICAL CHECK: Ensure no documents failed to embed
            if results["errors"]:
                error_summary = f"CRITICAL: {len(results['errors'])} documents failed to embed:\n"
                for error_entry in results["errors"]:
                    error_summary += f"  - Document '{error_entry['document_id']}': {error_entry['error']}\n"
                error_summary += f"\nSuccessfully embedded: {len(results['added_documents'])} documents"
                error_summary += f"\nThis will cause evaluation failures. Please fix errors and re-run workflow."
                logger.error(error_summary)
                # Raise exception to block workflow
                raise RuntimeError(error_summary)

            self._save_registry()

        return results

    def remove_documents_from_global_collections(self, document_ids: List[str]) -> Dict[str, Any]:
        """
        Remove documents from all global collections.

        Args:
            document_ids: List of document IDs to remove

        Returns:
            Results of the remove operation
        """
        results = {"removed_documents": [], "not_found_documents": [], "errors": []}
        # Workflow IDs touched by removals; must be collected before document_workflows[doc_id] is deleted
        affected_workflow_ids = set()

        with self._atomic_transaction(f"remove_documents_{len(document_ids)}_docs"):
            for doc_id in document_ids:
                if doc_id not in self.registry["document_hashes"]:
                    results["not_found_documents"].append(doc_id)
                    continue

                try:
                    # Remove from all collections
                    for (model_name, chunk_type), collection_name in self.GLOBAL_COLLECTIONS.items():
                        collection = self.client.get_collection(collection_name)

                        # Query by metadata to find all chunks for this document
                        query_result = collection.get(
                            where={"document_id": doc_id}
                        )

                        if query_result["ids"]:
                            collection.delete(ids=query_result["ids"])
                            logger.info(f"Removed {len(query_result['ids'])} chunks for document {doc_id} from {collection_name}")

                        # Update registry
                        collection_info = self.registry["global_collections"][collection_name]
                        if doc_id in collection_info["documents"]:
                            del collection_info["documents"][doc_id]

                    # Remove from global tracking
                    if doc_id in self.registry["document_hashes"]:
                        del self.registry["document_hashes"][doc_id]

                    # Remove from document_workflows and update workflow_documents reverse index
                    if doc_id in self.registry["document_workflows"]:
                        workflow_ids = self.registry["document_workflows"][doc_id]
                        if isinstance(workflow_ids, str):
                            workflow_ids = [workflow_ids]
                        for wf_id in workflow_ids:
                            affected_workflow_ids.add(wf_id)
                            if wf_id in self.registry.get("workflow_documents", {}):
                                wf_docs = self.registry["workflow_documents"][wf_id]
                                if doc_id in wf_docs:
                                    wf_docs.remove(doc_id)
                        del self.registry["document_workflows"][doc_id]

                    # Remove from document_details if exists
                    if doc_id in self.registry.get("document_details", {}):
                        del self.registry["document_details"][doc_id]

                    results["removed_documents"].append(doc_id)

                except Exception as e:
                    error_msg = f"Failed to remove document {doc_id}: {e}"
                    logger.error(error_msg)
                    results["errors"].append({"document_id": doc_id, "error": str(e)})

            # Check for empty workflows and mark for deletion (use affected_workflow_ids — document_workflows
            # entries for removed docs are already deleted above, so we cannot recover wf ids from it here)
            workflows_marked = []
            for wf_id in affected_workflow_ids:
                # Check if workflow now has zero documents
                remaining_docs = self.registry.get("workflow_documents", {}).get(wf_id, [])
                if not remaining_docs:
                    self._mark_workflow_for_deletion(wf_id, reason="all_documents_deleted")
                    workflows_marked.append(wf_id)
                    logger.info(f"Marked workflow {wf_id} for auto-deletion (no documents remaining)")

            results["workflows_marked_for_deletion"] = workflows_marked

            self._save_registry()

        return results

    def rebuild_registry_from_chromadb(self, batch_size: int = 500) -> Dict[str, Any]:
        """
        Rebuild the on-disk registry by scanning the existing Chroma collections.

        Args:
            batch_size: Number of records to pull from Chroma per request.

        Returns:
            Summary information about the rebuild operation.
        """
        summary: Dict[str, Any] = {
            "collections": [],
            "documents_indexed": 0,
            "vectors_indexed": 0,
            "batch_size": batch_size,
            "status": "success",
            "errors": []
        }

        new_registry: Dict[str, Any] = {
            "global_collections": {},
            "document_hashes": {},
            "document_workflows": {},  # doc_id -> [workflow_ids]
            "workflow_documents": {},  # workflow_id -> [doc_ids]
            "document_details": {},
            "last_updated": datetime.now().isoformat()
        }

        # Track content and workflows so we can compute hashes after scanning all collections
        doc_contents: Dict[str, List[str]] = defaultdict(list)
        doc_workflow_map: Dict[str, List[str]] = defaultdict(list)  # Now stores list of workflows

        for (model_name, chunk_type), collection_name in self.GLOBAL_COLLECTIONS.items():
            collection_info = {
                "model": model_name,
                "chunk_type": chunk_type,
                "documents": {},
                "chunking_methods": [],
                "created_at": datetime.now().isoformat(),
                "updated_at": datetime.now().isoformat()
            }
            new_registry["global_collections"][collection_name] = collection_info

            try:
                collection = self.client.get_collection(collection_name)
            except Exception as exc:
                error_msg = f"Collection '{collection_name}' unavailable: {exc}"
                logger.warning(error_msg)
                summary["errors"].append({"collection": collection_name, "error": str(exc)})
                summary["collections"].append({
                    "collection": collection_name,
                    "model": model_name,
                    "vector_count": 0,
                    "status": "missing"
                })
                continue

            try:
                total_vectors = collection.count()
            except Exception as exc:
                error_msg = f"Unable to count vectors for '{collection_name}': {exc}"
                logger.warning(error_msg)
                summary["errors"].append({"collection": collection_name, "error": str(exc)})
                total_vectors = 0

            summary["collections"].append({
                "collection": collection_name,
                "model": model_name,
                "vector_count": total_vectors,
                "status": "scanned"
            })
            summary["vectors_indexed"] += total_vectors

            if total_vectors == 0:
                continue

            logger.info("Rebuilding registry from collection '%s' (%s vectors)", collection_name, total_vectors)

            offset = 0
            while offset < total_vectors:
                limit = min(batch_size, total_vectors - offset)
                try:
                    result = collection.get(
                        limit=limit,
                        offset=offset,
                        include=['metadatas', 'documents']
                    )
                except Exception as exc:
                    error_msg = f"Failed to read batch at offset {offset} for '{collection_name}': {exc}"
                    logger.error(error_msg)
                    summary["errors"].append({"collection": collection_name, "error": str(exc), "offset": offset})
                    summary["status"] = "partial"
                    break

                ids = result.get("ids", []) or []
                metadatas = result.get("metadatas", []) or []
                documents = result.get("documents", []) or []
                batch_size_actual = len(ids)

                if batch_size_actual == 0:
                    logger.warning(
                        "Empty batch returned while rebuilding registry for '%s' (offset=%s, limit=%s)",
                        collection_name, offset, limit
                    )
                    break

                offset += batch_size_actual

                for idx, chunk_id in enumerate(ids):
                    metadata = metadatas[idx] or {}
                    chunk_text = documents[idx] if idx < len(documents) else ""

                    document_id = (
                        metadata.get("document_id")
                        or metadata.get("document_name")
                        or metadata.get("doc_id")
                    )
                    if not document_id and "_chunk_" in chunk_id:
                        document_id = chunk_id.split("_chunk_")[0]
                    if not document_id:
                        document_id = chunk_id

                    chunk_method = (
                        metadata.get("chunking_method")
                        or metadata.get("method")
                        or "unknown"
                    )
                    workflow_id = (
                        metadata.get("workflow_id")
                        or metadata.get("source_workflow")
                        or metadata.get("workflow")
                    )

                    doc_entry = collection_info["documents"].setdefault(
                        document_id,
                        {
                            "chunk_count": 0,
                            "chunking_methods": [],
                            "workflow_id": workflow_id,
                            "content_hash": None,
                            "first_added_at": metadata.get("added_at") or metadata.get("ingested_at"),
                            "updated_at": datetime.now().isoformat()
                        }
                    )
                    doc_entry["chunk_count"] += 1

                    if workflow_id and not doc_entry.get("workflow_id"):
                        doc_entry["workflow_id"] = workflow_id

                    if chunk_method not in doc_entry["chunking_methods"]:
                        doc_entry["chunking_methods"].append(chunk_method)

                    if chunk_method not in collection_info["chunking_methods"]:
                        collection_info["chunking_methods"].append(chunk_method)

                    if chunk_text:
                        doc_contents[document_id].append(chunk_text)
                    # Collect all workflow_ids for each document (many-to-many)
                    if workflow_id and workflow_id not in doc_workflow_map[document_id]:
                        doc_workflow_map[document_id].append(workflow_id)

            # Ensure chunking methods are stable
            collection_info["chunking_methods"] = sorted(set(collection_info["chunking_methods"]))
            for document_data in collection_info["documents"].values():
                document_data["chunking_methods"] = sorted(set(document_data["chunking_methods"]))

        # Compute hashes based on collected chunk content
        for document_id, parts in doc_contents.items():
            combined_text = "".join(parts)
            content_hash = self._compute_document_hash(combined_text) if combined_text else self._compute_document_hash(document_id)
            new_registry["document_hashes"][document_id] = content_hash

            for collection_name, collection_data in new_registry["global_collections"].items():
                if document_id in collection_data["documents"]:
                    collection_data["documents"][document_id]["content_hash"] = content_hash

        # Build document_workflows (doc -> [workflows]) and workflow_documents (workflow -> [docs])
        for doc_id, workflow_ids in doc_workflow_map.items():
            if workflow_ids:
                new_registry["document_workflows"][doc_id] = workflow_ids
                for wf_id in workflow_ids:
                    if wf_id not in new_registry["workflow_documents"]:
                        new_registry["workflow_documents"][wf_id] = []
                    if doc_id not in new_registry["workflow_documents"][wf_id]:
                        new_registry["workflow_documents"][wf_id].append(doc_id)

        summary["documents_indexed"] = len(new_registry["document_hashes"])

        self.registry = new_registry
        self._save_registry()
        logger.info(
            "Registry rebuild complete: %s documents indexed across %s collections",
            summary["documents_indexed"],
            len(summary["collections"])
        )

        return summary
    
    def _cleanup_workflow_registry_entries(self, workflow_id: str) -> Dict[str, Any]:
        """
        Comprehensive cleanup of all registry entries for a specific workflow.
        This method removes all workflow-related entries in one atomic operation.
        
        Args:
            workflow_id: Workflow ID to cleanup
            
        Returns:
            Results of the cleanup operation
        """
        cleanup_results = {
            "workflow_id": workflow_id,
            "documents_cleaned": 0,
            "hashes_cleaned": 0,
            "workflow_entries_cleaned": 0,
            "collection_entries_cleaned": 0,
            "errors": [],
            "status": "success"
        }
        
        try:
            # Find all documents that belong to this workflow (using reverse index or scanning)
            workflow_documents = self.registry.get("workflow_documents", {}).get(workflow_id, [])

            # Fallback: scan document_workflows if reverse index not populated
            if not workflow_documents:
                for doc_id, doc_workflows in self.registry["document_workflows"].items():
                    if isinstance(doc_workflows, str):
                        if doc_workflows == workflow_id:
                            workflow_documents.append(doc_id)
                    elif isinstance(doc_workflows, list) and workflow_id in doc_workflows:
                        workflow_documents.append(doc_id)

            if not workflow_documents:
                cleanup_results["status"] = "success"
                cleanup_results["errors"].append(f"No documents found for workflow {workflow_id}")
                return cleanup_results

            # Clean up all registry entries for this workflow
            for doc_id in workflow_documents:
                try:
                    # Check if document belongs to multiple workflows
                    doc_workflows = self.registry["document_workflows"].get(doc_id, [])
                    if isinstance(doc_workflows, str):
                        doc_workflows = [doc_workflows]

                    if len(doc_workflows) > 1:
                        # Document is shared - only unlink from this workflow
                        doc_workflows.remove(workflow_id)
                        self.registry["document_workflows"][doc_id] = doc_workflows
                        cleanup_results["workflow_entries_cleaned"] += 1
                        logger.info(f"Unlinked document {doc_id} from workflow {workflow_id} (still used by {len(doc_workflows)} other workflows)")
                    else:
                        # Document only belongs to this workflow - full delete
                        if doc_id in self.registry["document_hashes"]:
                            del self.registry["document_hashes"][doc_id]
                            cleanup_results["hashes_cleaned"] += 1

                        if doc_id in self.registry["document_workflows"]:
                            del self.registry["document_workflows"][doc_id]
                            cleanup_results["workflow_entries_cleaned"] += 1

                        if doc_id in self.registry.get("document_details", {}):
                            del self.registry["document_details"][doc_id]

                        # Remove from all global collections
                        for collection_name, collection_info in self.registry["global_collections"].items():
                            if doc_id in collection_info["documents"]:
                                del collection_info["documents"][doc_id]
                                cleanup_results["collection_entries_cleaned"] += 1

                        cleanup_results["documents_cleaned"] += 1

                except Exception as e:
                    error_msg = f"Failed to cleanup registry entries for document {doc_id}: {e}"
                    cleanup_results["errors"].append({"document_id": doc_id, "error": str(e)})
                    logger.error(error_msg)

            # Clean up workflow_documents reverse index
            if workflow_id in self.registry.get("workflow_documents", {}):
                del self.registry["workflow_documents"][workflow_id]
            
            # Save the cleaned registry
            try:
                self._save_registry()
                logger.info(f"Successfully cleaned registry for workflow {workflow_id}: {cleanup_results['documents_cleaned']} documents")
            except Exception as e:
                error_msg = f"Failed to save cleaned registry: {e}"
                cleanup_results["errors"].append({"error": str(e), "type": "save_error"})
                cleanup_results["status"] = "partial"
                logger.error(error_msg)
            
            # Determine final status
            if cleanup_results["errors"]:
                if cleanup_results["documents_cleaned"] > 0:
                    cleanup_results["status"] = "partial"
                else:
                    cleanup_results["status"] = "failed"
            
        except Exception as e:
            error_msg = f"Failed to cleanup registry for workflow {workflow_id}: {e}"
            cleanup_results["errors"].append({"error": str(e), "type": "cleanup_error"})
            cleanup_results["status"] = "failed"
            logger.error(error_msg)
        
        return cleanup_results

    def _mark_workflow_for_deletion(self, workflow_id: str, reason: str):
        """
        Mark workflow for async deletion (non-blocking).

        Args:
            workflow_id: Workflow ID to mark for deletion
            reason: Reason for deletion (e.g., "all_documents_deleted")
        """
        if "workflow_metadata" not in self.registry:
            self.registry["workflow_metadata"] = {}

        self.registry["workflow_metadata"][workflow_id] = {
            "status": "pending_deletion",
            "marked_for_deletion_at": datetime.now().isoformat(),
            "deletion_reason": reason
        }
        self._save_registry()
        logger.info(f"Marked workflow {workflow_id} for deletion (reason: {reason})")

    def delete_workflow_from_collection(self, collection_name: str, workflow_id: str) -> Dict[str, Any]:
        """
        Delete all documents from a specific collection that belong to a specific workflow.
        
        Args:
            collection_name: Name of the collection to delete from
            workflow_id: Workflow ID to delete
            
        Returns:
            Results of the delete operation with detailed status
        """
        with self._atomic_transaction(f"delete_workflow_{workflow_id}_from_{collection_name}"):
            results = {
                "deleted_chunks": 0, 
                "deleted_documents": 0,
                "collection_name": collection_name,
                "workflow_id": workflow_id,
                "errors": [],
                "warnings": [],
                "status": "success"
            }
        
        try:
            # Get the collection
            collection = self.client.get_collection(collection_name)
            
            # Find all documents that belong to this workflow (using reverse index or scanning)
            workflow_documents = self.registry.get("workflow_documents", {}).get(workflow_id, [])

            # Fallback: scan document_workflows if reverse index not populated
            if not workflow_documents:
                for doc_id, doc_workflows in self.registry["document_workflows"].items():
                    if isinstance(doc_workflows, str):
                        if doc_workflows == workflow_id:
                            workflow_documents.append(doc_id)
                    elif isinstance(doc_workflows, list) and workflow_id in doc_workflows:
                        workflow_documents.append(doc_id)

            if not workflow_documents:
                results["warnings"].append(f"No documents found for workflow {workflow_id} in collection {collection_name}")
                logger.info(f"No documents found for workflow {workflow_id} in collection {collection_name}")
                return results
            
            # Track deletion progress for atomic operation
            successful_deletions = 0
            failed_deletions = 0
            
            # Delete chunks for each document in this workflow
            for doc_id in workflow_documents:
                try:
                    # Query by metadata to find all chunks for this document
                    query_result = collection.get(
                        where={"document_id": doc_id}
                    )
                    
                    if query_result["ids"]:
                        # Delete the chunks
                        collection.delete(ids=query_result["ids"])
                        results["deleted_chunks"] += len(query_result["ids"])
                        successful_deletions += 1
                        logger.info(f"Deleted {len(query_result['ids'])} chunks for document {doc_id} from {collection_name}")
                    else:
                        results["warnings"].append(f"No chunks found for document {doc_id} in collection {collection_name}")
                    
                    # Note: Registry cleanup is now handled separately for atomicity
                    
                except Exception as e:
                    error_msg = f"Failed to delete document {doc_id} from {collection_name}: {e}"
                    results["errors"].append({"document_id": doc_id, "error": str(e), "type": "deletion_error"})
                    logger.error(error_msg)
                    failed_deletions += 1
            
            # Perform comprehensive registry cleanup if we had successful deletions
            if successful_deletions > 0:
                cleanup_results = self._cleanup_workflow_registry_entries(workflow_id)
                
                # Merge cleanup results
                results["deleted_documents"] = cleanup_results["documents_cleaned"]
                results["registry_cleanup"] = cleanup_results
                
                # Update overall status based on cleanup results
                if cleanup_results["status"] == "failed":
                    results["status"] = "partial"
                    results["warnings"].append("Registry cleanup failed")
                elif cleanup_results["status"] == "partial":
                    results["status"] = "partial"
                    results["warnings"].append("Partial registry cleanup")
                
                logger.info(f"Registry cleanup completed for workflow {workflow_id}: {cleanup_results['documents_cleaned']} documents cleaned")
            
            # Determine overall status
            if failed_deletions > 0:
                if successful_deletions > 0:
                    results["status"] = "partial"
                    results["warnings"].append(f"Partially successful: {successful_deletions} successful, {failed_deletions} failed")
                else:
                    results["status"] = "failed"
            else:
                results["status"] = "success"
            
            logger.info(f"Deleted {results['deleted_chunks']} chunks for workflow {workflow_id} from {collection_name} (status: {results['status']})")
            
        except Exception as e:
            error_msg = f"Failed to delete workflow {workflow_id} from {collection_name}: {e}"
            logger.error(error_msg)
            results["errors"].append({"workflow_id": workflow_id, "error": str(e), "type": "collection_error"})
            results["status"] = "failed"

            return results

    def delete_workflow_complete(self, workflow_id: str, force: bool = False) -> Dict[str, Any]:
        """
        Complete workflow deletion - canonical method.

        Safety: Re-checks that workflow has no documents before proceeding.
        Uses existing cleanup_workflow_registry() for registry cleanup.

        Args:
            workflow_id: Workflow ID to delete
            force: If True, skip the empty check and delete anyway

        Returns:
            Results dictionary with status and details
        """
        # Safety check: verify workflow is truly empty (unless forced)
        if not force:
            remaining_docs = self.registry.get("workflow_documents", {}).get(workflow_id, [])
            if remaining_docs:
                # Unmark if documents were added concurrently
                if workflow_id in self.registry.get("workflow_metadata", {}):
                    self.registry["workflow_metadata"][workflow_id]["status"] = "active"
                    self._save_registry()
                    logger.info(f"Workflow {workflow_id} not deleted - has {len(remaining_docs)} documents")
                return {"status": "aborted", "reason": f"Workflow has {len(remaining_docs)} documents"}

        # Create backup for rollback
        registry_backup = json.dumps(self.registry)
        result = {
            "registry_cleaned": False,
            "chromadb_cleaned": False,
            "filesystem_cleaned": False,
            "errors": []
        }

        try:
            # Step 1: Clean registry (uses existing method)
            cleanup_result = self.cleanup_workflow_registry(workflow_id)
            result["registry_cleaned"] = cleanup_result["status"] in ["success", "partial"]
            if cleanup_result.get("errors"):
                result["errors"].extend(cleanup_result["errors"])

            # Step 2: Remove from ChromaDB collections
            chromadb_errors = []
            for (model_name, chunk_type), collection_name in self.GLOBAL_COLLECTIONS.items():
                try:
                    delete_result = self.delete_workflow_from_collection(collection_name, workflow_id)
                    if delete_result.get("errors"):
                        chromadb_errors.extend(delete_result["errors"])
                except Exception as e:
                    chromadb_errors.append(f"ChromaDB cleanup failed for {collection_name}: {e}")
                    logger.error(f"Error cleaning {collection_name} for workflow {workflow_id}: {e}")

            if chromadb_errors:
                result["errors"].extend(chromadb_errors)
            result["chromadb_cleaned"] = len(chromadb_errors) == 0

            # Step 3: Delete workflow directory
            workflow_dir = Path("./workflow_results") / workflow_id
            if workflow_dir.exists():
                try:
                    shutil.rmtree(workflow_dir)
                    result["filesystem_cleaned"] = True
                    logger.info(f"Deleted workflow directory: {workflow_dir}")
                except Exception as e:
                    result["errors"].append(f"Failed to delete workflow directory: {e}")
                    logger.error(f"Error deleting workflow directory {workflow_dir}: {e}")
            else:
                result["filesystem_cleaned"] = True  # Nothing to delete

            # Mark as deleted in metadata
            if "workflow_metadata" in self.registry and workflow_id in self.registry["workflow_metadata"]:
                self.registry["workflow_metadata"][workflow_id]["status"] = "deleted"
                self.registry["workflow_metadata"][workflow_id]["deleted_at"] = datetime.now().isoformat()
                self._save_registry()

            logger.info(f"Workflow {workflow_id} deletion completed: registry={result['registry_cleaned']}, chromadb={result['chromadb_cleaned']}, filesystem={result['filesystem_cleaned']}")
            return {"status": "success", "details": result}

        except Exception as e:
            # Rollback on failure
            logger.error(f"Error during workflow deletion, rolling back: {e}")
            try:
                self.registry = json.loads(registry_backup)
                self._save_registry()
                logger.info(f"Successfully rolled back registry for workflow {workflow_id}")
            except Exception as rollback_error:
                logger.error(f"Failed to rollback registry: {rollback_error}")
                result["errors"].append(f"Rollback failed: {rollback_error}")

            result["errors"].append(f"Rollback triggered: {e}")
            return {"status": "failed", "details": result}

    def get_global_collections_status(self) -> Dict[str, Any]:
        """
        Get status of all global collections.
        
        Returns:
            Status information for all global collections
        """
        # Count unique workflows (handling both legacy string and new list format)
        all_workflows = set()
        for workflow_val in self.registry["document_workflows"].values():
            if isinstance(workflow_val, list):
                all_workflows.update(workflow_val)
            elif workflow_val:
                all_workflows.add(workflow_val)

        status = {
            "collections": {},
            "total_documents": len(self.registry["document_hashes"]),
            "total_workflows": len(all_workflows),
            "dimension_issues": []
        }
        
        for (model_name, chunk_type), collection_name in self.GLOBAL_COLLECTIONS.items():
            try:
                collection = self.client.get_collection(collection_name)

                # Get actual count from collection
                count = collection.count()

                # Get document count from registry
                collection_info = self.registry["global_collections"].get(collection_name, {})
                doc_count = len(collection_info.get("documents", {}))

                # Check dimension compatibility
                expected_dim = self._get_model_dimension(model_name)
                dimension_compatible = self._check_collection_dimension_compatibility(collection_name, model_name)
                
                # Get actual dimension if possible
                actual_dim = None
                try:
                    sample = collection.get(limit=1, include=['embeddings'])
                    if sample['embeddings'] and len(sample['embeddings']) > 0:
                        actual_dim = len(sample['embeddings'][0])
                except Exception:
                    pass
                
                status["collections"][collection_name] = {
                    "model_name": model_name,
                    "chunk_count": count,
                    "document_count": doc_count,
                    "created_at": collection_info.get("created_at"),
                    "status": "ready" if count > 0 else "empty",
                    "display_name": model_name.split('/')[-1],
                    "expected_dimension": expected_dim,
                    "actual_dimension": actual_dim,
                    "dimension_compatible": dimension_compatible
                }
                
                # Track dimension issues
                if not dimension_compatible and actual_dim:
                    status["dimension_issues"].append({
                        "collection": collection_name,
                        "model": model_name,
                        "expected_dim": expected_dim,
                        "actual_dim": actual_dim,
                        "issue": f"Collection has {actual_dim}D embeddings but model expects {expected_dim}D"
                    })
            except Exception as e:
                status["collections"][collection_name] = {
                    "model_name": model_name,
                    "error": str(e),
                    "status": "error",
                    "chunk_count": 0,
                    "document_count": 0,
                    "display_name": model_name.split('/')[-1]  # Add display name for UI
                }
        
        return status
    
    def list_documents_by_workflow(self, workflow_id: str = None) -> List[Dict[str, Any]]:
        """
        List documents, optionally filtered by workflow.
        
        Args:
            workflow_id: Optional workflow ID to filter by
            
        Returns:
            List of documents with their metadata
        """
        documents = []

        for doc_id, content_hash in self.registry["document_hashes"].items():
            doc_workflows = self.registry["document_workflows"].get(doc_id, [])
            if isinstance(doc_workflows, str):
                doc_workflows = [doc_workflows]

            # Filter by workflow if specified
            if workflow_id and workflow_id not in doc_workflows:
                continue
            
            # Get document info from one of the collections (they should all have the same doc info)
            doc_info = None
            for collection_name, collection_info in self.registry["global_collections"].items():
                if doc_id in collection_info["documents"]:
                    doc_info = collection_info["documents"][doc_id].copy()
                    break
            
            if doc_info:
                doc_info.update({
                    "document_id": doc_id,
                    "content_hash": content_hash,
                    "workflow_id": doc_workflow
                })
                documents.append(doc_info)
        
        return documents
    
    def query_collection(self, model_name: str, query_embeddings: np.ndarray,
                        top_k: int = 10, where_filter: Dict = None,
                        chunk_method: str = None) -> List[Dict]:
        """
        Query a specific per-(model, chunk_type) collection.

        Args:
            model_name: Which model's collection to query
            query_embeddings: Query embeddings
            top_k: Number of results to return
            where_filter: Optional metadata filter
            chunk_method: Chunk type to query (e.g. 'recursive', 'semantic', 'propositional')

        Returns:
            Query results with metadata
        """
        collection_name = self._get_global_collection_name(model_name, chunk_method)
        if not collection_name:
            raise ValueError(f"Unknown model/chunk combination: {model_name}/{chunk_method}")
        collection = self.client.get_collection(collection_name)
        
        results = collection.query(
            query_embeddings=query_embeddings.tolist(),
            n_results=top_k,
            where=where_filter,
            include=['documents', 'metadatas', 'distances']
        )
        
        # Format results
        formatted_results = []
        for i, (doc, metadata, distance) in enumerate(zip(
            results['documents'][0], 
            results['metadatas'][0], 
            results['distances'][0]
        )):
            formatted_results.append({
                'rank': i + 1,
                'content': doc,
                'metadata': metadata,
                'similarity_score': 1 - distance,
                'distance': distance
            })
        
        return formatted_results
    
    def get_collection_mapping(self) -> List[Dict[str, Any]]:
        """
        Get mapping information for the global collections.
        
        Returns:
            List of collection mapping information
        """
        mappings = []
        
        for (model_name, chunk_type), collection_name in self.GLOBAL_COLLECTIONS.items():
            try:
                collection = self.client.get_collection(collection_name)
                collection_info = self.registry["global_collections"][collection_name]

                # Get model dimension from collection metadata or infer from model name
                if 'pubmed' in model_name.lower():
                    dimension = 768
                else:
                    dimension = 1024

                # Get collection ID from ChromaDB
                collection_id = collection.id

                mappings.append({
                    'collection_name': collection_name,
                    'collection_id': collection_id,
                    'model_name': model_name,
                    'dimension': dimension,
                    'document_count': len(collection_info["documents"]),
                    'type': 'global_knowledge_base'
                })
                
            except Exception as e:
                logger.error(f"Error getting mapping for {collection_name}: {e}")
        
        return mappings
    
    def _extract_title_from_pubmed_content(self, doc_id: str) -> Optional[str]:
        """Extract title from PubMed document content if available."""
        try:
            # Try to get content from any collection that has this document
            for (model_name, chunk_type), collection_name in self.GLOBAL_COLLECTIONS.items():
                try:
                    collection = self.client.get_collection(collection_name)
                    result = collection.get(
                        where={"document_id": doc_id},
                        limit=1,
                        include=['documents']
                    )
                    if result['documents']:
                        content = result['documents'][0]
                        # PubMed documents typically start with "Title: ..."
                        if content.startswith("Title: "):
                            lines = content.split('\n')
                            title_line = lines[0].replace("Title: ", "").strip()
                            if title_line and len(title_line) > 5:  # Basic validation
                                return title_line[:100]  # Limit length
                        break
                except Exception:
                    continue
        except Exception as e:
            logger.warning(f"Error extracting title from {doc_id}: {e}")
        return None

    def list_all_documents_detailed(self) -> List[Dict[str, Any]]:
        """
        List all documents with detailed information including file paths and metadata.

        Returns:
            List of documents with detailed metadata
        """
        documents = []

        for doc_id, content_hash in self.registry["document_hashes"].items():
            doc_workflows = self.registry["document_workflows"].get(doc_id, [])
            if isinstance(doc_workflows, str):
                doc_workflows = [doc_workflows]
            # Use first workflow for display purposes
            doc_workflow = doc_workflows[0] if doc_workflows else None

            # Get document info from collections
            doc_info = None
            chunk_counts = {}
            total_chunks = 0
            document_metadata = {}
            content_length = 0
            
            for collection_name, collection_info in self.registry["global_collections"].items():
                if doc_id in collection_info["documents"]:
                    if doc_info is None:
                        doc_info = collection_info["documents"][doc_id].copy()
                    
                    # Get chunk count for this model
                    model_name = None
                    for (model, _chunk_type), coll_name in self.GLOBAL_COLLECTIONS.items():
                        if coll_name == collection_name:
                            model_name = model.split('/')[-1]
                            break
                    
                    if model_name:
                        chunk_counts[model_name] = collection_info["documents"][doc_id].get("chunk_count", 0)
                        total_chunks += chunk_counts[model_name]
                    
                    # Try to get additional metadata from ChromaDB (for titles, etc.)
                    if not document_metadata:  # Only fetch once
                        try:
                            collection = self.client.get_collection(collection_name)
                            # Query for any chunk of this document to get metadata
                            query_result = collection.get(
                                where={"document_id": doc_id},
                                limit=1,
                                include=['metadatas', 'documents']
                            )
                            if query_result["metadatas"]:
                                # Extract metadata from the first chunk
                                chunk_metadata = query_result["metadatas"][0]
                                document_metadata = {
                                    "title": chunk_metadata.get("title"),
                                    "pmid": chunk_metadata.get("pmid"),
                                    "source": chunk_metadata.get("source"),
                                    "authors": chunk_metadata.get("authors"),
                                    "journal": chunk_metadata.get("journal"),
                                    "publication_date": chunk_metadata.get("publication_date"),
                                    "doi": chunk_metadata.get("doi"),
                                    "chunking_method": chunk_metadata.get("chunking_method", "recursive")  # Default to recursive instead of unknown
                                }
                                
                                # Get content length from the document content
                                if query_result["documents"] and query_result["documents"][0] is not None:
                                    content_length = len(query_result["documents"][0])
                        except Exception as e:
                            logger.warning(f"Could not fetch metadata for document {doc_id}: {e}")
            
            if doc_info:
                # Extract filename/title from various sources
                display_name = doc_id  # Default fallback
                
                # For PubMed documents, prefer the title
                if document_metadata.get("title"):
                    display_name = document_metadata["title"]
                    # Limit title length for display
                    if len(display_name) > 80:
                        display_name = display_name[:77] + "..."
                elif document_metadata.get("pmid"):
                    display_name = f"PubMed {document_metadata['pmid']}"
                elif doc_info.get('filename'):
                    display_name = doc_info['filename']
                elif doc_id.endswith('.pdf') or doc_id.endswith('.txt') or doc_id.endswith('.docx'):
                    display_name = doc_id
                elif self._is_uuid(doc_id):
                    # Handle UUID document IDs - try to get filename from workflow data
                    workflow_id = doc_workflow
                    if workflow_id:
                        filename = self._get_filename_from_workflow(workflow_id, doc_id)
                        if filename:
                            display_name = filename
                        else:
                            # Fallback for UUID documents without filename info
                            display_name = f"Document {doc_id[:8]}..."
                    else:
                        display_name = f"Document {doc_id[:8]}..."
                
                # Determine file type
                if document_metadata.get("pmid"):
                    file_type = "PUBMED"
                elif display_name.endswith('.pdf') or doc_id.endswith('.pdf'):
                    file_type = "PDF"
                elif display_name.endswith('.docx') or doc_id.endswith('.docx'):
                    file_type = "DOCX"
                elif display_name.endswith('.txt') or doc_id.endswith('.txt'):
                    file_type = "TXT"
                else:
                    file_type = "UNKNOWN"
                
                # Set the proper title for display
                document_title = display_name
                if document_metadata.get("title") and document_metadata["title"] != "Unknown Title":
                    # Use the actual title from metadata for PubMed documents
                    document_title = document_metadata["title"]
                elif document_metadata.get("pmid"):
                    # Try to extract title from content for PubMed documents
                    title_from_content = self._extract_title_from_pubmed_content(doc_id)
                    if title_from_content:
                        document_title = title_from_content
                        document_metadata["title"] = title_from_content
                    else:
                        # Fallback for PubMed documents without title
                        document_title = f"PubMed Article {document_metadata['pmid']}"
                elif doc_id.startswith("pubmed_") and doc_id.endswith(".txt"):
                    # Extract PMID from filename for orphaned PubMed documents
                    pmid = doc_id.replace("pubmed_", "").replace(".txt", "")
                    
                    # Try to get title from document content if available
                    title_from_content = self._extract_title_from_pubmed_content(doc_id)
                    if title_from_content:
                        document_title = title_from_content
                        document_metadata["title"] = title_from_content
                    else:
                        document_title = f"PubMed Article {pmid}"
                    
                    # Mark as PubMed even if metadata is missing
                    document_metadata["pmid"] = pmid
                    document_metadata["source"] = "pubmed"
                    # Set a reasonable default chunking method for PubMed documents
                    if not document_metadata.get("chunking_method") or document_metadata.get("chunking_method") == "unknown":
                        document_metadata["chunking_method"] = "recursive"
                
                document_detail = {
                    "document_id": doc_id,
                    "filename": display_name,
                    "title": document_title,  # Use proper title for template compatibility
                    "original_filename": doc_info.get('filename', doc_id),
                    "content_hash": content_hash,
                    "workflow_id": doc_workflow,
                    "added_at": doc_info.get("added_at"),
                    "total_chunks": total_chunks // len(chunk_counts) if chunk_counts else 0,  # Average since each model has same chunks
                    "chunk_counts_by_model": chunk_counts,
                    "models": list(chunk_counts.keys()),
                    "file_type": file_type,
                    "metadata": document_metadata,
                    "is_pubmed": bool(document_metadata.get("pmid")),
                    "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{document_metadata.get('pmid')}/" if document_metadata.get("pmid") else None,
                    "content_length": content_length,
                    "processed_at": doc_info.get("added_at"),  # Use added_at as processed_at for consistency
                    "chunking_method": document_metadata.get("chunking_method", "unknown")
                }
                documents.append(document_detail)
        
        # Sort by added date (newest first)
        documents.sort(key=lambda x: x.get("added_at", ""), reverse=True)
        return documents
    
    def _is_uuid(self, doc_id: str) -> bool:
        """Check if a string is a UUID."""
        import re
        uuid_pattern = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', re.IGNORECASE)
        return bool(uuid_pattern.match(doc_id))
    
    def _get_filename_from_workflow(self, workflow_id: str, doc_id: str) -> str:
        """Try to get filename from workflow data."""
        try:
            workflow_root = get_root(create=False)

            # Try to load workflow status from main file first
            workflow_status_file = workflow_root / "workflow_status.json"
            if workflow_status_file.exists():
                with open(workflow_status_file, 'r') as f:
                    workflow_status = json.load(f)

                if workflow_id in workflow_status:
                    workflow_data = workflow_status[workflow_id]
                    uploaded_files = workflow_data.get('uploaded_files', [])

                    if len(uploaded_files) == 1:
                        return Path(uploaded_files[0]).name

            # Try individual status file directory
            individual_status_file = workflow_root / "workflow_status" / f"{workflow_id}.json"
            if individual_status_file.exists():
                with open(individual_status_file, 'r') as f:
                    workflow_data = json.load(f)

                uploaded_files = workflow_data.get('uploaded_files', [])
                if len(uploaded_files) == 1:
                    return Path(uploaded_files[0]).name

            # Fallback to workflow_result.json inside workflow directory
            workflow_dirs = get_workflow_dirs(workflow_id, base_dir=workflow_root, create=False)
            workflow_result_path = workflow_dirs["workflow_dir"] / "workflow_result.json"
            if workflow_result_path.exists():
                with open(workflow_result_path, 'r') as f:
                    workflow_result = json.load(f)

                uploaded_files = workflow_result.get('uploaded_files', [])
                if len(uploaded_files) == 1:
                    return Path(uploaded_files[0]).name

            return None
        except Exception as e:
            logger.warning(f"Error getting filename from workflow {workflow_id}: {e}")
            return None
    
    def replace_document(self, old_doc_id: str, new_document: Dict[str, Any], 
                        new_chunks: List[Dict[str, Any]], new_embeddings: Dict[str, np.ndarray],
                        workflow_id: str) -> Dict[str, Any]:
        """
        Replace an existing document with a new version.
        
        Args:
            old_doc_id: ID of document to replace
            new_document: New document metadata
            new_chunks: New chunks for the document
            new_embeddings: New embeddings for all models
            workflow_id: Workflow ID for tracking
            
        Returns:
            Results of the replacement operation
        """
        # First remove the old document
        remove_result = self.remove_documents_from_global_collections([old_doc_id])
        
        if old_doc_id not in remove_result["removed_documents"]:
            return {
                "status": "error",
                "error": f"Failed to remove old document {old_doc_id}",
                "remove_result": remove_result
            }
        
        # Add the new document
        add_result = self.add_documents_to_global_collections(
            workflow_id=workflow_id,
            documents=[new_document],
            chunks=new_chunks,
            embeddings=new_embeddings
        )
        
        return {
            "status": "success",
            "old_document_id": old_doc_id,
            "new_document_id": new_document.get("id"),
            "remove_result": remove_result,
            "add_result": add_result
        }
    
    def get_document_details(self, doc_id: str) -> Dict[str, Any]:
        """
        Get detailed information about a specific document.
        
        Args:
            doc_id: Document ID
            
        Returns:
            Detailed document information
        """
        if doc_id not in self.registry["document_hashes"]:
            return {"error": f"Document {doc_id} not found"}

        doc_workflows = self.registry["document_workflows"].get(doc_id, [])
        if isinstance(doc_workflows, str):
            doc_workflows = [doc_workflows]
        content_hash = self.registry["document_hashes"][doc_id]
        
        # Get detailed info from collections
        collections_info = {}
        total_chunks = 0
        
        for (model_name, chunk_type), collection_name in self.GLOBAL_COLLECTIONS.items():
            if doc_id in self.registry["global_collections"].get(collection_name, {}).get("documents", {}):
                doc_info = self.registry["global_collections"][collection_name]["documents"][doc_id]
                chunk_count = doc_info.get("chunk_count", 0)

                collections_info[f"{model_name}/{chunk_type}"] = {
                    "collection_name": collection_name,
                    "chunk_count": chunk_count,
                    "added_at": doc_info.get("added_at"),
                    "model_name": model_name,
                    "chunk_type": chunk_type,
                }

                total_chunks += chunk_count

        # Get document metadata from ChromaDB for title/filename
        document_metadata = {}
        filename = doc_id  # Default fallback

        for (model_name, chunk_type), collection_name in self.GLOBAL_COLLECTIONS.items():
            if doc_id in self.registry["global_collections"][collection_name]["documents"]:
                try:
                    collection = self.client.get_collection(collection_name)
                    # Query for any chunk of this document to get metadata
                    query_result = collection.get(
                        where={"document_id": doc_id},
                        limit=1,
                        include=['metadatas']
                    )
                    if query_result["metadatas"]:
                        # Extract metadata from the first chunk
                        chunk_metadata = query_result["metadatas"][0]
                        document_metadata = {
                            "title": chunk_metadata.get("title"),
                            "pmid": chunk_metadata.get("pmid"),
                            "source": chunk_metadata.get("source"),
                            "authors": chunk_metadata.get("authors"),
                            "journal": chunk_metadata.get("journal"),
                            "publication_date": chunk_metadata.get("publication_date"),
                            "doi": chunk_metadata.get("doi")
                        }
                        
                        # Determine filename/title
                        if document_metadata.get("title"):
                            filename = document_metadata["title"]
                            # Limit title length for display
                            if len(filename) > 80:
                                filename = filename[:77] + "..."
                        elif document_metadata.get("pmid"):
                            filename = f"PubMed {document_metadata['pmid']}"
                        elif doc_id.endswith('.pdf') or doc_id.endswith('.txt') or doc_id.endswith('.docx'):
                            filename = doc_id
                        break  # Only need to fetch once
                except Exception as e:
                    logger.warning(f"Could not fetch metadata for document {doc_id}: {e}")
                break  # Only need to check one collection
        
        return {
            "document_id": doc_id,
            "filename": filename,
            "content_hash": content_hash,
            "workflow_ids": doc_workflows,  # Now a list of workflow IDs
            "workflow_id": doc_workflows[0] if doc_workflows else None,  # Backward compat
            "total_chunks": total_chunks,
            "collections": collections_info,
            "models_count": len(collections_info),
            "metadata": document_metadata
        } 

    def cleanup_workflow_registry(self, workflow_id: str) -> Dict[str, Any]:
        """
        Public method to clean up all registry entries for a specific workflow.
        This can be called independently for manual cleanup or recovery operations.
        
        Args:
            workflow_id: Workflow ID to cleanup
            
        Returns:
            Results of the cleanup operation
        """
        return self._cleanup_workflow_registry_entries(workflow_id)
    
    def verify_registry_consistency(self) -> Dict[str, Any]:
        """
        Verify the consistency of the registry by checking for orphaned entries
        and cross-referencing between different registry sections.
        
        Returns:
            Consistency check results
        """
        consistency_results = {
            "status": "consistent",
            "issues": [],
            "orphaned_hashes": [],
            "orphaned_workflows": [],
            "orphaned_collection_entries": [],
            "missing_entries": []
        }
        
        try:
            # Check for orphaned document_hashes (hashes without workflow entries)
            for doc_id in self.registry["document_hashes"]:
                if doc_id not in self.registry["document_workflows"]:
                    consistency_results["orphaned_hashes"].append(doc_id)
            
            # Check for orphaned document_workflows (workflow entries without hashes)
            for doc_id in self.registry["document_workflows"]:
                if doc_id not in self.registry["document_hashes"]:
                    consistency_results["orphaned_workflows"].append(doc_id)
            
            # Check for orphaned collection entries
            for collection_name, collection_info in self.registry["global_collections"].items():
                for doc_id in collection_info["documents"]:
                    if doc_id not in self.registry["document_hashes"]:
                        consistency_results["orphaned_collection_entries"].append({
                            "collection": collection_name,
                            "document_id": doc_id
                        })
            
            # Check for missing collection entries
            for doc_id in self.registry["document_hashes"]:
                found_in_collections = False
                for collection_name, collection_info in self.registry["global_collections"].items():
                    if doc_id in collection_info["documents"]:
                        found_in_collections = True
                        break
                if not found_in_collections:
                    consistency_results["missing_entries"].append(doc_id)
            
            # Determine overall status
            total_issues = (
                len(consistency_results["orphaned_hashes"]) +
                len(consistency_results["orphaned_workflows"]) +
                len(consistency_results["orphaned_collection_entries"]) +
                len(consistency_results["missing_entries"])
            )
            
            if total_issues > 0:
                consistency_results["status"] = "inconsistent"
                consistency_results["issues"].append(f"Found {total_issues} consistency issues")
            else:
                consistency_results["issues"].append("Registry is consistent")
            
            logger.info(f"Registry consistency check: {consistency_results['status']} ({total_issues} issues)")
            
        except Exception as e:
            consistency_results["status"] = "error"
            consistency_results["issues"].append(f"Error during consistency check: {str(e)}")
            logger.error(f"Error during registry consistency check: {e}")
        
        return consistency_results
    
    def repair_registry_inconsistencies(self) -> Dict[str, Any]:
        """
        Attempt to repair registry inconsistencies by removing orphaned entries.
        
        Returns:
            Results of the repair operation
        """
        repair_results = {
            "status": "success",
            "repaired_entries": 0,
            "errors": [],
            "details": {}
        }
        
        try:
            # First check for inconsistencies
            consistency_check = self.verify_registry_consistency()
            
            if consistency_check["status"] == "consistent":
                repair_results["details"]["message"] = "No inconsistencies found"
                return repair_results
            
            # Remove orphaned hashes
            for doc_id in consistency_check["orphaned_hashes"]:
                try:
                    del self.registry["document_hashes"][doc_id]
                    repair_results["repaired_entries"] += 1
                except Exception as e:
                    repair_results["errors"].append(f"Failed to remove orphaned hash {doc_id}: {e}")
            
            # Remove orphaned workflow entries
            for doc_id in consistency_check["orphaned_workflows"]:
                try:
                    del self.registry["document_workflows"][doc_id]
                    repair_results["repaired_entries"] += 1
                except Exception as e:
                    repair_results["errors"].append(f"Failed to remove orphaned workflow entry {doc_id}: {e}")
            
            # Remove orphaned collection entries
            for entry in consistency_check["orphaned_collection_entries"]:
                try:
                    collection_name = entry["collection"]
                    doc_id = entry["document_id"]
                    del self.registry["global_collections"][collection_name]["documents"][doc_id]
                    repair_results["repaired_entries"] += 1
                except Exception as e:
                    repair_results["errors"].append(f"Failed to remove orphaned collection entry {doc_id} from {collection_name}: {e}")
            
            # Save the repaired registry
            try:
                self._save_registry()
                repair_results["details"]["message"] = f"Repaired {repair_results['repaired_entries']} entries"
            except Exception as e:
                repair_results["errors"].append(f"Failed to save repaired registry: {e}")
                repair_results["status"] = "partial"
            
            # Check if repair was successful
            if repair_results["errors"]:
                repair_results["status"] = "partial" if repair_results["repaired_entries"] > 0 else "failed"
            
            logger.info(f"Registry repair completed: {repair_results['repaired_entries']} entries repaired")
            
        except Exception as e:
            repair_results["status"] = "failed"
            repair_results["errors"].append(f"Error during registry repair: {e}")
            logger.error(f"Error during registry repair: {e}")
        
        return repair_results 

    def verify_document_workflow_consistency(self) -> Dict[str, Any]:
        """
        Verify that all documents in the registry are properly linked to workflows
        and exist in the vector database collections.
        
        Returns:
            Dictionary with verification results
        """
        results = {
            "total_documents": len(self.registry["document_hashes"]),
            "documents_with_workflows": 0,
            "documents_in_collections": 0,
            "orphaned_documents": [],
            "missing_from_collections": [],
            "inconsistent_documents": []
        }
        
        for doc_id, content_hash in self.registry["document_hashes"].items():
            doc_workflows = self.registry["document_workflows"].get(doc_id, [])
            if isinstance(doc_workflows, str):
                doc_workflows = [doc_workflows]

            # Check if document has at least one workflow
            if doc_workflows:
                results["documents_with_workflows"] += 1
            else:
                results["orphaned_documents"].append(doc_id)
            
            # Check if document exists in collections
            doc_in_collections = False
            for collection_name in self.GLOBAL_COLLECTIONS.values():
                if doc_id in self.registry["global_collections"][collection_name]["documents"]:
                    doc_in_collections = True
                    break
            
            if doc_in_collections:
                results["documents_in_collections"] += 1
            else:
                results["missing_from_collections"].append(doc_id)
            
            # Check for inconsistencies
            if doc_workflow and not doc_in_collections:
                results["inconsistent_documents"].append({
                    "doc_id": doc_id,
                    "workflow_id": doc_workflow,
                    "issue": "Has workflow but not in collections"
                })
            elif not doc_workflow and doc_in_collections:
                results["inconsistent_documents"].append({
                    "doc_id": doc_id,
                    "workflow_id": None,
                    "issue": "In collections but no workflow"
                })
        
        return results
    
    def cleanup_orphaned_documents(self) -> Dict[str, Any]:
        """
        Clean up documents that are orphaned (no workflow) or missing from collections.
        
        Returns:
            Results of the cleanup operation
        """
        verification = self.verify_document_workflow_consistency()
        
        cleaned_documents = []
        errors = []
        
        # Remove orphaned documents (no workflow)
        for doc_id in verification["orphaned_documents"]:
            try:
                remove_result = self.remove_documents_from_global_collections([doc_id])
                if doc_id in remove_result.get("removed_documents", []):
                    cleaned_documents.append({
                        "doc_id": doc_id,
                        "reason": "orphaned",
                        "status": "removed"
                    })
                else:
                    errors.append({
                        "doc_id": doc_id,
                        "reason": "orphaned",
                        "error": "Failed to remove"
                    })
            except Exception as e:
                errors.append({
                    "doc_id": doc_id,
                    "reason": "orphaned",
                    "error": str(e)
                })
        
        # Remove documents missing from collections
        for doc_id in verification["missing_from_collections"]:
            try:
                # Remove from registry only
                if doc_id in self.registry["document_hashes"]:
                    del self.registry["document_hashes"][doc_id]
                if doc_id in self.registry["document_workflows"]:
                    del self.registry["document_workflows"][doc_id]
                
                cleaned_documents.append({
                    "doc_id": doc_id,
                    "reason": "missing_from_collections",
                    "status": "removed_from_registry"
                })
            except Exception as e:
                errors.append({
                    "doc_id": doc_id,
                    "reason": "missing_from_collections",
                    "error": str(e)
                })
        
        # Save updated registry
        self._save_registry()
        
        return {
            "cleaned_documents": cleaned_documents,
            "errors": errors,
            "total_cleaned": len(cleaned_documents),
            "total_errors": len(errors)
        }
    
    # ========================================================================
    # Incremental Update Methods
    # ========================================================================
    
    def get_document_chunks(self, doc_id: str) -> List[Dict[str, Any]]:
        """
        Retrieve all chunks for a document from all collections.
        
        Args:
            doc_id: Document identifier
            
        Returns:
            List of chunks with their content and metadata
        """
        all_chunks = []
        
        for (model_name, chunk_type), collection_name in self.GLOBAL_COLLECTIONS.items():
            try:
                collection = self.client.get_collection(collection_name)

                # Query all chunks for this document
                result = collection.get(
                    where={"document_id": doc_id},
                    include=['documents', 'metadatas', 'embeddings']
                )
                
                if result['ids']:
                    for i, chunk_id in enumerate(result['ids']):
                        chunk_data = {
                            'chunk_id': chunk_id,
                            'content': result['documents'][i] if i < len(result['documents']) else '',
                            'metadata': result['metadatas'][i] if i < len(result['metadatas']) else {},
                            'embedding': result['embeddings'][i] if i < len(result['embeddings']) else None,
                            'model_name': model_name,
                            'collection_name': collection_name
                        }
                        all_chunks.append(chunk_data)
                        
            except Exception as e:
                logger.error(f"Error retrieving chunks from {collection_name}: {e}")
        
        return all_chunks
    
    def update_document_chunks(
        self,
        doc_id: str,
        chunks_to_update: List[Dict[str, Any]],
        workflow_id: str
    ) -> Dict[str, Any]:
        """
        Update specific chunks of a document without full reprocessing.
        
        Args:
            doc_id: Document identifier
            chunks_to_update: List of chunks with updated content and embeddings
            workflow_id: Workflow identifier
            
        Returns:
            Results of the update operation
        """
        with self._atomic_transaction(f"update_chunks_{doc_id}"):
            results = {"updated_chunks": 0, "errors": []}
            
            for chunk_data in chunks_to_update:
                try:
                    chunk_id = chunk_data['chunk_id']
                    collection_name = chunk_data['collection_name']
                    
                    collection = self.client.get_collection(collection_name)
                    
                    # Update the chunk
                    collection.update(
                        ids=[chunk_id],
                        embeddings=[chunk_data['embedding']],
                        documents=[chunk_data['content']],
                        metadatas=[{
                            **chunk_data['metadata'],
                            'updated_at': datetime.now().isoformat(),
                            'workflow_id': workflow_id
                        }]
                    )
                    
                    results["updated_chunks"] += 1
                    
                except Exception as e:
                    error_msg = f"Failed to update chunk {chunk_data.get('chunk_id')}: {e}"
                    logger.error(error_msg)
                    results["errors"].append(error_msg)
            
            # Update document metadata using many-to-many linking
            self._link_document_to_workflow(doc_id, workflow_id, save=False)

            self._save_registry()
            
            return results
    
    def delete_chunk_ids(self, chunk_ids: List[str], collection_name: str = None) -> Dict[str, Any]:
        """
        Delete specific chunks by their IDs.
        
        Args:
            chunk_ids: List of chunk IDs to delete
            collection_name: Optional specific collection, otherwise all collections
            
        Returns:
            Results of the delete operation
        """
        results = {"deleted_chunks": 0, "errors": []}
        
        collections_to_check = (
            [collection_name] if collection_name 
            else list(self.GLOBAL_COLLECTIONS.values())
        )
        
        for coll_name in collections_to_check:
            try:
                collection = self.client.get_collection(coll_name)
                
                # Check which chunks exist in this collection
                existing = collection.get(ids=chunk_ids, include=[])
                existing_ids = existing['ids']
                
                if existing_ids:
                    collection.delete(ids=existing_ids)
                    results["deleted_chunks"] += len(existing_ids)
                    logger.info(f"Deleted {len(existing_ids)} chunks from {coll_name}")
                    
            except Exception as e:
                error_msg = f"Error deleting chunks from {coll_name}: {e}"
                logger.error(error_msg)
                results["errors"].append(error_msg)
        
        return results
    
    def validate_chunk_consistency(self, doc_id: str) -> Dict[str, Any]:
        """
        Validate that chunks are consistent across all collections for a document.
        
        Args:
            doc_id: Document identifier
            
        Returns:
            Dictionary with consistency validation results
        """
        consistency = {
            "is_consistent": True,
            "issues": [],
            "chunk_counts": {},
            "orphaned_chunks": []
        }
        
        # Get chunk counts from each collection
        for (model_name, chunk_type), collection_name in self.GLOBAL_COLLECTIONS.items():
            try:
                collection = self.client.get_collection(collection_name)
                result = collection.get(
                    where={"document_id": doc_id},
                    include=[]
                )
                chunk_count = len(result['ids'])
                consistency["chunk_counts"][collection_name] = chunk_count
                
            except Exception as e:
                consistency["issues"].append(
                    f"Error checking {collection_name}: {e}"
                )
                consistency["is_consistent"] = False
        
        # Check if all collections have same chunk count
        chunk_counts = list(consistency["chunk_counts"].values())
        if len(set(chunk_counts)) > 1:
            consistency["is_consistent"] = False
            consistency["issues"].append(
                f"Inconsistent chunk counts across collections: {consistency['chunk_counts']}"
            )
        
        # Check registry consistency
        if doc_id in self.registry["document_hashes"]:
            if doc_id not in self.registry["document_workflows"]:
                consistency["issues"].append(
                    f"Document {doc_id} has hash but no workflow"
                )
                consistency["is_consistent"] = False
        
        return consistency

    def analyze_documents_for_reuse(
        self,
        file_paths: List[str],
        requested_chunking_methods: List[str],
        requested_embedding_models: List[str]
    ) -> Dict[str, Any]:
        """
        Analyze documents to determine what can be reused from existing workflows.

        This method checks each document against the registry and ChromaDB to identify:
        - Documents that already exist with the exact requested configuration (full reuse)
        - Documents that exist but need additional processing (partial reuse)
        - Documents that are completely new (no reuse)

        Args:
            file_paths: List of file paths to analyze
            requested_chunking_methods: List of chunking methods requested for new workflow
            requested_embedding_models: List of embedding models requested for new workflow

        Returns:
            Dictionary containing detailed analysis for each document:
            {
                'has_reusable_data': bool,
                'documents': [
                    {
                        'filename': str,
                        'file_path': str,
                        'file_hash': str,
                        'status': 'new' | 'partial_reuse' | 'full_reuse',
                        'existing_doc_id': str | None,
                        'existing_workflow_id': str | None,
                        'reusable_combinations': [...],
                        'embed_only_combinations': [...],
                        'new_combinations': [...],
                        'summary': str
                    }
                ],
                'summary': {
                    'total_documents': int,
                    'new_documents': int,
                    'partial_reuse_documents': int,
                    'full_reuse_documents': int,
                    'total_chunks_reusable': int,
                    'total_embeddings_reusable': int
                }
            }
        """
        logger.info(f"Analyzing {len(file_paths)} documents for potential reuse")

        # Map model name variants to base prefix (used to construct collection names as {base}_{chunk_method})
        model_name_map = {
            'pubmed-bert': 'pubmedbert',
            'pubmedbert': 'pubmedbert',
            'neuml/pubmedbert-base-embeddings': 'pubmedbert',
            'microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract': 'pubmedbert',
            'bge-large': 'bge_large',
            'BAAI/bge-large-en-v1.5': 'bge_large',
            'gte-large': 'gte_large',
            'Alibaba-NLP/gte-large-en-v1.5': 'gte_large',
            'med-gte-hybrid': 'med_gte_hybrid',
            'MedAI-HS/med-gte-hybrid': 'med_gte_hybrid',
        }

        result = {
            'has_reusable_data': False,
            'documents': [],
            'summary': {
                'total_documents': len(file_paths),
                'new_documents': 0,
                'partial_reuse_documents': 0,
                'full_reuse_documents': 0,
                'total_chunks_reusable': 0,
                'total_embeddings_reusable': 0
            }
        }

        for file_path in file_paths:
            doc_analysis = self._analyze_single_document(
                file_path,
                requested_chunking_methods,
                requested_embedding_models,
                model_name_map
            )
            result['documents'].append(doc_analysis)

            # Update summary
            if doc_analysis['status'] == 'new':
                result['summary']['new_documents'] += 1
            elif doc_analysis['status'] == 'partial_reuse':
                result['summary']['partial_reuse_documents'] += 1
                result['has_reusable_data'] = True
            elif doc_analysis['status'] == 'full_reuse':
                result['summary']['full_reuse_documents'] += 1
                result['has_reusable_data'] = True

            result['summary']['total_chunks_reusable'] += doc_analysis.get('reusable_chunk_count', 0)
            result['summary']['total_embeddings_reusable'] += doc_analysis.get('reusable_embedding_count', 0)

        logger.info(f"Analysis complete: {result['summary']}")
        return result

    def _analyze_single_document(
        self,
        file_path: str,
        requested_chunking_methods: List[str],
        requested_embedding_models: List[str],
        model_name_map: Dict[str, str]
    ) -> Dict[str, Any]:
        """
        Analyze a single document for reuse potential.

        Returns detailed information about what can be reused for this document.
        """
        filename = Path(file_path).name

        # Calculate file hash
        try:
            with open(file_path, 'rb') as f:
                file_hash = hashlib.sha256(f.read()).hexdigest()
        except Exception as e:
            logger.error(f"Failed to calculate hash for {file_path}: {e}")
            return {
                'filename': filename,
                'file_path': file_path,
                'file_hash': None,
                'status': 'new',
                'error': str(e),
                'existing_doc_id': None,
                'existing_workflow_id': None,
                'reusable_combinations': [],
                'embed_only_combinations': [],
                'new_combinations': [(m, e) for m in requested_chunking_methods for e in requested_embedding_models],
                'summary': f"Error reading file: {e}"
            }

        # Look up document in registry by file hash
        existing_doc = self._find_document_by_hash(file_hash)

        if not existing_doc:
            # Check by filename as fallback (content hash)
            existing_doc = self._find_document_by_name(filename)

        if not existing_doc:
            # Document is completely new
            all_combinations = [(m, e) for m in requested_chunking_methods for e in requested_embedding_models]
            return {
                'filename': filename,
                'file_path': file_path,
                'file_hash': file_hash,
                'status': 'new',
                'existing_doc_id': None,
                'existing_workflow_id': None,
                'reusable_combinations': [],
                'embed_only_combinations': [],
                'new_combinations': all_combinations,
                'reusable_chunk_count': 0,
                'reusable_embedding_count': 0,
                'summary': 'New document - requires full processing'
            }

        # Document exists - analyze what's available
        existing_doc_id = existing_doc['document_id']
        existing_workflow_id = existing_doc.get('workflow_id')
        existing_doc_name = existing_doc.get('document_name', filename)

        # Build matrix of what exists per collection (model) and chunking method
        existing_combinations = set()
        existing_chunks_by_method = {}
        total_reusable_chunks = 0
        total_reusable_embeddings = 0

        # Primary source: Check the 'documents' section which has complete info
        # about all chunking methods and embedding models used
        doc_full_info = existing_doc  # Already contains the full document info

        # Get the complete lists of what was processed
        existing_chunking_methods = set(doc_full_info.get('chunking_methods', []))
        existing_embedding_models = set(doc_full_info.get('embedding_models', []))
        chunks_by_method_from_doc = doc_full_info.get('chunks_by_method', {})

        # Map model short names to base prefix for collection name construction
        model_to_base = {
            'pubmed-bert': 'pubmedbert',
            'pubmedbert': 'pubmedbert',
            'bge-large': 'bge_large',
            'gte-large': 'gte_large',
            'med-gte-hybrid': 'med_gte_hybrid',
        }

        # Build existing combinations from the documents section
        # If a chunking method and embedding model both exist, the combination exists
        for method in existing_chunking_methods:
            for model in existing_embedding_models:
                base = model_to_base.get(model, model)
                collection_name = f"{base}_{method}"
                existing_combinations.add((method, collection_name))
                if method not in existing_chunks_by_method:
                    existing_chunks_by_method[method] = chunks_by_method_from_doc.get(method, 0)

        # Also check global_collections as fallback/additional source
        for collection_name, collection_info in self.registry.get('global_collections', {}).items():
            # Get the model key from collection name
            model_key = collection_name  # e.g., 'pubmedbert_recursive'

            # Check if this document exists in this collection
            doc_entry = collection_info.get('documents', {}).get(existing_doc_name)
            if not doc_entry:
                # Try with document ID
                doc_entry = collection_info.get('documents', {}).get(existing_doc_id)

            if doc_entry:
                chunk_count = doc_entry.get('chunk_count', 0)
                for method in doc_entry.get('chunking_methods', []):
                    existing_combinations.add((method, model_key))
                    if method not in existing_chunks_by_method:
                        existing_chunks_by_method[method] = chunk_count

        logger.debug(f"Document {filename}: existing_combinations={existing_combinations}, "
                    f"existing_chunks_by_method={existing_chunks_by_method}")

        # Categorize requested combinations
        reusable_combinations = []
        embed_only_combinations = []
        new_combinations = []

        for method in requested_chunking_methods:
            for model in requested_embedding_models:
                # Construct per-(model, chunk_type) collection name
                base = model_name_map.get(model, model_name_map.get(model.lower(), model))
                collection_name = f"{base}_{method}"

                if (method, collection_name) in existing_combinations:
                    # Already have this exact combination
                    reusable_combinations.append({
                        'chunking_method': method,
                        'embedding_model': model,
                        'collection': collection_name,
                        'action': 'reuse',
                        'chunk_count': existing_chunks_by_method.get(method, 0)
                    })
                    total_reusable_embeddings += existing_chunks_by_method.get(method, 0)
                elif method in existing_chunks_by_method:
                    # Chunks exist, just need new embedding
                    embed_only_combinations.append({
                        'chunking_method': method,
                        'embedding_model': model,
                        'collection': collection_name,
                        'action': 'embed_only',
                        'chunk_count': existing_chunks_by_method.get(method, 0),
                        'note': f'Reuse {existing_chunks_by_method.get(method, 0)} existing chunks'
                    })
                    total_reusable_chunks += existing_chunks_by_method.get(method, 0)
                else:
                    # Need full processing
                    new_combinations.append({
                        'chunking_method': method,
                        'embedding_model': model,
                        'collection': collection_name,
                        'action': 'full_process'
                    })

        # Determine overall status
        if not new_combinations and not embed_only_combinations:
            status = 'full_reuse'
            summary = f'All {len(reusable_combinations)} combination(s) already exist - can fully reuse'
        elif reusable_combinations or embed_only_combinations:
            status = 'partial_reuse'
            parts = []
            if reusable_combinations:
                parts.append(f'{len(reusable_combinations)} fully reusable')
            if embed_only_combinations:
                parts.append(f'{len(embed_only_combinations)} need embedding only')
            if new_combinations:
                parts.append(f'{len(new_combinations)} need full processing')
            summary = ', '.join(parts)
        else:
            status = 'new'
            summary = 'No existing data matches - requires full processing'

        return {
            'filename': filename,
            'file_path': file_path,
            'file_hash': file_hash,
            'status': status,
            'existing_doc_id': existing_doc_id,
            'existing_doc_name': existing_doc_name,
            'existing_workflow_id': existing_workflow_id,
            'reusable_combinations': reusable_combinations,
            'embed_only_combinations': embed_only_combinations,
            'new_combinations': new_combinations,
            'reusable_chunk_count': total_reusable_chunks,
            'reusable_embedding_count': total_reusable_embeddings,
            'existing_methods': list(existing_chunks_by_method.keys()),
            'summary': summary
        }

    def _iter_registry_document_entries(self):
        """
        Yield consolidated document entries from all supported registry sections.

        The registry historically used both `documents` and `document_details`.
        Reuse detection must inspect both to avoid false negatives.
        """
        seen_doc_ids = set()
        for section_name in ("documents", "document_details"):
            section = self.registry.get(section_name, {})
            if not isinstance(section, dict):
                continue
            for doc_id, doc_info in section.items():
                if doc_id in seen_doc_ids or not isinstance(doc_info, dict):
                    continue
                seen_doc_ids.add(doc_id)
                yield doc_id, doc_info

    def _find_document_by_hash(self, file_hash: str) -> Optional[Dict[str, Any]]:
        """
        Find an existing document in the registry by its file hash.

        Args:
            file_hash: SHA-256 hash of the file content

        Returns:
            Document info dict if found, None otherwise
        """
        # Check registry document sections (file hash is canonical for upload dedup)
        for doc_id, doc_info in self._iter_registry_document_entries():
            if doc_info.get('file_hash') == file_hash:
                return {
                    'document_id': doc_id,
                    'document_name': doc_info.get('document_name'),
                    'workflow_id': doc_info.get('workflow_id'),
                    'chunking_methods': doc_info.get('chunking_methods', []),
                    'embedding_models': doc_info.get('embedding_models', []),
                    'total_chunks': doc_info.get('total_chunks', 0),
                    'total_embeddings': doc_info.get('total_embeddings', 0),
                    **doc_info
                }

        # Check in document_hashes section (content hash)
        for doc_name, content_hash in self.registry.get('document_hashes', {}).items():
            if content_hash == file_hash:
                workflow_ids = self.registry.get('document_workflows', {}).get(doc_name, [])
                if isinstance(workflow_ids, str):
                    workflow_ids = [workflow_ids]
                return {
                    'document_id': doc_name,
                    'document_name': doc_name,
                    'workflow_ids': workflow_ids,
                    'workflow_id': workflow_ids[0] if workflow_ids else None,  # Backward compat
                    'content_hash': content_hash
                }

        return None

    def _find_document_by_name(self, filename: str) -> Optional[Dict[str, Any]]:
        """
        Find an existing document in the registry by filename.

        Args:
            filename: Name of the document file

        Returns:
            Document info dict if found, None otherwise
        """
        def _normalize_uploaded_name(name: str) -> str:
            """
            Normalize uploaded filenames so duplicates with numeric suffixes match.

            Example:
            - 1-NCCN-2024.pdf
            - 1-NCCN-2024_4.pdf
            -> 1-nccn-2024.pdf
            """
            if not name:
                return ""
            base = Path(name).name.strip()
            stem = Path(base).stem
            suffix = Path(base).suffix.lower()
            stem = re.sub(r'_\d+$', '', stem)
            return f"{stem}{suffix}".lower()

        requested_normalized = _normalize_uploaded_name(filename)

        # Check both registry sections for exact document name matches
        for doc_id, doc_info in self._iter_registry_document_entries():
            doc_name = doc_info.get('document_name') or ""
            doc_file_path = doc_info.get('file_path') or ""

            # Exact filename match
            if doc_name == filename:
                return {
                    'document_id': doc_id,
                    'document_name': doc_name,
                    'workflow_id': doc_info.get('workflow_id'),
                    'chunking_methods': doc_info.get('chunking_methods', []),
                    'embedding_models': doc_info.get('embedding_models', []),
                    'total_chunks': doc_info.get('total_chunks', 0),
                    'total_embeddings': doc_info.get('total_embeddings', 0),
                    **doc_info
                }

            # Normalized filename match (handles upload suffixes like _1, _2, ...)
            doc_name_normalized = _normalize_uploaded_name(doc_name)
            path_name_normalized = _normalize_uploaded_name(Path(doc_file_path).name) if doc_file_path else ""
            if requested_normalized and (
                doc_name_normalized == requested_normalized or
                path_name_normalized == requested_normalized
            ):
                return {
                    'document_id': doc_id,
                    'document_name': doc_name,
                    'workflow_id': doc_info.get('workflow_id'),
                    'chunking_methods': doc_info.get('chunking_methods', []),
                    'embedding_models': doc_info.get('embedding_models', []),
                    'total_chunks': doc_info.get('total_chunks', 0),
                    'total_embeddings': doc_info.get('total_embeddings', 0),
                    **doc_info
                }

        # Check in document_hashes section
        if filename in self.registry.get('document_hashes', {}):
            content_hash = self.registry['document_hashes'][filename]
            workflow_ids = self.registry.get('document_workflows', {}).get(filename, [])
            if isinstance(workflow_ids, str):
                workflow_ids = [workflow_ids]
            return {
                'document_id': filename,
                'document_name': filename,
                'workflow_ids': workflow_ids,
                'workflow_id': workflow_ids[0] if workflow_ids else None,  # Backward compat
                'content_hash': content_hash
            }

        return None

    def get_existing_chunks_for_reembedding(
        self,
        document_id: str,
        chunking_method: str
    ) -> List[Dict[str, Any]]:
        """
        Retrieve existing chunks from ChromaDB for re-embedding with a new model.

        This is used when chunks exist but need to be embedded with a different model.

        Args:
            document_id: The document identifier
            chunking_method: The chunking method used to create the chunks

        Returns:
            List of chunk dictionaries with content and metadata
        """
        chunks = []

        # Try to get chunks from any collection (chunk text is same across all)
        for collection_name in self.GLOBAL_COLLECTIONS.values():
            try:
                collection = self.client.get_collection(collection_name)

                # Query for chunks matching document and method
                results = collection.get(
                    where={
                        "$and": [
                            {"document_id": {"$eq": document_id}},
                            {"chunking_method": {"$eq": chunking_method}}
                        ]
                    },
                    include=["documents", "metadatas"]
                )

                if results['documents']:
                    for i, doc_text in enumerate(results['documents']):
                        chunks.append({
                            'chunk_id': results['metadatas'][i].get('chunk_id', results['ids'][i]),
                            'content': doc_text,
                            'chunk_index': results['metadatas'][i].get('chunk_index', i),
                            'metadata': results['metadatas'][i]
                        })

                    logger.info(f"Retrieved {len(chunks)} chunks for document {document_id} with method {chunking_method}")
                    return chunks  # Found chunks, no need to check other collections

            except Exception as e:
                logger.warning(f"Error retrieving chunks from {collection_name}: {e}")
                continue

        return chunks

    def copy_chunks_for_reused_workflow(
        self,
        original_workflow_id: str,
        new_workflow_id: str,
        chunking_methods: List[str],
        base_output_dir: str = "./workflow_results"
    ) -> Dict[str, Any]:
        """
        Copy chunk files from an original workflow to a new workflow for reuse.

        This enables synthetic dataset generation and evaluation for workflows
        that reuse existing document embeddings.

        Args:
            original_workflow_id: The workflow ID to copy chunks from
            new_workflow_id: The new workflow ID to copy chunks to
            chunking_methods: List of chunking methods to copy (e.g., ['semantic', 'recursive', 'propositional'])
            base_output_dir: Base directory for workflow results

        Returns:
            Dictionary with copy results including files copied and any errors
        """
        import shutil

        result = {
            'status': 'success',
            'original_workflow_id': original_workflow_id,
            'new_workflow_id': new_workflow_id,
            'files_copied': [],
            'chunks_copied': 0,
            'errors': []
        }

        try:
            # Resolve base output directory
            from pathlib import Path
            base_dir = Path(base_output_dir)

            # Source and destination directories
            source_chunks_dir = base_dir / original_workflow_id / "chunks"
            dest_chunks_dir = base_dir / new_workflow_id / "chunks"

            if not source_chunks_dir.exists():
                result['status'] = 'error'
                result['errors'].append(f"Source chunks directory not found: {source_chunks_dir}")
                logger.error(f"Source chunks directory not found: {source_chunks_dir}")
                return result

            # Create destination directory
            dest_chunks_dir.mkdir(parents=True, exist_ok=True)

            # Copy chunk files for each chunking method
            for method in chunking_methods:
                # Try different naming patterns
                source_patterns = [
                    f"{method}_chunks.json",
                    f"{method.replace('_', '-')}_chunks.json",
                    f"{method.replace('-', '_')}_chunks.json"
                ]

                source_file = None
                for pattern in source_patterns:
                    candidate = source_chunks_dir / pattern
                    if candidate.exists():
                        source_file = candidate
                        break

                if source_file and source_file.exists():
                    dest_file = dest_chunks_dir / source_file.name
                    shutil.copy2(source_file, dest_file)
                    result['files_copied'].append(str(dest_file))

                    # Count chunks in file
                    try:
                        with open(source_file, 'r', encoding='utf-8') as f:
                            chunks_data = json.load(f)
                            if isinstance(chunks_data, list):
                                result['chunks_copied'] += len(chunks_data)
                    except Exception as e:
                        logger.warning(f"Could not count chunks in {source_file}: {e}")

                    logger.info(f"Copied chunk file: {source_file.name} -> {dest_file}")
                else:
                    result['errors'].append(f"Chunk file not found for method: {method}")
                    logger.warning(f"Chunk file not found for method {method} in {source_chunks_dir}")

            if result['files_copied']:
                logger.info(f"Copied {len(result['files_copied'])} chunk files ({result['chunks_copied']} total chunks) to workflow {new_workflow_id}")
            else:
                result['status'] = 'error'
                result['errors'].append("No chunk files were copied")

        except Exception as e:
            result['status'] = 'error'
            result['errors'].append(str(e))
            logger.error(f"Error copying chunks for reused workflow: {e}")

        return result

    def repair_registry_chunking_methods(self) -> Dict[str, Any]:
        """
        Repair inconsistency between 'documents' and 'global_collections' sections.

        The 'documents' section contains the complete list of chunking methods and
        embedding models used for each document. The 'global_collections' section
        may be incomplete due to a bug where only the first chunking method was recorded.

        This method syncs the chunking_methods from 'documents' to 'global_collections'.

        Returns:
            Dictionary with repair results including counts of updated entries
        """
        logger.info("Starting registry repair: syncing chunking_methods across sections")

        result = {
            'status': 'success',
            'documents_checked': 0,
            'documents_updated': 0,
            'collections_updated': 0,
            'details': []
        }

        # Map model short names to base prefix for collection name construction
        model_to_base = {
            'pubmed-bert': 'pubmedbert',
            'pubmedbert': 'pubmedbert',
            'bge-large': 'bge_large',
            'gte-large': 'gte_large',
            'med-gte-hybrid': 'med_gte_hybrid',
        }

        try:
            # Iterate through all documents in the 'documents' section
            for doc_id, doc_info in self.registry.get('documents', {}).items():
                result['documents_checked'] += 1

                doc_name = doc_info.get('document_name')
                all_chunking_methods = doc_info.get('chunking_methods', [])
                all_embedding_models = doc_info.get('embedding_models', [])

                if not doc_name or not all_chunking_methods:
                    continue

                doc_updated = False
                doc_detail = {
                    'document_id': doc_id,
                    'document_name': doc_name,
                    'expected_methods': all_chunking_methods,
                    'collections_fixed': []
                }

                # For each (model, method) combination this document was processed with
                for model in all_embedding_models:
                    for method in all_chunking_methods:
                        base = model_to_base.get(model, model)
                        collection_name = f"{base}_{method}"

                        # Check if this collection exists
                        if collection_name not in self.registry.get('global_collections', {}):
                            continue

                        collection_info = self.registry['global_collections'][collection_name]

                        # Check if document exists in this collection (by name)
                        doc_entry = collection_info.get('documents', {}).get(doc_name)
                        if not doc_entry:
                            # Try by doc_id
                            doc_entry = collection_info.get('documents', {}).get(doc_id)

                        if doc_entry:
                            existing_methods = set(doc_entry.get('chunking_methods', []))
                            expected_methods = set(all_chunking_methods)

                            # Check if methods are missing
                            missing_methods = expected_methods - existing_methods

                            if missing_methods:
                                # Update document entry with all methods
                                doc_entry['chunking_methods'] = sorted(expected_methods)
                                doc_updated = True

                                doc_detail['collections_fixed'].append({
                                    'collection': collection_name,
                                    'had': sorted(existing_methods),
                                    'now_has': sorted(expected_methods),
                                    'added': sorted(missing_methods)
                                })

                                logger.info(f"Fixed {doc_name} in {collection_name}: "
                                           f"added methods {missing_methods}")

                        # Also update collection-level chunking_methods
                        collection_methods = set(collection_info.get('chunking_methods', []))
                        missing_collection_methods = set(all_chunking_methods) - collection_methods

                        if missing_collection_methods:
                            collection_info['chunking_methods'] = sorted(
                                collection_methods | set(all_chunking_methods)
                            )
                            result['collections_updated'] += 1

                if doc_updated:
                    result['documents_updated'] += 1
                    result['details'].append(doc_detail)

            # Save the repaired registry
            self._save_registry()

            logger.info(f"Registry repair complete: checked {result['documents_checked']} documents, "
                       f"updated {result['documents_updated']} documents, "
                       f"updated {result['collections_updated']} collections")

        except Exception as e:
            logger.error(f"Registry repair failed: {e}")
            result['status'] = 'error'
            result['error'] = str(e)

        return result

    # ------------------------------------------------------------------
    # Migration: global collections -> per-(model, chunk_type) collections
    # ------------------------------------------------------------------

    def migrate_global_to_per_chunk_type(self) -> Dict[str, Any]:
        """
        One-time migration: read data from old global collections (e.g. bge_large_global),
        split by chunk_method metadata, and insert into new per-(model, chunk_type)
        collections (e.g. bge_large_semantic).  Old collections are deleted after
        successful migration.

        Returns:
            Migration result summary
        """
        OLD_COLLECTIONS = {
            "neuml/pubmedbert-base-embeddings": "pubmedbert_global",
            "BAAI/bge-large-en-v1.5": "bge_large_global",
            "Alibaba-NLP/gte-large-en-v1.5": "gte_large_global",
            "MedAI-HS/med-gte-hybrid": "med_gte_hybrid_global",
        }

        result = {
            "status": "success",
            "migrated_collections": [],
            "skipped_collections": [],
            "errors": [],
            "total_vectors_migrated": 0,
        }

        for model_name, old_collection_name in OLD_COLLECTIONS.items():
            logger.info(f"Migrating {old_collection_name}...")

            # Check if old collection exists
            try:
                old_collection = self.client.get_collection(old_collection_name)
            except Exception:
                logger.info(f"  Old collection {old_collection_name} does not exist, skipping")
                result["skipped_collections"].append(old_collection_name)
                continue

            total_count = old_collection.count()
            if total_count == 0:
                logger.info(f"  {old_collection_name} is empty, deleting")
                try:
                    self.client.delete_collection(old_collection_name)
                except Exception:
                    pass
                result["skipped_collections"].append(old_collection_name)
                continue

            logger.info(f"  Reading {total_count} vectors from {old_collection_name}...")

            # Read all data in batches (ChromaDB has limits on get() size)
            all_ids = []
            all_embeddings = []
            all_metadatas = []
            all_documents = []

            batch_size = 5000
            offset = 0
            while offset < total_count:
                batch = old_collection.get(
                    include=['embeddings', 'metadatas', 'documents'],
                    limit=batch_size,
                    offset=offset,
                )
                if not batch['ids']:
                    break
                all_ids.extend(batch['ids'])
                all_embeddings.extend(batch['embeddings'])
                all_metadatas.extend(batch['metadatas'])
                all_documents.extend(batch['documents'] if batch['documents'] else [''] * len(batch['ids']))
                offset += len(batch['ids'])

            logger.info(f"  Read {len(all_ids)} vectors total")

            # Group by chunk_method
            groups: Dict[str, Dict[str, list]] = {}
            for i in range(len(all_ids)):
                metadata = all_metadatas[i] if all_metadatas[i] else {}
                chunk_method = metadata.get('chunk_method', 'unknown')
                if chunk_method not in groups:
                    groups[chunk_method] = {
                        'ids': [], 'embeddings': [], 'metadatas': [], 'documents': []
                    }
                groups[chunk_method]['ids'].append(all_ids[i])
                groups[chunk_method]['embeddings'].append(all_embeddings[i])
                groups[chunk_method]['metadatas'].append(metadata)
                groups[chunk_method]['documents'].append(all_documents[i])

            logger.info(f"  Chunk method distribution: {
                {k: len(v['ids']) for k, v in groups.items()}
            }")

            # Insert into new per-(model, chunk_type) collections
            for chunk_method, data in groups.items():
                new_collection_name = self.GLOBAL_COLLECTIONS.get((model_name, chunk_method))
                if not new_collection_name:
                    logger.warning(
                        f"  No mapping for ({model_name}, {chunk_method}), "
                        f"skipping {len(data['ids'])} vectors"
                    )
                    continue

                logger.info(
                    f"  Inserting {len(data['ids'])} vectors into {new_collection_name}..."
                )

                try:
                    new_collection = self.client.get_or_create_collection(
                        name=new_collection_name,
                        metadata={
                            "type": "per_model_chunk_type",
                            "model": model_name,
                            "chunk_type": chunk_method,
                        }
                    )

                    # Insert in batches
                    insert_batch = 128
                    for start in range(0, len(data['ids']), insert_batch):
                        end = start + insert_batch
                        new_collection.add(
                            ids=data['ids'][start:end],
                            embeddings=data['embeddings'][start:end],
                            metadatas=data['metadatas'][start:end],
                            documents=data['documents'][start:end],
                        )

                    actual_count = new_collection.count()
                    logger.info(
                        f"  {new_collection_name}: inserted {len(data['ids'])} vectors "
                        f"(collection now has {actual_count})"
                    )
                    result["total_vectors_migrated"] += len(data['ids'])
                    result["migrated_collections"].append({
                        "old": old_collection_name,
                        "new": new_collection_name,
                        "vectors": len(data['ids']),
                    })

                except Exception as e:
                    error_msg = f"Failed to insert into {new_collection_name}: {e}"
                    logger.error(f"  {error_msg}")
                    result["errors"].append(error_msg)
                    result["status"] = "partial"

            # Delete old collection after successful migration
            if not any(
                err for err in result["errors"]
                if old_collection_name in err
            ):
                try:
                    self.client.delete_collection(old_collection_name)
                    logger.info(f"  Deleted old collection: {old_collection_name}")
                except Exception as e:
                    logger.warning(f"  Could not delete old collection {old_collection_name}: {e}")

        # Update registry to match new collections
        self._initialize_global_collections()
        self._save_registry()

        logger.info(
            f"Migration complete: {result['total_vectors_migrated']} vectors migrated "
            f"across {len(result['migrated_collections'])} collections"
        )
        return result
