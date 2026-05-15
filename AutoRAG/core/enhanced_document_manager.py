"""
Enhanced Document Manager Service

This module provides comprehensive document management functionality that integrates
with the scientist workflow system. It supports:

1. Document listing with detailed information
2. Document removal (chunks + embeddings cleanup)
3. Document replacement with reprocessing
4. Support for both uploaded files and PubMed documents
5. Integration with multiple embedding models and chunking methods
"""

import os
import json
import logging
import hashlib
import shutil
from typing import List, Dict, Any, Optional, Tuple, Union
from datetime import datetime
from pathlib import Path
import uuid

# Robust import chain for workflow components
# Use absolute import first (most reliable), with fallbacks
ScientistWorkflowManager = None
WorkflowStatus = None
UnifiedDocumentProcessor = None
Document = None
UnifiedChunkingEngine = None
Chunk = None
UnifiedEmbeddingEngine = None
EmbeddingResult = None

# Import workflow manager and status
try:
    from AutoRAG.workflows.scientist_workflow import ScientistWorkflowManager, WorkflowStatus
except ImportError:
    try:
        from workflows.scientist_workflow import ScientistWorkflowManager, WorkflowStatus
    except ImportError:
        try:
            import sys
            from pathlib import Path as ImportPath
            project_root = ImportPath(__file__).parent.parent
            if str(project_root) not in sys.path:
                sys.path.insert(0, str(project_root))
            from workflows.scientist_workflow import ScientistWorkflowManager, WorkflowStatus
        except ImportError:
            pass  # Will be None, handled at runtime

# Import document processing components
try:
    from AutoRAG.core.unified_processor import UnifiedDocumentProcessor, Document
except ImportError:
    try:
        from core.unified_processor import UnifiedDocumentProcessor, Document
    except ImportError:
        try:
            from unified_processor import UnifiedDocumentProcessor, Document
        except ImportError:
            pass  # Will be None, handled at runtime

try:
    from AutoRAG.core.unified_chunking import UnifiedChunkingEngine, Chunk
except ImportError:
    try:
        from core.unified_chunking import UnifiedChunkingEngine, Chunk
    except ImportError:
        try:
            from unified_chunking import UnifiedChunkingEngine, Chunk
        except ImportError:
            pass  # Will be None, handled at runtime

try:
    from AutoRAG.core.unified_embeddings import UnifiedEmbeddingEngine, EmbeddingResult
except ImportError:
    try:
        from core.unified_embeddings import UnifiedEmbeddingEngine, EmbeddingResult
    except ImportError:
        try:
            from unified_embeddings import UnifiedEmbeddingEngine, EmbeddingResult
        except ImportError:
            pass  # Will be None, handled at runtime

try:
    from AutoRAG.utils.workflow_paths import get_root
except ImportError:
    try:
        from utils.workflow_paths import get_root
    except ImportError:
        # Fallback: define minimal get_root locally
        def get_root():
            return Path("./workflow_results")

# Import VectorDatabaseManager for proper ChromaDB cleanup
VectorDatabaseManager = None
try:
    from AutoRAG.vector_db_manager import VectorDatabaseManager
except ImportError:
    try:
        from vector_db_manager import VectorDatabaseManager
    except ImportError:
        pass  # Will be None, handled at runtime

logger = logging.getLogger(__name__)


class EnhancedDocumentManager:
    """
    Enhanced document manager that integrates with the scientist workflow system.
    Provides comprehensive document management with support for multiple embedding
    models and chunking methods.
    """

    def __init__(self, 
                 base_output_dir: Optional[Union[str, Path]] = None,
                 chroma_db_path: Union[str, Path] = "./simple_vector_db",
                 uploads_dir: Union[str, Path] = "./simple_uploads"):
        """
        Initialize the enhanced document manager.
        
        Args:
            base_output_dir: Optional override for workflow results root directory
            chroma_db_path: Path to ChromaDB storage
            uploads_dir: Directory for uploaded files
        """
        self.base_output_dir = Path(base_output_dir) if base_output_dir else get_root()
        self.chroma_db_path = Path(chroma_db_path)
        self.uploads_dir = Path(uploads_dir)
        
        # Ensure directories exist
        self.base_output_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_db_path.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.doc_processor = UnifiedDocumentProcessor()
        self.chunking_engine = UnifiedChunkingEngine()
        self.embedding_engine = UnifiedEmbeddingEngine(chroma_db_path=str(self.chroma_db_path))

        # Vector database manager for proper ChromaDB cleanup
        if VectorDatabaseManager is not None:
            self.vector_db_manager = VectorDatabaseManager()
        else:
            self.vector_db_manager = None
            logger.warning("VectorDatabaseManager not available - ChromaDB cleanup may be incomplete")

        # Document registry file - store in chroma_db_path to keep with vector database
        self.registry_file = self.chroma_db_path / "document_registry.json"

        # Load full registry (VectorDB format) and use document_details section
        self._full_registry = self._load_full_registry()
        # Maintain a wrapper with "documents" for legacy internal usage
        self.document_registry = {
            "documents": self._full_registry.get("document_details", {}),
            "last_updated": self._full_registry.get("last_updated", datetime.now().isoformat())
        }
        self._ensure_registry_structure()
        
        # Available models and methods
        self.available_chunking_methods = list(UnifiedChunkingEngine.METHODS.keys())
        self.available_embedding_models = list(UnifiedEmbeddingEngine.MODELS.keys())
        
        logger.info(f"Enhanced Document Manager initialized")
        logger.info(f"Available chunking methods: {self.available_chunking_methods}")
        logger.info(f"Available embedding models: {self.available_embedding_models}")

    def _load_registry(self) -> Dict[str, Any]:
        """Load the document registry from disk (legacy format)."""
        if self.registry_file.exists():
            try:
                with open(self.registry_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Error loading document registry: {e}")
                return {"documents": {}, "last_updated": datetime.now().isoformat()}
        return {"documents": {}, "last_updated": datetime.now().isoformat()}

    def _load_full_registry(self) -> Dict[str, Any]:
        """Load the full VectorDB-format registry from disk."""
        if self.registry_file.exists():
            try:
                with open(self.registry_file, 'r') as f:
                    registry = json.load(f)
                # Ensure document_details section exists (migration from old format)
                if "document_details" not in registry:
                    registry["document_details"] = registry.get("documents", {})

                # Normalize document_details shape if it was wrapped by legacy code
                document_details = registry.get("document_details")
                if isinstance(document_details, dict) and "documents" in document_details:
                    wrapped_docs = document_details.get("documents", {})
                    top_level_docs = registry.get("documents", {})

                    if wrapped_docs and isinstance(wrapped_docs, dict):
                        registry["document_details"] = wrapped_docs
                        if not top_level_docs:
                            registry["documents"] = wrapped_docs
                    elif top_level_docs and isinstance(top_level_docs, dict):
                        registry["document_details"] = top_level_docs
                    else:
                        registry["document_details"] = {}
                return registry
            except Exception as e:
                logger.error(f"Error loading document registry: {e}")
                return {
                    "document_details": {},
                    "global_collections": {},
                    "document_workflows": {},
                    "workflow_documents": {},
                    "document_hashes": {},
                    "last_updated": datetime.now().isoformat()
                }
        return {
            "document_details": {},
            "global_collections": {},
            "document_workflows": {},
            "workflow_documents": {},
            "document_hashes": {},
            "last_updated": datetime.now().isoformat()
        }

    def _ensure_registry_structure(self) -> None:
        """
        Ensure the in-memory registry has the expected structure.
        Repairs missing keys or invalid shapes caused by legacy files.
        """
        registry_changed = False

        if not isinstance(self.document_registry, dict):
            logger.warning(
                "Document registry is not a dict (found %s). Reinitializing registry.",
                type(self.document_registry).__name__,
            )
            self.document_registry = {}
            registry_changed = True

        if "documents" not in self.document_registry or not isinstance(
            self.document_registry.get("documents"), dict
        ):
            logger.warning(
                "Document registry missing 'documents' map or it is invalid. Resetting to empty dict."
            )
            self.document_registry["documents"] = {}
            registry_changed = True

        if "last_updated" not in self.document_registry or not isinstance(
            self.document_registry.get("last_updated"), str
        ):
            self.document_registry["last_updated"] = datetime.now().isoformat()
            registry_changed = True

        if registry_changed:
            self._save_registry()

    def _save_registry_atomic(self):
        """Save registry atomically using temp file + rename"""
        import tempfile
        import os

        # Update document_details section in full registry
        documents = self.document_registry.get("documents", {})
        self._full_registry["document_details"] = documents
        # Keep legacy top-level documents map in sync
        self._full_registry["documents"] = documents
        self._full_registry["last_updated"] = datetime.now().isoformat()

        # Write to temp file in same directory (ensures same filesystem)
        registry_dir = self.registry_file.parent
        fd, temp_path = tempfile.mkstemp(
            dir=registry_dir,
            prefix='.registry_',
            suffix='.tmp'
        )

        try:
            with os.fdopen(fd, 'w') as f:
                json.dump(self._full_registry, f, indent=2, default=str)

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

    def _calculate_file_hash(self, file_path: str) -> str:
        """Calculate SHA-256 hash of a file."""
        hash_sha256 = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_sha256.update(chunk)
            return hash_sha256.hexdigest()
        except Exception as e:
            logger.error(f"Error calculating file hash: {e}")
            return ""

    def _get_document_workflow_dir(self, document_id: str) -> Path:
        """Get the workflow directory for a document."""
        return self.base_output_dir / f"doc_{document_id}"

    def _get_documents_from_global_collections(self) -> Dict[str, Dict]:
        """
        Build documents dict from global_collections when documents dict is empty.

        This is a fallback mechanism that reads from the VectorDatabaseManager's
        data structure (global_collections) and enriches it with workflow_result.json
        data to construct the documents dict expected by EnhancedDocumentManager.

        Returns:
            Dict mapping document_id to document metadata
        """
        result = {}
        global_cols = self._full_registry.get("global_collections", {})
        doc_workflows = self._full_registry.get("document_workflows", {})

        if not global_cols and not doc_workflows:
            logger.debug("No global_collections or document_workflows found in registry")
            return result

        # Get unique document names from all collections
        seen_docs = set()
        for collection_name, collection_info in global_cols.items():
            for doc_name in collection_info.get("documents", {}).keys():
                if doc_name not in seen_docs:
                    seen_docs.add(doc_name)
                    workflow_id = collection_info["documents"][doc_name].get("workflow_id") or doc_workflows.get(doc_name)
                    if workflow_id:
                        # Read workflow_result.json to get document details
                        doc_entry = self._build_doc_entry_from_workflow(
                            doc_name, workflow_id, collection_info["documents"][doc_name]
                        )
                        if doc_entry:
                            doc_id = doc_entry["document_id"]
                            result[doc_id] = doc_entry

        # Auto-populate documents dict and save for future use
        if result:
            self.document_registry["documents"] = result
            self._save_registry()
            logger.info(f"Migrated {len(result)} documents from global_collections to documents dict")

        return result

    def _build_doc_entry_from_workflow(self, doc_name: str, workflow_id: str,
                                        collection_doc_data: Dict) -> Optional[Dict]:
        """
        Build a document entry by reading workflow_result.json.

        Args:
            doc_name: Document filename
            workflow_id: Workflow ID that processed this document
            collection_doc_data: Document data from global_collections

        Returns:
            Document entry dict or None if workflow not found
        """
        workflow_file = self.base_output_dir / workflow_id / "workflow_result.json"
        if not workflow_file.exists():
            logger.debug(f"Workflow result file not found: {workflow_file}")
            return None

        try:
            with open(workflow_file, 'r') as f:
                workflow_data = json.load(f)

            # Find document in processed_documents
            for proc_doc in workflow_data.get("processed_documents", []):
                if proc_doc.get("id") == doc_name or proc_doc.get("filename") == doc_name or proc_doc.get("file_name") == doc_name:
                    # Calculate per-document chunk/embedding counts
                    # Total counts are for all documents, so we need to estimate per-document
                    num_docs = len(workflow_data.get("processed_documents", []))
                    total_chunks = sum(workflow_data.get("chunks_by_method", {}).values())
                    total_embeddings = sum(workflow_data.get("embeddings_by_model", {}).values())

                    # Use collection_doc_data chunk_count if available (more accurate per-doc)
                    per_doc_chunks = collection_doc_data.get("chunk_count", total_chunks // max(1, num_docs))
                    num_models = len(workflow_data.get("embedding_models", []))
                    per_doc_embeddings = per_doc_chunks * max(1, num_models)

                    # Get actual filename from proc_doc (not the doc_name which is the ID)
                    actual_filename = proc_doc.get("filename") or proc_doc.get("file_name") or doc_name

                    # Find file path from uploaded_files using actual filename
                    file_path = ""
                    for uploaded_file in workflow_data.get("uploaded_files", []):
                        if isinstance(uploaded_file, dict):
                            # Match by filename or original_name against actual_filename
                            if uploaded_file.get("filename") == actual_filename or uploaded_file.get("original_name") == actual_filename:
                                file_path = uploaded_file.get("filepath", "")
                                break
                            # Also try matching the filepath basename
                            uploaded_filepath = uploaded_file.get("filepath", "")
                            if uploaded_filepath and os.path.basename(uploaded_filepath) == actual_filename:
                                file_path = uploaded_filepath
                                break
                        elif isinstance(uploaded_file, str) and uploaded_file == actual_filename:
                            # Try common locations
                            file_path = f"simple_uploads/{actual_filename}"
                            break

                    # Verify file exists, try alternative paths if not
                    if not file_path or not os.path.exists(file_path):
                        # Try common upload locations with actual filename
                        for try_path in [f"simple_uploads/{actual_filename}", f"./simple_uploads/{actual_filename}",
                                         str(self.uploads_dir / actual_filename)]:
                            if os.path.exists(try_path):
                                file_path = try_path
                                break

                    return {
                        "document_id": proc_doc.get("id"),
                        "document_name": actual_filename,
                        "source": proc_doc.get("source", "upload"),
                        "file_path": file_path,
                        "file_size": proc_doc.get("metadata", {}).get("file_size", 0),
                        "file_hash": collection_doc_data.get("content_hash", ""),
                        "workflow_id": workflow_id,
                        "chunking_methods": workflow_data.get("chunking_methods", []),
                        "embedding_models": workflow_data.get("embedding_models", []),
                        "total_chunks": per_doc_chunks,
                        "total_embeddings": per_doc_embeddings,
                        "chunks_by_method": workflow_data.get("chunks_by_method", {}),
                        "embeddings_by_model": workflow_data.get("embeddings_by_model", {}),
                        "chroma_collections": workflow_data.get("chroma_collections", {}),
                        "added_date": proc_doc.get("processed_at", ""),
                        "last_updated": workflow_data.get("completed_at", ""),
                        "status": "completed"
                    }

            logger.debug(f"Document {doc_name} not found in workflow {workflow_id} processed_documents")
            return None

        except Exception as e:
            logger.warning(f"Failed to read workflow {workflow_id}: {e}")
            return None

    def list_documents(self, detailed: bool = False) -> Dict[str, Any]:
        """
        List all documents in the system.
        
        Args:
            detailed: If True, returns detailed information for each document
            
        Returns:
            Dictionary containing document list and metadata
        """
        documents = self.document_registry.get("documents", {})

        # FALLBACK: If documents dict is empty, try to build from global_collections
        if not documents:
            logger.info("Documents dict is empty, attempting to build from global_collections...")
            documents = self._get_documents_from_global_collections()

        if not detailed:
            return {
                "documents": list(documents.keys()),
                "count": len(documents),
                "total_chunks": sum(doc.get("total_chunks", 0) for doc in documents.values()),
                "total_embeddings": sum(doc.get("total_embeddings", 0) for doc in documents.values())
            }
        
        # Return detailed information
        detailed_docs = []
        for doc_id, doc_info in documents.items():
            # Calculate actual stats from ChromaDB if registry doesn't have them
            total_chunks = doc_info.get("total_chunks", 0)
            total_embeddings = doc_info.get("total_embeddings", 0)
            chunks_by_method = doc_info.get("chunks_by_method", {})
            embeddings_by_model = doc_info.get("embeddings_by_model", {})
            chunking_methods_list = doc_info.get("chunking_methods", [])
            embedding_models_list = doc_info.get("embedding_models", [])
            
            # If stats are missing or zero, try to get them from vector DB
            if total_chunks == 0 or total_embeddings == 0:
                logger.info(f"Document {doc_id} has zero stats in registry (chunks={total_chunks}, embeddings={total_embeddings}), querying ChromaDB...")
                try:
                    from AutoRAG.vector_db_manager import VectorDatabaseManager
                    vector_db = VectorDatabaseManager()
                    
                    # Query ChromaDB to get actual counts
                    chunking_methods_set = set()
                    embedding_models_set = set()
                    chunks_count = 0
                    embeddings_count = 0
                    chunks_by_method_calc = {}
                    embeddings_by_model_calc = {}
                    
                    for (model_name, chunk_type), collection_name in vector_db.GLOBAL_COLLECTIONS.items():
                        try:
                            collection = vector_db.client.get_collection(collection_name)
                            result = collection.get(
                                where={"document_id": doc_id},
                                include=['metadatas']
                            )
                            
                            if result['ids']:
                                count = len(result['ids'])
                                chunks_count = max(chunks_count, count)  # All collections should have same chunks
                                embeddings_count += count  # Sum across models
                                
                                # Extract model short name
                                model_short = model_name.split('/')[-1]
                                embedding_models_set.add(model_short)
                                embeddings_by_model_calc[model_short] = count
                                
                                # Extract chunking methods from metadata (only once per collection to avoid triple counting)
                                if not chunks_by_method_calc:  # Only calculate from first collection
                                    for metadata in result['metadatas']:
                                        if metadata:
                                            method = metadata.get('chunking_method') or metadata.get('chunk_method')
                                            if method:
                                                chunking_methods_set.add(method)
                                                if method not in chunks_by_method_calc:
                                                    chunks_by_method_calc[method] = 0
                                                chunks_by_method_calc[method] += 1
                        except Exception as e:
                            logger.debug(f"Could not query {collection_name} for stats: {e}")
                    
                    # Update stats if we found data
                    if chunks_count > 0:
                        total_chunks = chunks_count
                        total_embeddings = embeddings_count
                        chunks_by_method = chunks_by_method_calc
                        embeddings_by_model = embeddings_by_model_calc
                        chunking_methods_list = sorted(list(chunking_methods_set))
                        embedding_models_list = sorted(list(embedding_models_set))
                        
                        logger.info(f"Calculated stats for {doc_id}: {total_chunks} chunks, {total_embeddings} embeddings")
                        
                except Exception as e:
                    logger.warning(f"Could not calculate stats for {doc_id}: {e}")
            
            doc_detail = {
                "document_id": doc_id,
                "document_name": doc_info.get("document_name", "Unknown"),
                "source": doc_info.get("source", "unknown"),  # 'upload' or 'pubmed'
                "file_path": doc_info.get("file_path", ""),
                "file_size": doc_info.get("file_size", 0),
                "file_hash": doc_info.get("file_hash", ""),
                "added_date": doc_info.get("added_date", ""),
                "last_updated": doc_info.get("last_updated", ""),
                "chunking_methods": chunking_methods_list,
                "embedding_models": embedding_models_list,
                "total_chunks": total_chunks,
                "total_embeddings": total_embeddings,
                "chunks_by_method": chunks_by_method,
                "embeddings_by_model": embeddings_by_model,
                "chroma_collections": doc_info.get("chroma_collections", {}),
                "workflow_id": doc_info.get("workflow_id", ""),
                "status": doc_info.get("status", "unknown")
            }
            
            # Add PubMed-specific information
            if doc_info.get("source") == "pubmed":
                doc_detail.update({
                    "pmid": doc_info.get("pmid", ""),
                    "title": doc_info.get("title", ""),
                    "authors": doc_info.get("authors", []),
                    "journal": doc_info.get("journal", ""),
                    "publication_date": doc_info.get("publication_date", ""),
                    "abstract": doc_info.get("abstract", "")
                })
            
            detailed_docs.append(doc_detail)
        
        return {
            "documents": detailed_docs,
            "count": len(detailed_docs),
            "total_chunks": sum(doc.get("total_chunks", 0) for doc in documents.values()),
            "total_embeddings": sum(doc.get("total_embeddings", 0) for doc in documents.values()),
            "last_updated": self.document_registry.get("last_updated", "")
        }

    def get_document_details(self, document_id: str) -> Dict[str, Any]:
        """
        Get detailed information about a specific document.
        
        Args:
            document_id: ID of the document
            
        Returns:
            Dictionary with document details
        """
        documents = self.document_registry.get("documents", {})
        if document_id not in documents:
            return {"error": "Document not found"}
        
        doc_info = documents[document_id]
        
        # Get workflow directory
        workflow_dir = self._get_document_workflow_dir(document_id)
        
        # Get chunk files
        chunk_files = {}
        chunks_dir = workflow_dir / "chunks"
        if chunks_dir.exists():
            for chunk_file in chunks_dir.glob("*_chunks.json"):
                method = chunk_file.stem.replace("_chunks", "")
                chunk_files[method] = str(chunk_file)
        
        # Get embedding files
        embedding_files = {}
        embeddings_dir = workflow_dir / "embeddings"
        if embeddings_dir.exists():
            for embedding_file in embeddings_dir.glob("*_embeddings.json"):
                model = embedding_file.stem.replace("_embeddings", "")
                embedding_files[model] = str(embedding_file)
        
        return {
            "document_id": document_id,
            "document_name": doc_info.get("document_name", "Unknown"),
            "source": doc_info.get("source", "unknown"),
            "file_path": doc_info.get("file_path", ""),
            "file_size": doc_info.get("file_size", 0),
            "file_hash": doc_info.get("file_hash", ""),
            "added_date": doc_info.get("added_date", ""),
            "last_updated": doc_info.get("last_updated", ""),
            "chunking_methods": doc_info.get("chunking_methods", []),
            "embedding_models": doc_info.get("embedding_models", []),
            "total_chunks": doc_info.get("total_chunks", 0),
            "total_embeddings": doc_info.get("total_embeddings", 0),
            "chunks_by_method": doc_info.get("chunks_by_method", {}),
            "embeddings_by_model": doc_info.get("embeddings_by_model", {}),
            "chroma_collections": doc_info.get("chroma_collections", {}),
            "workflow_id": doc_info.get("workflow_id", ""),
            "status": doc_info.get("status", "unknown"),
            "chunk_files": chunk_files,
            "embedding_files": embedding_files,
            "workflow_dir": str(workflow_dir),
            # PubMed-specific fields
            "pmid": doc_info.get("pmid", ""),
            "title": doc_info.get("title", ""),
            "authors": doc_info.get("authors", []),
            "journal": doc_info.get("journal", ""),
            "publication_date": doc_info.get("publication_date", ""),
            "abstract": doc_info.get("abstract", "")
        }

    def _update_workflow_deleted_documents(self, workflow_id: str, deleted_doc_info: Dict[str, Any]) -> None:
        """
        Update workflow_result.json to track deleted document.
        This enables the has_deleted_documents flag display in the UI.

        Args:
            workflow_id: ID of the workflow that contained the document
            deleted_doc_info: Dictionary with document_id and document_name
        """
        if not workflow_id:
            return

        workflow_result_path = self.base_output_dir / workflow_id / "workflow_result.json"
        if not workflow_result_path.exists():
            logger.warning(f"Workflow result not found: {workflow_result_path}")
            return

        try:
            with open(workflow_result_path, 'r') as f:
                workflow_data = json.load(f)

            deleted_documents = workflow_data.get('deleted_documents', [])
            deleted_documents.append({
                'document_id': deleted_doc_info.get('document_id'),
                'document_name': deleted_doc_info.get('document_name'),
                'deleted_at': datetime.now().isoformat()
            })
            workflow_data['deleted_documents'] = deleted_documents

            with open(workflow_result_path, 'w') as f:
                json.dump(workflow_data, f, indent=2)

            logger.info(f"Updated workflow {workflow_id} deleted_documents list")
        except Exception as e:
            logger.error(f"Failed to update workflow deleted_documents: {e}")

    def remove_document(self, document_id: str) -> Dict[str, Any]:
        """
        Remove a document and all its associated data from the system.

        Args:
            document_id: ID of the document to remove

        Returns:
            Dictionary with removal results
        """
        documents = self.document_registry.get("documents", {})
        if document_id not in documents:
            return {"error": "Document not found"}

        doc_info = documents[document_id]
        logger.info(f"Removing document: {doc_info.get('document_name', document_id)}")

        try:
            # Remove from ChromaDB using VectorDatabaseManager (proper cleanup)
            vector_db_removed = False
            chroma_collections = doc_info.get("chroma_collections", {})
            marked_workflows = []

            if self.vector_db_manager is not None:
                try:
                    vdb_result = self.vector_db_manager.remove_documents_from_global_collections([document_id])
                    if document_id in vdb_result.get("removed_documents", []):
                        vector_db_removed = True
                        logger.info(f"Removed document {document_id} from VectorDatabaseManager global collections")
                    elif document_id in vdb_result.get("not_found_documents", []):
                        logger.info(f"Document {document_id} not found in VectorDatabaseManager (may be pre-existing)")
                        vector_db_removed = True  # Consider success if not found
                    else:
                        errors = vdb_result.get("errors", [])
                        logger.warning(f"VectorDatabaseManager removal had errors: {errors}")

                    # Capture workflows marked for deletion
                    marked_workflows = vdb_result.get("workflows_marked_for_deletion", [])
                    if marked_workflows:
                        logger.info(f"Workflows marked for auto-deletion: {marked_workflows}")
                except Exception as e:
                    logger.error(f"VectorDatabaseManager removal failed: {e}")

            # Fallback: try legacy chroma_collections cleanup if VDB failed
            if not vector_db_removed:
                for model, collection_name in chroma_collections.items():
                    try:
                        collection = self.embedding_engine.chroma_client.get_collection(name=collection_name)
                        collection.delete(where={"document_id": document_id})
                        logger.info(f"Removed chunks from collection: {collection_name}")
                    except Exception as e:
                        logger.warning(f"Could not remove from collection {collection_name}: {e}")

            # Remove workflow directory
            workflow_dir = self._get_document_workflow_dir(document_id)
            if workflow_dir.exists():
                shutil.rmtree(workflow_dir)
                logger.info(f"Removed workflow directory: {workflow_dir}")

            # Remove uploaded file if it exists and is not used by other documents
            file_path = doc_info.get("file_path", "")
            if file_path and os.path.exists(file_path):
                # Check if file is used by other documents
                file_hash = doc_info.get("file_hash", "")
                other_docs_using_file = [
                    doc_id for doc_id, other_doc in documents.items()
                    if doc_id != document_id and other_doc.get("file_hash") == file_hash
                ]

                if not other_docs_using_file:
                    os.remove(file_path)
                    logger.info(f"Removed file: {file_path}")
                else:
                    logger.info(f"File {file_path} is used by other documents, keeping it")

            # Remove from registry
            del documents[document_id]
            self._save_registry()

            # Update workflow's deleted_documents list for UI flagging
            workflow_id = doc_info.get("workflow_id")
            if workflow_id:
                self._update_workflow_deleted_documents(workflow_id, {
                    'document_id': document_id,
                    'document_name': doc_info.get('document_name', document_id)
                })

            return {
                "status": "success",
                "message": f"Document {doc_info.get('document_name', document_id)} removed successfully",
                "removed_collections": list(chroma_collections.keys()) if not vector_db_removed else ["global_collections"],
                "removed_chunks": doc_info.get("total_chunks", 0),
                "removed_embeddings": doc_info.get("total_embeddings", 0),
                "vector_db_cleaned": vector_db_removed,
                "workflows_marked_for_deletion": marked_workflows,
                "auto_deletion_pending": len(marked_workflows) > 0
            }

        except Exception as e:
            logger.error(f"Error removing document {document_id}: {e}")
            return {"error": f"Failed to remove document: {str(e)}"}

    def register_incremental_document(self, document_record: Dict[str, Any]) -> Dict[str, Any]:
        """
        Register or update a single document entry that was processed outside the
        primary workflow run (e.g., incremental additions).
        """
        document_id = document_record.get("document_id")
        if not document_id:
            return {"status": "error", "error": "document_id is required"}

        documents = self.document_registry.setdefault("documents", {})

        file_path = document_record.get("file_path")
        file_size = document_record.get("file_size", 0)
        file_hash = document_record.get("file_hash", "")

        if file_path and Path(file_path).exists():
            try:
                file_size = os.path.getsize(file_path)
                if not file_hash:
                    file_hash = self._calculate_file_hash(file_path)
            except Exception as exc:
                logger.warning(f"Could not compute metadata for {file_path}: {exc}")

        registry_entry = {
            "document_name": document_record.get("document_name", document_id),
            "source": document_record.get("source", "upload"),
            "file_path": file_path,
            "file_size": file_size,
            "file_hash": file_hash,
            "added_date": document_record.get("added_date", datetime.now().isoformat()),
            "last_updated": datetime.now().isoformat(),
            "chunking_methods": document_record.get("chunking_methods", []),
            "embedding_models": document_record.get("embedding_models", []),
            "total_chunks": document_record.get("total_chunks", 0),
            "total_embeddings": document_record.get("total_embeddings", 0),
            "chunks_by_method": document_record.get("chunks_by_method", {}),
            "embeddings_by_model": document_record.get("embeddings_by_model", {}),
            "chroma_collections": document_record.get("chroma_collections", {}),
            "workflow_id": document_record.get("workflow_id", ""),
            "status": document_record.get("status", "completed")
        }

        documents[document_id] = registry_entry
        self._save_registry()

        return {
            "status": "success",
            "document_id": document_id,
            "workflow_id": registry_entry["workflow_id"]
        }

    def replace_document(self, 
                        document_id: str,
                        new_file_path: Optional[str] = None,
                        new_pubmed_doc: Optional[Dict] = None,
                        chunking_methods: Optional[List[str]] = None,
                        embedding_models: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Replace a document with new content and reprocess it.
        
        Args:
            document_id: ID of the document to replace
            new_file_path: Path to new uploaded file (for uploaded documents)
            new_pubmed_doc: New PubMed document data (for PubMed documents)
            chunking_methods: New chunking methods to use
            embedding_models: New embedding models to use
            
        Returns:
            Dictionary with replacement results
        """
        documents = self.document_registry.get("documents", {})
        if document_id not in documents:
            return {"error": "Document not found"}
        
        old_doc_info = documents[document_id]
        old_source = old_doc_info.get("source", "unknown")
        
        logger.info(f"Replacing document: {old_doc_info.get('document_name', document_id)}")
        
        try:
            # First, remove the old document
            removal_result = self.remove_document(document_id)
            if "error" in removal_result:
                return removal_result
            
            # Process the new document
            if old_source == "upload" and new_file_path:
                return self._replace_uploaded_document(
                    document_id, new_file_path, chunking_methods, embedding_models
                )
            elif old_source == "pubmed" and new_pubmed_doc:
                return self._replace_pubmed_document(
                    document_id, new_pubmed_doc, chunking_methods, embedding_models
                )
            else:
                return {"error": "Invalid replacement parameters for document source"}
                
        except Exception as e:
            logger.error(f"Error replacing document {document_id}: {e}")
            return {"error": f"Failed to replace document: {str(e)}"}

    def _replace_uploaded_document(self, 
                                  document_id: str,
                                  new_file_path: str,
                                  chunking_methods: Optional[List[str]] = None,
                                  embedding_models: Optional[List[str]] = None) -> Dict[str, Any]:
        """Replace an uploaded document with a new file."""
        if not os.path.exists(new_file_path):
            return {"error": "New file not found"}
        
        # Use provided parameters or defaults
        chunking_methods = chunking_methods or self.available_chunking_methods
        embedding_models = embedding_models or self.available_embedding_models
        
        # Create a new workflow for reprocessing
        workflow_manager = ScientistWorkflowManager(
            base_output_dir=str(self.base_output_dir),
            chroma_db_path=str(self.chroma_db_path)
        )
        
        # Create workflow with new file
        workflow_id = workflow_manager.create_workflow(
            uploaded_files=[{
                'filename': os.path.basename(new_file_path),
                'filepath': new_file_path,
                'original_name': os.path.basename(new_file_path)
            }],
            selected_pubmed_docs=[],
            chunking_methods=chunking_methods,
            embedding_models=embedding_models
        )
        
        # Workflow is automatically started in background thread by create_workflow()
        
        # Wait for completion (in a real implementation, this would be async)
        import time
        max_wait = 300  # 5 minutes
        wait_time = 0
        while wait_time < max_wait:
            workflow = workflow_manager.get_workflow_status(workflow_id)
            if workflow and workflow.status in [WorkflowStatus.COMPLETED, WorkflowStatus.FAILED]:
                break
            time.sleep(2)
            wait_time += 2
        
        if workflow and workflow.status == WorkflowStatus.COMPLETED:
            # Register the new document with the original document_id to preserve workflow references
            # Get actual document ID from processed_documents
            actual_doc_id = document_id  # Default to provided ID
            if hasattr(workflow, 'processed_documents') and workflow.processed_documents:
                actual_doc_id = workflow.processed_documents[0].get('id', document_id)
            
            self._register_workflow_document_direct(
                workflow_id=workflow_id,
                document_id=actual_doc_id,
                workflow_result=workflow,
                file_index=0
            )
            return {
                "status": "success",
                "message": "Document replaced and reprocessed successfully",
                "workflow_id": workflow_id,
                "new_chunking_methods": chunking_methods,
                "new_embedding_models": embedding_models,
                "preserved_document_id": document_id
            }
        else:
            return {"error": "Workflow failed during document replacement"}

    def _replace_pubmed_document(self, 
                                document_id: str,
                                new_pubmed_doc: Dict,
                                chunking_methods: Optional[List[str]] = None,
                                embedding_models: Optional[List[str]] = None) -> Dict[str, Any]:
        """Replace a PubMed document with a new one."""
        # Use provided parameters or defaults
        chunking_methods = chunking_methods or self.available_chunking_methods
        embedding_models = embedding_models or self.available_embedding_models
        
        # Create a new workflow for reprocessing
        workflow_manager = ScientistWorkflowManager(
            base_output_dir=str(self.base_output_dir),
            chroma_db_path=str(self.chroma_db_path)
        )
        
        # Create workflow with new PubMed document
        workflow_id = workflow_manager.create_workflow(
            uploaded_files=[],
            selected_pubmed_docs=[new_pubmed_doc],
            chunking_methods=chunking_methods,
            embedding_models=embedding_models
        )
        
        # Workflow is automatically started in background thread by create_workflow()
        
        # Wait for completion
        import time
        max_wait = 300  # 5 minutes
        wait_time = 0
        while wait_time < max_wait:
            workflow = workflow_manager.get_workflow_status(workflow_id)
            if workflow and workflow.status in [WorkflowStatus.COMPLETED, WorkflowStatus.FAILED]:
                break
            time.sleep(2)
            wait_time += 2
        
        if workflow and workflow.status == WorkflowStatus.COMPLETED:
            # Register the new document with the original document_id to preserve workflow references
            # Get actual document ID from processed_documents
            actual_doc_id = document_id  # Default to provided ID
            if hasattr(workflow, 'processed_documents') and workflow.processed_documents:
                actual_doc_id = workflow.processed_documents[0].get('id', document_id)
            
            self._register_workflow_document_direct(
                workflow_id=workflow_id,
                document_id=actual_doc_id,
                workflow_result=workflow,
                file_index=0,
                is_pubmed=True
            )
            return {
                "status": "success",
                "message": "PubMed document replaced and reprocessed successfully",
                "workflow_id": workflow_id,
                "new_chunking_methods": chunking_methods,
                "new_embedding_models": embedding_models,
                "preserved_document_id": document_id
            }
        else:
            return {"error": "Workflow failed during PubMed document replacement"}

    def _register_workflow_document(self, workflow_id: str, document_id: str):
        """Register a document from a completed workflow."""
        workflow_manager = ScientistWorkflowManager(
            base_output_dir=str(self.base_output_dir),
            chroma_db_path=str(self.chroma_db_path)
        )
        
        workflow = workflow_manager.get_workflow_status(workflow_id)
        if not workflow or workflow.status != WorkflowStatus.COMPLETED:
            return
        
        # Get document information from workflow
        uploaded_files = workflow.uploaded_files or []
        selected_pubmed_docs = workflow.selected_pubmed_docs or []
        
        if uploaded_files:
            # Handle uploaded document
            file_info = uploaded_files[0]
            file_path = file_info.get('filepath', '')
            document_name = file_info.get('filename', '')
            
            if os.path.exists(file_path):
                file_size = os.path.getsize(file_path)
                file_hash = self._calculate_file_hash(file_path)
                
                self.document_registry["documents"][document_id] = {
                    "document_name": document_name,
                    "source": "upload",
                    "file_path": file_path,
                    "file_size": file_size,
                    "file_hash": file_hash,
                    "added_date": datetime.now().isoformat(),
                    "last_updated": datetime.now().isoformat(),
                    "chunking_methods": workflow.chunking_methods,
                    "embedding_models": workflow.embedding_models,
                    "total_chunks": sum(workflow.chunks_by_method.values()),
                    "total_embeddings": sum(workflow.embeddings_by_model.values()),
                    "chunks_by_method": workflow.chunks_by_method,
                    "embeddings_by_model": workflow.embeddings_by_model,
                    "chroma_collections": workflow.chroma_collections,
                    "workflow_id": workflow_id,
                    "status": "completed"
                }
        
        elif selected_pubmed_docs:
            # Handle PubMed document
            pubmed_doc = selected_pubmed_docs[0]
            
            self.document_registry["documents"][document_id] = {
                "document_name": pubmed_doc.get("title", "PubMed Document"),
                "source": "pubmed",
                "file_path": "",  # PubMed documents don't have file paths
                "file_size": 0,
                "file_hash": "",
                "added_date": datetime.now().isoformat(),
                "last_updated": datetime.now().isoformat(),
                "chunking_methods": workflow.chunking_methods,
                "embedding_models": workflow.embedding_models,
                "total_chunks": sum(workflow.chunks_by_method.values()),
                "total_embeddings": sum(workflow.embeddings_by_model.values()),
                "chunks_by_method": workflow.chunks_by_method,
                "embeddings_by_model": workflow.embeddings_by_model,
                "chroma_collections": workflow.chroma_collections,
                "workflow_id": workflow_id,
                "status": "completed",
                # PubMed-specific fields
                "pmid": pubmed_doc.get("pmid", ""),
                "title": pubmed_doc.get("title", ""),
                "authors": pubmed_doc.get("authors", []),
                "journal": pubmed_doc.get("journal", ""),
                "publication_date": pubmed_doc.get("publication_date", ""),
                "abstract": pubmed_doc.get("abstract", "")
            }
        
        self._save_registry()

    def _register_workflow_document_direct(self, 
                                          workflow_id: str, 
                                          document_id: str,
                                          workflow_result,
                                          file_index: int = 0,
                                          is_pubmed: bool = False) -> None:
        """
        Register a document directly from a workflow result object.
        Used during replacement to preserve the original document ID.
        
        Args:
            workflow_id: ID of the workflow that processed the document
            document_id: ACTUAL document ID from processed_documents (matches ChromaDB)
            workflow_result: WorkflowResult object from ScientistWorkflowManager
            file_index: Index of the document in processed_documents list
            is_pubmed: Whether this is a PubMed document
        """
        if not workflow_result:
            logger.warning(f"Cannot register document {document_id}: workflow result missing")
            return

        status_value = getattr(workflow_result.status, "value", workflow_result.status)
        status_name = getattr(workflow_result.status, "name", None)
        status_type = type(workflow_result.status).__name__

        is_completed = status_value == WorkflowStatus.COMPLETED or status_value == "completed"
        if not is_completed:
            logger.warning(f"Cannot register document {document_id}: workflow not completed (status={status_value})")
            return
        
        # Get document information from workflow result
        uploaded_files = workflow_result.uploaded_files or []
        selected_pubmed_docs = workflow_result.selected_pubmed_docs or []
        
        # Get processed document metadata (has file_size and other info)
        processed_doc = None
        if hasattr(workflow_result, 'processed_documents') and workflow_result.processed_documents:
            if file_index < len(workflow_result.processed_documents):
                processed_doc = workflow_result.processed_documents[file_index]
        
        if not is_pubmed and uploaded_files:
            # Handle uploaded document
            upload_index = file_index  # For uploaded files, file_index maps directly
            if upload_index < len(uploaded_files):
                file_info = uploaded_files[upload_index]
            else:
                file_info = uploaded_files[0]  # Fallback to first
            
            # Prefer original upload filename from workflow metadata (stable across re-uploads).
            if isinstance(file_info, dict):
                document_name = (
                    file_info.get('filename')
                    or file_info.get('original_name')
                    or processed_doc.get('filename', 'Unknown') if processed_doc else 'Unknown'
                )
            else:
                document_name = processed_doc.get('filename', str(file_info)) if processed_doc else str(file_info)

            # Prefer processed metadata for accurate size when available.
            if processed_doc:
                file_size = processed_doc.get('metadata', {}).get('file_size', 0)
                logger.info(f"Using processed document metadata for {document_name} (size: {file_size})")
            else:
                file_size = 0
            
            file_path = ""
            file_hash = ""
            
            # Handle both string and dict formats for file_info
            if isinstance(file_info, dict):
                file_path = file_info.get('filepath', '')
            else:
                # Try to find the file in common locations
                possible_paths = [
                    os.path.join(self.uploads_dir, file_info),
                    os.path.join('./simple_uploads', file_info),
                    file_info
                ]
                for path in possible_paths:
                    if os.path.exists(path):
                        file_path = path
                        break
            
            # Check if file still exists at the path
            if file_path and os.path.exists(file_path):
                if not file_size:  # Only get size if we don't have it from processed_doc
                    file_size = os.path.getsize(file_path)
                file_hash = self._calculate_file_hash(file_path)
                logger.info(f"Found file at {file_path}")
            else:
                # File doesn't exist (temp dir was cleaned up)
                file_path = ""
                logger.info(f"File not found on disk - using metadata only for {document_name}")
            
            # ALWAYS register the document with all available metadata
            documents_map = self.document_registry.setdefault("documents", {})
            documents_map[document_id] = {
                "document_id": document_id,
                "document_name": document_name,
                "source": "upload",
                "file_path": file_path,
                "file_size": file_size,
                "file_hash": file_hash,
                "added_date": datetime.now().isoformat(),
                "last_updated": datetime.now().isoformat(),
                "chunking_methods": workflow_result.chunking_methods,
                "embedding_models": workflow_result.embedding_models,
                "total_chunks": sum(workflow_result.chunks_by_method.values()),
                "total_embeddings": sum(workflow_result.embeddings_by_model.values()),
                "chunks_by_method": workflow_result.chunks_by_method,
                "embeddings_by_model": workflow_result.embeddings_by_model,
                "chroma_collections": workflow_result.chroma_collections,
                "workflow_id": workflow_id,
                "status": "completed"
            }
            logger.info(
                f"✅ REGISTERED document {document_id}: {document_name} "
                f"({sum(workflow_result.chunks_by_method.values())} chunks, "
                f"{sum(workflow_result.embeddings_by_model.values())} embeddings)"
            )
        
        elif is_pubmed or selected_pubmed_docs:
            # Handle PubMed document
            pubmed_index = file_index - len(uploaded_files) if not is_pubmed else 0
            if pubmed_index < len(selected_pubmed_docs):
                pubmed_doc = selected_pubmed_docs[pubmed_index]
            else:
                pubmed_doc = selected_pubmed_docs[0] if selected_pubmed_docs else {}
            
            # Get document name from processed_doc or pubmed_doc
            if processed_doc:
                document_name = processed_doc.get('filename', pubmed_doc.get("title", "PubMed Document"))
            else:
                document_name = pubmed_doc.get("title", "PubMed Document")
            
            self.document_registry["documents"][document_id] = {
                "document_id": document_id,
                "document_name": document_name,
                "source": "pubmed",
                "file_path": "",
                "file_size": 0,
                "file_hash": "",
                "added_date": datetime.now().isoformat(),
                "last_updated": datetime.now().isoformat(),
                "chunking_methods": workflow_result.chunking_methods,
                "embedding_models": workflow_result.embedding_models,
                "total_chunks": sum(workflow_result.chunks_by_method.values()),
                "total_embeddings": sum(workflow_result.embeddings_by_model.values()),
                "chunks_by_method": workflow_result.chunks_by_method,
                "embeddings_by_model": workflow_result.embeddings_by_model,
                "chroma_collections": workflow_result.chroma_collections,
                "workflow_id": workflow_id,
                "status": "completed",
                # PubMed-specific fields
                "pmid": pubmed_doc.get("pmid", ""),
                "title": pubmed_doc.get("title", ""),
                "authors": pubmed_doc.get("authors", []),
                "journal": pubmed_doc.get("journal", ""),
                "publication_date": pubmed_doc.get("publication_date", ""),
                "abstract": pubmed_doc.get("abstract", "")
            }
            logger.info(f"✅ REGISTERED PubMed document {document_id}: {document_name}")
        
        self._save_registry()

    def get_available_options(self) -> Dict[str, Any]:
        """Get available chunking methods and embedding models."""
        return {
            "chunking_methods": self.available_chunking_methods,
            "embedding_models": self.available_embedding_models,
            "chunking_method_details": UnifiedChunkingEngine.METHODS,
            "embedding_model_details": UnifiedEmbeddingEngine.MODELS
        }

    @staticmethod
    def _format_file_size(size_bytes: int) -> str:
        """
        Format file size in bytes to human-readable string.
        
        Args:
            size_bytes: Size in bytes
            
        Returns:
            Formatted string like "1.5 MB" or "500 KB"
        """
        if size_bytes == 0:
            return "0 B"
        
        units = ['B', 'KB', 'MB', 'GB', 'TB']
        unit_index = 0
        size = float(size_bytes)
        
        while size >= 1024.0 and unit_index < len(units) - 1:
            size /= 1024.0
            unit_index += 1
        
        # Format with appropriate precision
        if unit_index == 0:  # Bytes
            return f"{int(size)} {units[unit_index]}"
        else:
            return f"{size:.2f} {units[unit_index]}"

    def get_system_stats(self) -> Dict[str, Any]:
        """Get system statistics."""
        logger.info("get_system_stats() called - calculating from detailed document list")
        
        # Use detailed list which triggers ChromaDB calculation for zero-stat documents
        result = self.list_documents(detailed=True)
        documents = result.get('documents', [])
        
        logger.info(f"get_system_stats: Processing {len(documents)} documents")
        
        # Log each document's contribution
        for doc in documents:
            logger.info(f"  - {doc.get('document_id')}: {doc.get('total_chunks', 0)} chunks, {doc.get('total_embeddings', 0)} embeddings")
        
        # Calculate from the detailed documents (which now have correct ChromaDB-calculated stats)
        total_chunks = sum(d.get("total_chunks", 0) for d in documents)
        total_embeddings = sum(d.get("total_embeddings", 0) for d in documents)
        total_size_bytes = sum(d.get("file_size", 0) for d in documents)
        
        logger.info(f"get_system_stats: SUM total_chunks={total_chunks}, total_embeddings={total_embeddings}")
        
        chunking_methods_used = set()
        embedding_models_used = set()
        
        for doc in documents:
            chunking_methods_used.update(doc.get("chunking_methods", []))
            embedding_models_used.update(doc.get("embedding_models", []))
        
        stats = {
            "total_documents": len(documents),
            "uploaded_documents": len([d for d in documents if d.get("source") == "upload"]),
            "pubmed_documents": len([d for d in documents if d.get("source") == "pubmed"]),
            "total_chunks": total_chunks,
            "total_embeddings": total_embeddings,
            "total_size": self._format_file_size(total_size_bytes),
            "chunking_methods_used": list(chunking_methods_used),
            "embedding_models_used": list(embedding_models_used),
            "last_updated": self.document_registry.get("last_updated", "")
        }
        
        logger.info(f"get_system_stats: Returning stats with {stats['total_chunks']} chunks, {stats['total_embeddings']} embeddings")
        
        return stats


def create_enhanced_document_manager(base_output_dir: str = None,
                                   chroma_db_path: str = None,
                                   uploads_dir: str = None) -> EnhancedDocumentManager:
    """Create an enhanced document manager instance."""
    return EnhancedDocumentManager(
        base_output_dir=base_output_dir or get_root(),
        chroma_db_path=chroma_db_path or "./simple_vector_db",
        uploads_dir=uploads_dir or "./simple_uploads"
    )
