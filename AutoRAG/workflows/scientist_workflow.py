"""
Scientist Workflow Manager

This module orchestrates the complete scientist workflow:
1. Document upload and PubMed search
2. Document preprocessing
3. Chunking with selected methods
4. Embedding generation with selected models
5. Vector storage in ChromaDB

Provides real-time status updates and progress tracking.
"""

import json
import uuid
import logging
import threading
import hashlib
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from enum import Enum
import traceback
import time

# Import from restored core/ directory (after cleanup)
from AutoRAG.core.unified_processor import UnifiedDocumentProcessor, Document
from AutoRAG.core.unified_chunking import UnifiedChunkingEngine, Chunk
from AutoRAG.core.unified_embeddings import UnifiedEmbeddingEngine, EmbeddingResult
from AutoRAG.core.translation import TranslationError
from AutoRAG.vector_db_manager import VectorDatabaseManager

# Import progress tracking - use singleton from workflow_progress_manager
# Try both import paths to ensure singleton works regardless of how module is loaded
try:
    from simple_progress_tracker import SimpleProgressTracker, get_progress_tracker
except ImportError:
    from AutoRAG.simple_progress_tracker import SimpleProgressTracker, get_progress_tracker

# Create alias for compatibility
WorkflowProgressManager = SimpleProgressTracker

def get_progress_manager():
    """Get the singleton progress tracker instance"""
    return get_progress_tracker()

logger = logging.getLogger(__name__)


class WorkflowStage(Enum):
    """Workflow execution stages"""
    INITIALIZING = "initializing"
    PROCESSING_DOCUMENTS = "processing_documents"
    CHUNKING = "chunking"
    GENERATING_EMBEDDINGS = "generating_embeddings"
    STORING_VECTORS = "storing_vectors"
    COMPLETED = "completed"
    FAILED = "failed"


class WorkflowStatus(Enum):
    """Workflow status"""
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class WorkflowProgress:
    """Progress tracking for workflow"""
    stage: WorkflowStage
    progress_percent: int
    current_step: str
    total_steps: int
    completed_steps: int
    message: str
    updated_at: str


@dataclass
class WorkflowResult:
    """Complete workflow result"""
    workflow_id: str
    status: WorkflowStatus
    stage: WorkflowStage
    progress: WorkflowProgress

    # Input configuration
    uploaded_files: List  # Can be List[str] (legacy) or List[Dict] (new format with filepath)
    selected_pubmed_docs: List[Dict]
    chunking_methods: List[str]
    embedding_models: List[str]
    workflow_language: str  # Original document language selected by user
    
    # Processing results
    processed_documents: List[Dict]
    chunks_by_method: Dict[str, int]  # method -> count
    embeddings_by_model: Dict[str, int]  # model -> count
    chroma_collections: Dict[str, str]  # model -> collection_name

    # Files and outputs
    saved_chunk_files: Dict[str, str]
    saved_embedding_files: Dict[str, str]

    # Timing
    started_at: str
    completed_at: Optional[str]
    duration_seconds: Optional[float]

    # Error handling
    error_message: Optional[str]
    error_traceback: Optional[str]
    
    # Language tracking (fields with defaults must come last)
    effective_language: str = 'en'  # Actual content language after translation (always 'en' if translated from 'de')

    # Reuse configuration
    reuse_decision: str = 'reprocess_all'  # 'reuse_all' or 'reprocess_all'


def workflow_to_dict(workflow: WorkflowResult) -> Dict[str, Any]:
    """Convert WorkflowResult to JSON-serializable dictionary"""
    import json

    try:
        import numpy as np
        HAS_NUMPY = True
    except ImportError:
        HAS_NUMPY = False

    def convert_value(obj):
        """Convert non-JSON-serializable values to JSON-safe types"""
        if hasattr(obj, 'value'):  # Handle enums
            return obj.value
        elif HAS_NUMPY and isinstance(obj, np.integer):  # Handle numpy integers
            return int(obj)
        elif HAS_NUMPY and isinstance(obj, np.floating):  # Handle numpy floats (including float32)
            return float(obj)
        elif HAS_NUMPY and isinstance(obj, np.ndarray):  # Handle numpy arrays
            return obj.tolist()
        elif HAS_NUMPY and isinstance(obj, np.bool_):  # Handle numpy booleans
            return bool(obj)
        elif isinstance(obj, dict):  # Recursively handle dictionaries
            return {k: convert_value(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):  # Recursively handle lists/tuples
            return [convert_value(item) for item in obj]
        else:
            # Fallback for unknown types that might not be JSON serializable
            try:
                json.dumps(obj)  # Test if it's JSON serializable
                return obj
            except (TypeError, ValueError):
                # Convert to string as last resort
                return str(obj)

    workflow_dict = asdict(workflow)

    # Convert enum values to strings for JSON serialization
    workflow_dict['status'] = workflow.status.value if hasattr(workflow.status, 'value') else str(workflow.status)
    workflow_dict['stage'] = workflow.stage.value if hasattr(workflow.stage, 'value') else str(workflow.stage)

    # Handle progress stage enum
    if workflow_dict.get('progress') and 'stage' in workflow_dict['progress']:
        stage = workflow_dict['progress']['stage']
        workflow_dict['progress']['stage'] = stage.value if hasattr(stage, 'value') else str(stage)

    # Convert all values to JSON-safe types
    workflow_dict = convert_value(workflow_dict)

    # Add compatibility aliases for web interface and legacy code
    workflow_dict['selected_chunking_methods'] = workflow_dict.get('chunking_methods', [])
    workflow_dict['selected_embedding_models'] = workflow_dict.get('embedding_models', [])

    # Add file_name aliases to processed_documents for backward compatibility
    if 'processed_documents' in workflow_dict:
        for doc in workflow_dict['processed_documents']:
            if 'filename' in doc and 'file_name' not in doc:
                doc['file_name'] = doc['filename']

    return workflow_dict


class WorkflowJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder for workflow data that handles numpy types and enums"""

    def default(self, obj):
        """Override default to handle special types"""
        # Handle enums
        if hasattr(obj, 'value'):
            return obj.value

        # Handle numpy types
        try:
            import numpy as np
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.bool_):
                return bool(obj)
        except ImportError:
            pass

        # Let the base class handle other types or raise TypeError
        return super().default(obj)


class ScientistWorkflowManager:
    """Manages the complete scientist workflow"""

    def __init__(self,
                 base_output_dir: str = "./workflow_results",
                 chroma_db_path: str = "./simple_vector_db",
                 device: Optional[str] = None):
        """Initialize workflow manager"""

        self.base_output_dir = Path(base_output_dir)
        self.base_output_dir.mkdir(parents=True, exist_ok=True)

        self.chroma_db_path = chroma_db_path
        self.device = device

        # Initialize processors (doc_processor will be initialized per workflow with language)
        self.doc_processor = None  # Will be initialized with language in _run_workflow
        self.chunking_engine = UnifiedChunkingEngine(device=device)
        self.embedding_engine = UnifiedEmbeddingEngine(device=device, chroma_db_path=chroma_db_path)

        # Active workflows
        self._workflows: Dict[str, WorkflowResult] = {}

        # Progress manager integration
        self.progress_manager = get_progress_manager()

        # Status callbacks
        self._status_callbacks: Dict[str, List[Callable]] = {}

        # Track active workflow threads
        self._workflow_threads: Dict[str, threading.Thread] = {}

    def create_workflow(self,
                       uploaded_files: List[Dict],  # [{'filename': str, 'filepath': str}]
                       selected_pubmed_docs: List[Dict],
                       chunking_methods: List[str],
                       embedding_models: List[str],
                       language: str = 'en',
                       reuse_decision: str = 'reprocess_all') -> str:
        """Create and start a new workflow

        Args:
            uploaded_files: List of file info dicts with 'filename' and 'filepath'
            selected_pubmed_docs: List of PubMed document dicts
            chunking_methods: List of chunking method names
            embedding_models: List of embedding model names
            language: Document language ('en' or 'de')
            reuse_decision: How to handle existing data ('reuse_all', 'reprocess_all')
        """

        workflow_id = str(uuid.uuid4())
        logger.info(f"Creating workflow {workflow_id} with reuse_decision={reuse_decision}")

        # Create workflow result object
        # effective_language will be 'en' if documents are German (automatically translated)
        effective_lang = 'en' if language == 'de' else language
        
        workflow_result = WorkflowResult(
            workflow_id=workflow_id,
            status=WorkflowStatus.QUEUED,
            stage=WorkflowStage.INITIALIZING,
            progress=WorkflowProgress(
                stage=WorkflowStage.INITIALIZING,
                progress_percent=0,
                current_step="Initializing workflow",
                total_steps=5,
                completed_steps=0,
                message="Workflow created, preparing to start",
                updated_at=datetime.now().isoformat()
            ),
            uploaded_files=uploaded_files,  # Store full file info dicts for registration
            selected_pubmed_docs=selected_pubmed_docs,
            chunking_methods=chunking_methods,
            embedding_models=embedding_models,
            workflow_language=language,  # Original language selected by user
            effective_language=effective_lang,  # Actual content language after translation
            reuse_decision=reuse_decision,  # How to handle existing data
            processed_documents=[],
            chunks_by_method={},
            embeddings_by_model={},
            chroma_collections={},
            saved_chunk_files={},
            saved_embedding_files={},
            started_at=datetime.now().isoformat(),
            completed_at=None,
            duration_seconds=None,
            error_message=None,
            error_traceback=None
        )

        self._workflows[workflow_id] = workflow_result

        # Initialize in progress manager for status page
        reuse_msg = " (reusing existing data)" if reuse_decision == 'reuse_all' else ""
        uploaded_file_paths = [
            file_info.get('filepath') if isinstance(file_info, dict) else str(file_info)
            for file_info in (uploaded_files or [])
        ]
        self.progress_manager.create_workflow(
            workflow_id=workflow_id,
            message=f"Workflow created with {len(chunking_methods)} chunking method(s) and {len(embedding_models)} embedding model(s){reuse_msg}",
            chunking_methods=chunking_methods or [],
            embedding_models=embedding_models or [],
            uploaded_files=uploaded_file_paths,
            pubmed_documents=selected_pubmed_docs or []
        )

        # Execute workflow in background thread so HTTP request can return immediately
        workflow_thread = threading.Thread(
            target=self._run_workflow,
            name=f"scientist-workflow-{workflow_id[:8]}",
            args=(workflow_id, uploaded_files, selected_pubmed_docs, chunking_methods, embedding_models, reuse_decision),
            daemon=True
        )
        self._workflow_threads[workflow_id] = workflow_thread

        try:
            workflow_thread.start()
            logger.info(f"Started background workflow thread for {workflow_id}")
        except Exception as thread_error:
            logger.error(f"Failed to start background thread for workflow {workflow_id}: {thread_error}")
            self._workflow_threads.pop(workflow_id, None)
            # Fall back to synchronous execution to avoid dropping the workflow
            self._run_workflow(
                workflow_id,
                uploaded_files,
                selected_pubmed_docs,
                chunking_methods,
                embedding_models,
                reuse_decision
            )

        return workflow_id

    def get_workflow_status(self, workflow_id: str) -> Optional[WorkflowResult]:
        """Get current workflow status"""
        return self._workflows.get(workflow_id)

    def list_workflows(self) -> List[WorkflowResult]:
        """List all workflows"""
        return list(self._workflows.values())

    def add_status_callback(self, workflow_id: str, callback: Callable[[WorkflowResult], None]):
        """Add a callback for status updates"""
        if workflow_id not in self._status_callbacks:
            self._status_callbacks[workflow_id] = []
        self._status_callbacks[workflow_id].append(callback)

    def _run_workflow(self, workflow_id: str, uploaded_files: List[Dict],
                     selected_pubmed_docs: List[Dict], chunking_methods: List[str],
                     embedding_models: List[str], reuse_decision: str = 'reprocess_all'):
        """Run the complete workflow

        Args:
            workflow_id: Unique workflow identifier
            uploaded_files: List of uploaded file info dicts
            selected_pubmed_docs: List of selected PubMed documents
            chunking_methods: List of chunking method names to use
            embedding_models: List of embedding model names to use
            reuse_decision: 'reuse_all' to reuse existing data, 'reprocess_all' to process fresh
        """

        start_time = time.time()

        try:
            workflow = self._workflows[workflow_id]
            workflow.status = WorkflowStatus.RUNNING

            # Mark workflow as started in progress manager
            try:
                self.progress_manager.start_workflow(workflow_id)
            except Exception as e:
                logger.error(f"Failed to mark workflow as started: {e}")

            # Create output directory for this workflow
            workflow_dir = self.base_output_dir / workflow_id
            workflow_dir.mkdir(parents=True, exist_ok=True)

            # Handle reuse decision - check for existing data if reuse_all is selected
            files_to_process = uploaded_files
            reused_documents = []

            if reuse_decision == 'reuse_all':
                self._update_progress(workflow_id, WorkflowStage.INITIALIZING, 10,
                                    "Analyzing documents for reusable data...")
                try:
                    # Use global import instead of local import to avoid scoping issues
                    # Global import is at line 31
                    vector_db = VectorDatabaseManager(db_path=str(self.chroma_db_path))

                    # Analyze all uploaded files for reuse potential
                    file_paths = [f['filepath'] for f in uploaded_files]
                    analysis = vector_db.analyze_documents_for_reuse(
                        file_paths=file_paths,
                        requested_chunking_methods=chunking_methods,
                        requested_embedding_models=embedding_models
                    )

                    # Separate files into reusable and needs-processing
                    files_to_process = []
                    for i, doc_analysis in enumerate(analysis['documents']):
                        if doc_analysis['status'] == 'full_reuse':
                            # Link existing document to new workflow
                            link_result = vector_db.link_document_to_workflow(
                                existing_doc_id=doc_analysis['existing_doc_id'],
                                new_workflow_id=workflow_id,
                                reuse_config=doc_analysis
                            )
                            reused_documents.append({
                                'filename': doc_analysis['filename'],
                                'existing_doc_id': doc_analysis['existing_doc_id'],
                                'chunks_reused': doc_analysis.get('reusable_embedding_count', 0),
                                'link_result': link_result
                            })
                            logger.info(f"Reusing existing data for {doc_analysis['filename']}")
                        else:
                            # Need to process this file (new or partial)
                            files_to_process.append(uploaded_files[i])
                            if doc_analysis['status'] == 'partial_reuse':
                                logger.info(f"Partial reuse for {doc_analysis['filename']} - will process missing combinations")

                    if reused_documents:
                        self._update_progress(workflow_id, WorkflowStage.INITIALIZING, 20,
                                            f"Reusing data for {len(reused_documents)} document(s)")
                        logger.info(f"Reusing existing data for {len(reused_documents)} documents, processing {len(files_to_process)} new/partial documents")

                        # Copy chunk files from original workflow(s) to enable synthetic dataset generation
                        original_workflow_ids = set()
                        for rd in reused_documents:
                            link_result = rd.get('link_result', {})
                            original_wf = link_result.get('original_workflow_id')
                            if original_wf:
                                original_workflow_ids.add(original_wf)

                        if original_workflow_ids:
                            self._update_progress(workflow_id, WorkflowStage.INITIALIZING, 25,
                                                "Copying chunk files for reused documents...")
                            for orig_wf_id in original_workflow_ids:
                                copy_result = vector_db.copy_chunks_for_reused_workflow(
                                    original_workflow_id=orig_wf_id,
                                    new_workflow_id=workflow_id,
                                    chunking_methods=chunking_methods,
                                    base_output_dir=str(self.base_output_dir)
                                )
                                if copy_result['status'] == 'success':
                                    logger.info(f"Copied {len(copy_result['files_copied'])} chunk files from workflow {orig_wf_id}")

                                    # Update workflow with copied chunk info
                                    chunks_dir = workflow_dir / "chunks"
                                    for method in chunking_methods:
                                        chunk_file = chunks_dir / f"{method}_chunks.json"
                                        if chunk_file.exists():
                                            workflow.saved_chunk_files[method] = str(chunk_file)
                                            try:
                                                with open(chunk_file, 'r', encoding='utf-8') as f:
                                                    chunks_data = json.load(f)
                                                    workflow.chunks_by_method[method] = len(chunks_data)
                                                    logger.info(f"Loaded {len(chunks_data)} chunks for method {method}")
                                            except Exception as e:
                                                logger.warning(f"Could not load chunks from {chunk_file}: {e}")
                                else:
                                    logger.warning(f"Error copying chunks from {orig_wf_id}: {copy_result['errors']}")

                except Exception as reuse_error:
                    logger.warning(f"Error during reuse analysis, proceeding with full processing: {reuse_error}")
                    files_to_process = uploaded_files

            # Update workflow with reuse info
            if reused_documents:
                workflow.processed_documents.extend([{
                    'id': rd['existing_doc_id'],
                    'filename': rd['filename'],
                    'reused': True,
                    'chunks_reused': rd['chunks_reused']
                } for rd in reused_documents])

            # Stage 1: Process Documents
            self._update_progress(workflow_id, WorkflowStage.PROCESSING_DOCUMENTS, 0,
                                "Processing uploaded and PubMed documents")

            processed_docs = []
            
            # Initialize document processor with workflow language
            workflow_language = workflow.workflow_language if hasattr(workflow, 'workflow_language') else 'en'
            self.doc_processor = UnifiedDocumentProcessor(language=workflow_language)
            
            logger.info(f"Initialized document processor with language: {workflow_language}")
            if workflow_language == 'de':
                logger.info("German document processing with automatic translation to English enabled")

            # Process uploaded files (only those that need processing, not reused ones)
            total_files = len(files_to_process) if files_to_process else 1
            for i, file_info in enumerate(files_to_process):
                try:
                    status_msg = f"Processing {file_info['filename']}"
                    if workflow_language == 'de':
                        status_msg += " (German → English translation)"

                    self._update_progress(workflow_id, WorkflowStage.PROCESSING_DOCUMENTS,
                                        int((i / total_files) * 50),
                                        status_msg)

                    doc = self.doc_processor.process_uploaded_document(
                        file_path=file_info['filepath'],
                        language=workflow_language
                    )
                    processed_docs.append(doc)
                    
                    # Log translation status
                    if doc.metadata.get('was_translated'):
                        logger.info(f"✅ Document {file_info['filename']} translated from German to English")
                
                except TranslationError as te:
                    error_msg = f"Translation failed for {file_info['filename']}: {str(te)}"
                    logger.error(error_msg)
                    raise Exception(error_msg)  # Will be caught by outer except block
                
                # Update progress with GPT extraction details
                if hasattr(doc, 'page_contents') and doc.page_contents:
                    pages_with_tables = sum(1 for page in doc.page_contents if page.get('has_tables', False))
                    pages_with_images = sum(1 for page in doc.page_contents if page.get('has_images', False))
                    self._update_progress(workflow_id, WorkflowStage.PROCESSING_DOCUMENTS,
                                        int((i / total_files) * 50),
                                        f"Completed {file_info['filename']} - {pages_with_tables} pages with tables, {pages_with_images} pages with images processed")

            # Process PubMed documents
            for i, pubmed_doc in enumerate(selected_pubmed_docs):
                self._update_progress(workflow_id, WorkflowStage.PROCESSING_DOCUMENTS,
                                    50 + int((i / len(selected_pubmed_docs)) * 50),
                                    f"Processing PubMed document {pubmed_doc.get('pmid', 'unknown')}")

                doc = self.doc_processor.process_pubmed_document(pubmed_doc)
                processed_docs.append(doc)

            # Update workflow with processed documents (add to reused ones if any)
            new_processed = [self._doc_to_dict(doc) for doc in processed_docs]
            # Keep existing reused documents and add newly processed ones
            existing_reused = [d for d in workflow.processed_documents if d.get('reused')]
            workflow.processed_documents = existing_reused + new_processed

            # Check if ALL documents were reused (no new documents to process)
            all_documents_reused = (
                reuse_decision == 'reuse_all' and
                len(reused_documents) > 0 and
                len(files_to_process) == 0 and
                len(selected_pubmed_docs) == 0
            )

            if all_documents_reused:
                # Skip processing stages - chunks are already copied and embeddings exist in vector DB
                logger.info(f"All documents reused - skipping processing, chunking, embedding, and storage stages")

                self._update_progress(workflow_id, WorkflowStage.CHUNKING, 100,
                                    "Chunks reused from existing workflow")
                self._update_progress(workflow_id, WorkflowStage.GENERATING_EMBEDDINGS, 100,
                                    "Embeddings reused from vector database")
                self._update_progress(workflow_id, WorkflowStage.STORING_VECTORS, 100,
                                    "Vector data already in database")

                # Stage 5: Complete
                end_time = time.time()
                workflow.duration_seconds = end_time - start_time
                workflow.completed_at = datetime.now().isoformat()
                workflow.status = WorkflowStatus.COMPLETED

                total_chunks_reused = sum(rd.get('chunks_reused', 0) for rd in reused_documents)
                self._update_progress(workflow_id, WorkflowStage.COMPLETED, 100,
                                    f"Workflow completed (reused {total_chunks_reused} chunks from existing data) in {workflow.duration_seconds:.2f} seconds")

                # Mark complete in progress manager
                try:
                    self.progress_manager.complete_workflow(
                        workflow_id=workflow_id,
                        message=f"Completed - Reused {total_chunks_reused} chunks from {len(reused_documents)} document(s)"
                    )
                except Exception as e:
                    logger.error(f"Failed to mark workflow as completed: {e}")

                # Save workflow result for reused workflow
                try:
                    result_file = workflow_dir / "workflow_result.json"
                    with open(result_file, 'w', encoding='utf-8') as f:
                        json.dump(workflow_to_dict(workflow), f, indent=2, cls=WorkflowJSONEncoder)
                    logger.info(f"Saved workflow result to {result_file}")
                except Exception as e:
                    logger.error(f"Failed to save workflow result: {e}")

                return  # Exit early - workflow is complete

            # Stage 2: Chunking (only if there are new documents to process)
            self._update_progress(workflow_id, WorkflowStage.CHUNKING, 0,
                                "Starting document chunking")

            all_chunks_by_method = {}
            chunks_dir = workflow_dir / "chunks"
            chunks_dir.mkdir(exist_ok=True)

            # Load any existing chunks (from reused documents) before processing new ones
            existing_chunks_by_method = {}
            if reused_documents:
                for method in chunking_methods:
                    chunk_file = chunks_dir / f"{method}_chunks.json"
                    if chunk_file.exists():
                        try:
                            with open(chunk_file, 'r', encoding='utf-8') as f:
                                existing_chunks_by_method[method] = json.load(f)
                            logger.info(f"Loaded {len(existing_chunks_by_method[method])} existing chunks for method {method}")
                        except Exception as e:
                            logger.warning(f"Could not load existing chunks from {chunk_file}: {e}")
                            existing_chunks_by_method[method] = []
                    else:
                        existing_chunks_by_method[method] = []

            for method_idx, method in enumerate(chunking_methods):
                self._update_progress(workflow_id, WorkflowStage.CHUNKING,
                                    int((method_idx / len(chunking_methods)) * 100),
                                    f"Chunking documents using {method.capitalize()} Chunking ")

                method_chunks = []
                for doc in processed_docs:
                    doc_chunks = self.chunking_engine.chunk_document(doc, [method])
                    if method in doc_chunks:
                        method_chunks.extend(doc_chunks[method])

                all_chunks_by_method[method] = method_chunks
                workflow.chunks_by_method[method] = len(method_chunks)

            # Save chunks - merge with existing chunks from reused documents
            saved_chunk_files = {}
            for method, new_chunks in all_chunks_by_method.items():
                new_chunk_data = [self._chunk_to_dict(chunk) for chunk in new_chunks]

                # Merge with existing chunks from reused documents
                existing_data = existing_chunks_by_method.get(method, [])
                combined_chunk_data = existing_data + new_chunk_data

                chunk_file = chunks_dir / f"{method}_chunks.json"
                with open(chunk_file, 'w', encoding='utf-8') as f:
                    json.dump(combined_chunk_data, f, indent=2, cls=WorkflowJSONEncoder)

                saved_chunk_files[method] = str(chunk_file)

                # Update count to include both reused and new chunks
                workflow.chunks_by_method[method] = len(combined_chunk_data)
                if existing_data:
                    logger.info(f"Merged {len(existing_data)} reused + {len(new_chunk_data)} new = {len(combined_chunk_data)} total chunks for {method}")

            workflow.saved_chunk_files = saved_chunk_files

            # Stage 3: Generate Embeddings
            self._update_progress(workflow_id, WorkflowStage.GENERATING_EMBEDDINGS, 0,
                                "Generating embeddings")

            all_embeddings_by_model = {}

            # Combine all chunks first to calculate total
            all_chunks = []
            for chunks in all_chunks_by_method.values():
                all_chunks.extend(chunks)

            total_chunks = len(all_chunks)
            logger.info(f"Generating embeddings for {total_chunks} chunks with {len(embedding_models)} models")

            for model_idx, model in enumerate(embedding_models):
                # Calculate progress: each model gets equal weight
                base_progress = int((model_idx / len(embedding_models)) * 100)
                model_progress_range = 100 // len(embedding_models)  # Progress range for this model

                self._update_progress(workflow_id, WorkflowStage.GENERATING_EMBEDDINGS,
                                    base_progress,
                                    f"Generating embeddings with {model} ({total_chunks} chunks)")

                # Create progress callback for batch-level updates
                def embedding_progress_callback(current_batch, total_batches, batch_message):
                    """Report progress during embedding generation"""
                    # Calculate progress within this model's range
                    batch_progress = int((current_batch / total_batches) * model_progress_range)
                    overall_progress = base_progress + batch_progress

                    # Update progress with batch details
                    self._update_progress(
                        workflow_id,
                        WorkflowStage.GENERATING_EMBEDDINGS,
                        overall_progress,
                        f"Generating embeddings with {model}: {batch_message}"
                    )

                # Generate embeddings with progress callback
                logger.info(f"Starting embedding generation with {model} for {total_chunks} chunks")
                model_results = self.embedding_engine.generate_embeddings(
                    all_chunks,
                    [model],
                    progress_callback=embedding_progress_callback
                )
                all_embeddings_by_model.update(model_results)

                if model in model_results:
                    workflow.embeddings_by_model[model] = len(model_results[model])
                    logger.info(f"Completed {len(model_results[model])} embeddings with {model}")

            # Save embeddings
            embeddings_dir = workflow_dir / "embeddings"
            embeddings_dir.mkdir(exist_ok=True)

            workflow.saved_embedding_files = self.embedding_engine.save_embeddings(
                all_embeddings_by_model, str(embeddings_dir))

            # Stage 4: Store in ChromaDB
            self._update_progress(workflow_id, WorkflowStage.STORING_VECTORS, 0,
                                "Storing embeddings in vector database")

            workflow.chroma_collections = self.embedding_engine.store_in_chroma(
                all_embeddings_by_model, workflow_id)

            # Stage 5: Complete
            end_time = time.time()
            workflow.duration_seconds = end_time - start_time
            workflow.completed_at = datetime.now().isoformat()
            workflow.status = WorkflowStatus.COMPLETED

            self._update_progress(workflow_id, WorkflowStage.COMPLETED, 100,
                                f"Workflow completed successfully in {workflow.duration_seconds:.2f} seconds")

            # Mark complete in progress manager
            try:
                self.progress_manager.complete_workflow(
                    workflow_id=workflow_id,
                    message=f"Workflow completed successfully in {workflow.duration_seconds:.2f} seconds"
                )
            except Exception as e:
                logger.error(f"Failed to mark workflow complete in progress manager: {e}")

            # Save workflow result
            self._save_workflow_result(workflow_id)

            # Register documents in enhanced document manager
            self._register_documents_in_enhanced_manager(workflow_id)

            # Link documents to workflow in VectorDatabaseManager
            try:
                # Use global import (from line 31) - access via sys.modules to avoid scoping issues
                # This avoids Python treating VectorDatabaseManager as a local variable when
                # it was previously imported conditionally inside a try block
                import sys
                VectorDatabaseManager_class = sys.modules['AutoRAG.vector_db_manager'].VectorDatabaseManager
                vector_db = VectorDatabaseManager_class(str(self.chroma_db_path))
                linked_count = 0

                for processed_doc in workflow.processed_documents:
                    doc_id = processed_doc.get('id')
                    if doc_id:
                        try:
                            vector_db.link_document_to_workflow(
                                doc_id=doc_id,
                                workflow_id=workflow_id
                            )
                            linked_count += 1
                            logger.debug(f"Linked document {doc_id} to workflow {workflow_id}")
                        except Exception as link_error:
                            logger.warning(f"Failed to link document {doc_id} to workflow {workflow_id}: {link_error}")
                    else:
                        logger.warning(f"Skipping document without ID in workflow {workflow_id}")

                logger.info(f"Successfully linked {linked_count} documents to workflow {workflow_id} in VectorDatabaseManager")
            except Exception as e:
                logger.error(f"Failed to link documents to workflow in VectorDatabaseManager: {e}")
                # Don't fail the workflow if linking fails - log and continue

            logger.info(f"Workflow {workflow_id} completed successfully")

        except Exception as e:
            logger.error(f"Workflow {workflow_id} failed: {e}")

            workflow = self._workflows[workflow_id]
            workflow.status = WorkflowStatus.FAILED
            workflow.stage = WorkflowStage.FAILED
            workflow.error_message = str(e)
            workflow.error_traceback = traceback.format_exc()
            workflow.completed_at = datetime.now().isoformat()
            workflow.duration_seconds = time.time() - start_time

            self._update_progress(workflow_id, WorkflowStage.FAILED, 0,
                                f"Workflow failed: {str(e)}")

            # Mark failed in progress manager
            try:
                self.progress_manager.fail_workflow(workflow_id, str(e))
            except Exception as ex:
                logger.error(f"Failed to mark workflow failed in progress manager: {ex}")

            self._save_workflow_result(workflow_id)
        finally:
            # Clean up thread tracking
            self._workflow_threads.pop(workflow_id, None)

    def _update_progress(self, workflow_id: str, stage: WorkflowStage,
                        progress_percent: int, message: str):
        """Update workflow progress"""
        if workflow_id not in self._workflows:
            return

        workflow = self._workflows[workflow_id]

        # Calculate completed steps based on stage
        stage_to_step = {
            WorkflowStage.INITIALIZING: 0,
            WorkflowStage.PROCESSING_DOCUMENTS: 1,
            WorkflowStage.CHUNKING: 2,
            WorkflowStage.GENERATING_EMBEDDINGS: 3,
            WorkflowStage.STORING_VECTORS: 4,
            WorkflowStage.COMPLETED: 5,
            WorkflowStage.FAILED: 0
        }

        completed_steps = stage_to_step.get(stage, 0)

        workflow.stage = stage
        workflow.progress = WorkflowProgress(
            stage=stage,
            progress_percent=progress_percent,
            current_step=message,
            total_steps=5,
            completed_steps=completed_steps,
            message=message,
            updated_at=datetime.now().isoformat()
        )

        # Sync with progress manager for status page (SimpleProgressTracker)
        try:
            # Calculate overall progress (0-100) across all stages
            # Each stage gets equal weight (20% each for 5 stages)
            stage_weights = {
                WorkflowStage.INITIALIZING: 0,
                WorkflowStage.PROCESSING_DOCUMENTS: 20,
                WorkflowStage.CHUNKING: 40,
                WorkflowStage.GENERATING_EMBEDDINGS: 60,
                WorkflowStage.STORING_VECTORS: 80,
                WorkflowStage.COMPLETED: 100,
                WorkflowStage.FAILED: 0
            }

            # Get base progress for this stage
            base_progress = stage_weights.get(stage, 0)

            # Add progress within stage (scaled to 20% range)
            # If stage is COMPLETED, use 100%, otherwise add fractional progress
            if stage == WorkflowStage.COMPLETED:
                overall_progress = 100
            elif stage == WorkflowStage.FAILED:
                overall_progress = 0
            else:
                # Add fraction of this stage's 20% weight
                stage_progress = int((progress_percent / 100.0) * 20)
                overall_progress = base_progress + stage_progress

            # Ensure progress is within 0-100 range
            overall_progress = max(0, min(100, overall_progress))

            # Map stage names to frontend-compatible names
            stage_name_map = {
                WorkflowStage.INITIALIZING: 'Initializing workflow',
                WorkflowStage.PROCESSING_DOCUMENTS: 'Processing documents',
                WorkflowStage.CHUNKING: 'Chunking documents',
                WorkflowStage.GENERATING_EMBEDDINGS: 'Generating embeddings',
                WorkflowStage.STORING_VECTORS: 'Storing vectors',
                WorkflowStage.COMPLETED: 'Completed',
                WorkflowStage.FAILED: 'Failed'
            }
            current_stage = stage_name_map.get(stage, 'Processing...')

            # Update progress with stage information
            self.progress_manager.update_progress(
                workflow_id=workflow_id,
                progress_percent=overall_progress,
                message=message,
                current_stage=current_stage
            )

        except Exception as e:
            logger.error(f"Failed to update progress manager: {e}")

        # Call status callbacks
        if workflow_id in self._status_callbacks:
            for callback in self._status_callbacks[workflow_id]:
                try:
                    callback(workflow)
                except Exception as e:
                    logger.error(f"Status callback failed: {e}")

    def _doc_to_dict(self, doc: Document) -> Dict:
        """Convert Document to dictionary"""
        return {
            'id': doc.id,
            'filename': doc.filename,
            'content_length': len(doc.content),
            'metadata': doc.metadata,
            'source': doc.source,
            'processed_at': doc.processed_at
        }

    def _chunk_to_dict(self, chunk: Chunk) -> Dict:
        """Convert Chunk to dictionary"""
        return {
            'chunk_id': chunk.chunk_id,
            'document_id': chunk.document_id,
            'document_name': chunk.document_name,
            'page_number': chunk.page_number,
            'content': chunk.content,
            'method': chunk.method,
            'chunking_method': chunk.method,
            'metadata': chunk.metadata,
            'created_at': chunk.created_at
        }

    def _save_workflow_result(self, workflow_id: str):
        """Save workflow result to disk"""
        if workflow_id not in self._workflows:
            return

        workflow = self._workflows[workflow_id]
        workflow_dir = self.base_output_dir / workflow_id
        workflow_dir.mkdir(parents=True, exist_ok=True)

        result_file = workflow_dir / "workflow_result.json"

        # Convert to dictionary for JSON serialization
        workflow_dict = workflow_to_dict(workflow)

        with open(result_file, 'w', encoding='utf-8') as f:
            try:
                # Try with the pre-converted dictionary first
                json.dump(workflow_dict, f, indent=2)
            except (TypeError, ValueError) as e:
                logger.warning(f"Primary serialization failed, using custom encoder: {e}")
                # Fallback to custom encoder with original workflow
                workflow_dict_fallback = asdict(workflow)
                json.dump(workflow_dict_fallback, f, indent=2, cls=WorkflowJSONEncoder)

        logger.info(f"Saved workflow result to {result_file}")

    def _register_documents_in_enhanced_manager(self, workflow_id: str):
        """Register documents from completed workflow in enhanced document manager"""
        try:
            # Robust import chain - use absolute import first (most reliable)
            create_enhanced_document_manager = None
            import_error = None

            try:
                from AutoRAG.core.enhanced_document_manager import create_enhanced_document_manager
            except ImportError as e1:
                import_error = e1
                try:
                    from core.enhanced_document_manager import create_enhanced_document_manager
                except ImportError as e2:
                    import_error = e2
                    # Last resort: add parent directory to path
                    try:
                        import sys
                        from pathlib import Path
                        project_root = Path(__file__).parent.parent
                        if str(project_root) not in sys.path:
                            sys.path.insert(0, str(project_root))
                        from core.enhanced_document_manager import create_enhanced_document_manager
                    except ImportError as e3:
                        import_error = e3

            if create_enhanced_document_manager is None:
                raise ImportError(f"Could not import create_enhanced_document_manager after all attempts: {import_error}")

            workflow = self._workflows.get(workflow_id)
            if not workflow or workflow.status != WorkflowStatus.COMPLETED:
                logger.debug(f"Skipping document registration for workflow {workflow_id} (not completed)")
                return

            # Create enhanced document manager
            doc_manager = create_enhanced_document_manager(
                base_output_dir=str(self.base_output_dir),
                chroma_db_path=str(self.chroma_db_path)
            )
            
            # Register uploaded documents using ACTUAL document IDs from processed_documents
            uploaded_count = 0
            for i, file_info in enumerate(workflow.uploaded_files or []):
                try:
                    # Get the ACTUAL document_id from processed_documents (matches ChromaDB)
                    document_id = None
                    if hasattr(workflow, 'processed_documents') and workflow.processed_documents:
                        if i < len(workflow.processed_documents):
                            document_id = workflow.processed_documents[i].get('id')
                    
                    # Skip registration if document ID cannot be found (prevents ID mismatch with ChromaDB)
                    if not document_id:
                        logger.error(f"Could not find document ID for uploaded file {i} in processed_documents. Skipping registration to prevent ID mismatch with ChromaDB.")
                        continue
                    
                    # Pass workflow object directly to avoid querying by ID
                    doc_manager._register_workflow_document_direct(workflow_id, document_id, workflow, file_index=i)

                    # Handle both string filenames and dict file_info
                    if isinstance(file_info, dict):
                        filename = file_info.get('filename', 'unknown')
                    else:
                        filename = str(file_info)

                    logger.info(f"✅ Registered uploaded document: {filename} with ID: {document_id}")
                    uploaded_count += 1
                except Exception as doc_error:
                    logger.warning(f"Failed to register uploaded document {i}: {doc_error}")
                    logger.error(f"Registration error details: {doc_error}", exc_info=True)

            # Register PubMed documents using ACTUAL document IDs from processed_documents
            pubmed_count = 0
            uploaded_file_count = len(workflow.uploaded_files or [])
            for i, pubmed_doc in enumerate(workflow.selected_pubmed_docs or []):
                try:
                    # Get the ACTUAL document_id from processed_documents (matches ChromaDB)
                    document_id = None
                    proc_doc_index = uploaded_file_count + i  # PubMed docs come after uploaded files
                    if hasattr(workflow, 'processed_documents') and workflow.processed_documents:
                        if proc_doc_index < len(workflow.processed_documents):
                            document_id = workflow.processed_documents[proc_doc_index].get('id')
                    
                    # Skip registration if document ID cannot be found (prevents ID mismatch with ChromaDB)
                    if not document_id:
                        logger.error(f"Could not find document ID for PubMed document {i} in processed_documents. Skipping registration to prevent ID mismatch with ChromaDB.")
                        continue
                    
                    # Pass workflow object directly to avoid querying by ID
                    doc_manager._register_workflow_document_direct(workflow_id, document_id, workflow, file_index=uploaded_file_count + i, is_pubmed=True)

                    # Handle both dict and other formats
                    if isinstance(pubmed_doc, dict):
                        title = pubmed_doc.get('title', 'unknown')
                    else:
                        title = str(pubmed_doc)

                    logger.info(f"✅ Registered PubMed document: {title} with ID: {document_id}")
                    pubmed_count += 1
                except Exception as doc_error:
                    logger.warning(f"Failed to register PubMed document {i}: {doc_error}")
                    logger.error(f"Registration error details: {doc_error}", exc_info=True)

            logger.info(f"Successfully registered {uploaded_count} uploaded documents and {pubmed_count} PubMed documents for workflow {workflow_id}")

            # Verify registration succeeded
            expected_docs = len(workflow.uploaded_files or []) + len(workflow.selected_pubmed_docs or [])
            actual_registered = uploaded_count + pubmed_count

            if actual_registered < expected_docs:
                logger.warning(f"REGISTRATION WARNING: Only {actual_registered}/{expected_docs} documents registered for workflow {workflow_id}")
                # Attempt recovery for any missed documents
                self._attempt_recovery_registration(workflow_id)

        except Exception as e:
            logger.error(f"CRITICAL: Document registration failed for workflow {workflow_id}: {e}")
            logger.error(f"Full error traceback:", exc_info=True)

            # Mark workflow with registration warning (but don't fail the workflow)
            if workflow_id in self._workflows:
                workflow = self._workflows[workflow_id]
                if workflow.error_message:
                    workflow.error_message = workflow.error_message + f"\n[REGISTRATION FAILED] {e}"
                else:
                    workflow.error_message = f"[REGISTRATION FAILED] {e}"

            # Attempt recovery registration
            self._attempt_recovery_registration(workflow_id)

    def _attempt_recovery_registration(self, workflow_id: str):
        """
        Attempt to recover document registration by directly writing to registry.

        This is a fallback mechanism when normal registration fails.
        Directly writes to document_registry.json without going through EnhancedDocumentManager.

        Args:
            workflow_id: The workflow ID to recover documents for
        """
        logger.info(f"Attempting recovery registration for workflow {workflow_id}")

        workflow = self._workflows.get(workflow_id)
        if not workflow:
            logger.error(f"Cannot recover: workflow {workflow_id} not found in memory")
            return

        registry_path = Path(self.chroma_db_path) / "document_registry.json"

        try:
            # Load existing registry
            if registry_path.exists():
                with open(registry_path, 'r') as f:
                    registry = json.load(f)
            else:
                registry = {"documents": {}, "last_updated": ""}

            # Ensure documents section exists
            if "documents" not in registry:
                registry["documents"] = {}

            # Get list of documents from workflow
            processed_docs = workflow.processed_documents or []
            if not processed_docs:
                logger.warning(f"No processed documents found for workflow {workflow_id}")
                return

            registered_count = 0

            for i, proc_doc in enumerate(processed_docs):
                doc_id = proc_doc.get('id')
                if not doc_id:
                    continue

                # Skip if already registered
                if doc_id in registry["documents"]:
                    logger.debug(f"Document {doc_id} already registered, skipping")
                    continue

                # Determine if this is an uploaded file or PubMed document
                uploaded_file_count = len(workflow.uploaded_files or [])
                is_pubmed = i >= uploaded_file_count
                file_path = ""

                # Get document info
                if is_pubmed:
                    pubmed_idx = i - uploaded_file_count
                    pubmed_docs = workflow.selected_pubmed_docs or []
                    if pubmed_idx < len(pubmed_docs):
                        pubmed_doc = pubmed_docs[pubmed_idx]
                        doc_name = pubmed_doc.get('title', proc_doc.get('filename', 'Unknown'))
                        source = 'pubmed'
                    else:
                        doc_name = proc_doc.get('filename', 'Unknown')
                        source = 'pubmed'
                else:
                    uploaded_files = workflow.uploaded_files or []
                    if i < len(uploaded_files):
                        file_info = uploaded_files[i]
                        if isinstance(file_info, dict):
                            doc_name = file_info.get('filename', proc_doc.get('filename', 'Unknown'))
                            file_path = file_info.get('filepath', '')
                        else:
                            doc_name = str(file_info)
                    else:
                        doc_name = proc_doc.get('filename', 'Unknown')
                    source = 'upload'

                file_hash = ""
                if file_path:
                    try:
                        file_path_obj = Path(file_path)
                        if file_path_obj.exists():
                            file_hash = hashlib.sha256(file_path_obj.read_bytes()).hexdigest()
                    except Exception as hash_error:
                        logger.warning(f"Could not compute recovery file hash for {file_path}: {hash_error}")

                # Build registry entry
                registry["documents"][doc_id] = {
                    "document_id": doc_id,
                    "document_name": doc_name,
                    "source": source,
                    "file_path": file_path,
                    "file_size": proc_doc.get('metadata', {}).get('file_size', 0),
                    "file_hash": file_hash,
                    "added_date": datetime.now().isoformat(),
                    "last_updated": datetime.now().isoformat(),
                    "chunking_methods": list(workflow.chunking_methods) if workflow.chunking_methods else [],
                    "embedding_models": list(workflow.embedding_models) if workflow.embedding_models else [],
                    "total_chunks": sum(workflow.chunks_by_method.values()) if workflow.chunks_by_method else 0,
                    "total_embeddings": sum(workflow.embeddings_by_model.values()) if workflow.embeddings_by_model else 0,
                    "chunks_by_method": dict(workflow.chunks_by_method) if workflow.chunks_by_method else {},
                    "embeddings_by_model": dict(workflow.embeddings_by_model) if workflow.embeddings_by_model else {},
                    "chroma_collections": dict(workflow.chroma_collections) if workflow.chroma_collections else {},
                    "workflow_id": workflow_id,
                    "status": "recovered"
                }

                registered_count += 1
                logger.info(f"Recovery registered document: {doc_name} (ID: {doc_id})")

            # Save updated registry
            if registered_count > 0:
                registry["last_updated"] = datetime.now().isoformat()
                with open(registry_path, 'w') as f:
                    json.dump(registry, f, indent=2, default=str)

                logger.info(f"Recovery registration complete: {registered_count} documents registered for workflow {workflow_id}")
            else:
                logger.info(f"Recovery registration: no new documents to register for workflow {workflow_id}")

        except Exception as e:
            logger.error(f"Recovery registration failed for workflow {workflow_id}: {e}")
            logger.error("Full traceback:", exc_info=True)

    def load_workflow_result(self, workflow_id: str) -> Optional[WorkflowResult]:
        """Load workflow result from disk"""
        result_file = self.base_output_dir / workflow_id / "workflow_result.json"

        if not result_file.exists():
            return None

        try:
            # Check if file is empty or too small to be valid JSON
            if result_file.stat().st_size < 10:
                logger.warning(f"Workflow result file {workflow_id} is too small, likely corrupted")
                self._handle_corrupted_workflow_file(workflow_id, result_file)
                return None

            with open(result_file, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                
                # Check for basic JSON structure
                if not content.startswith('{') or not content.endswith('}'):
                    logger.warning(f"Workflow result file {workflow_id} has invalid JSON structure")
                    self._handle_corrupted_workflow_file(workflow_id, result_file)
                    return None
                
                workflow_dict = json.loads(content)

            # Validate required fields
            required_fields = ['workflow_id', 'status', 'stage', 'progress']
            for field in required_fields:
                if field not in workflow_dict:
                    logger.warning(f"Workflow result {workflow_id} missing required field: {field}")
                    self._handle_corrupted_workflow_file(workflow_id, result_file)
                    return None

            # Convert back to WorkflowResult
            # Handle nested dataclasses
            progress_dict = workflow_dict['progress']
            workflow_dict['progress'] = WorkflowProgress(**progress_dict)
            workflow_dict['status'] = WorkflowStatus(workflow_dict['status'])
            workflow_dict['stage'] = WorkflowStage(workflow_dict['stage'])

            workflow = WorkflowResult(**workflow_dict)
            self._workflows[workflow_id] = workflow

            return workflow

        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error in workflow result {workflow_id}: {e}")
            self._handle_corrupted_workflow_file(workflow_id, result_file)
            return None
        except Exception as e:
            logger.error(f"Failed to load workflow result {workflow_id}: {e}")
            return None

    def _handle_corrupted_workflow_file(self, workflow_id: str, result_file):
        """Handle corrupted workflow files by moving them to a backup location"""
        try:
            import shutil
            from datetime import datetime
            
            # Create backup directory
            backup_dir = self.base_output_dir / "corrupted_workflows"
            backup_dir.mkdir(exist_ok=True)
            
            # Create timestamped backup filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_file = backup_dir / f"{workflow_id}_{timestamp}.json.corrupted"
            
            # Move corrupted file to backup
            shutil.move(str(result_file), str(backup_file))
            logger.info(f"Moved corrupted workflow file to: {backup_file}")
            
            # Also clean up the entire workflow directory if it's mostly empty
            workflow_dir = result_file.parent
            remaining_files = list(workflow_dir.glob('*'))
            if len(remaining_files) <= 1:  # Only chunks dir or similar
                shutil.rmtree(workflow_dir, ignore_errors=True)
                logger.info(f"Cleaned up corrupted workflow directory: {workflow_dir}")
                
        except Exception as cleanup_error:
            logger.error(f"Failed to handle corrupted workflow file {workflow_id}: {cleanup_error}")

    def cleanup_workflow(self, workflow_id: str):
        """Clean up workflow resources"""
        if workflow_id in self._workflows:
            del self._workflows[workflow_id]

        if workflow_id in self._status_callbacks:
            del self._status_callbacks[workflow_id]

        logger.info(f"Cleaned up workflow {workflow_id}")

    def recover_unregistered_documents(self) -> int:
        """
        Scan for completed workflows with unregistered documents and register them.

        Should be called on application startup to automatically recover any orphaned
        documents from past workflows that failed to register.

        Returns:
            Number of documents recovered
        """
        logger.info("Scanning for unregistered documents from completed workflows...")

        workflow_results_dir = self.base_output_dir
        recovered_count = 0

        # Load current registry
        registry_path = Path(self.chroma_db_path) / "document_registry.json"
        if registry_path.exists():
            try:
                with open(registry_path, 'r') as f:
                    registry = json.load(f)
            except Exception as e:
                logger.error(f"Failed to load registry for startup recovery: {e}")
                return 0
        else:
            registry = {"documents": {}}

        registered_docs = registry.get("documents", {})

        # Scan all workflow directories
        for workflow_dir in workflow_results_dir.iterdir():
            if not workflow_dir.is_dir():
                continue

            # Skip special directories
            if workflow_dir.name in ['synthetic_dataset', 'corrupted_workflows']:
                continue

            workflow_result_file = workflow_dir / "workflow_result.json"
            if not workflow_result_file.exists():
                continue

            try:
                with open(workflow_result_file, 'r') as f:
                    workflow_data = json.load(f)

                if workflow_data.get("status") != "completed":
                    continue

                workflow_id = workflow_data.get("workflow_id")
                if not workflow_id:
                    continue

                # Check if documents are registered
                processed_docs = workflow_data.get("processed_documents", [])
                if not processed_docs:
                    continue

                # Find unregistered documents
                unregistered = []
                for doc in processed_docs:
                    doc_id = doc.get("id")
                    if doc_id and doc_id not in registered_docs:
                        unregistered.append(doc)

                if not unregistered:
                    continue

                logger.info(f"Found {len(unregistered)} unregistered documents in workflow {workflow_id[:8]}")

                # Build and register each missing document
                uploaded_files = workflow_data.get("uploaded_files", [])
                selected_pubmed_docs = workflow_data.get("selected_pubmed_docs", [])
                uploaded_file_count = len(uploaded_files)

                for i, doc in enumerate(processed_docs):
                    doc_id = doc.get("id")
                    if not doc_id or doc_id in registered_docs:
                        continue

                    # Determine source type
                    is_pubmed = i >= uploaded_file_count
                    file_path = ""

                    if is_pubmed:
                        pubmed_idx = i - uploaded_file_count
                        if pubmed_idx < len(selected_pubmed_docs):
                            pubmed_doc = selected_pubmed_docs[pubmed_idx]
                            doc_name = pubmed_doc.get('title', doc.get('filename', 'Unknown'))
                        else:
                            doc_name = doc.get('filename', 'Unknown')
                        source = 'pubmed'
                    else:
                        if i < len(uploaded_files):
                            file_info = uploaded_files[i]
                            if isinstance(file_info, dict):
                                doc_name = file_info.get('filename', doc.get('filename', 'Unknown'))
                                file_path = file_info.get('filepath', '')
                            else:
                                doc_name = str(file_info)
                        else:
                            doc_name = doc.get('filename', 'Unknown')
                        source = 'upload'

                    file_hash = ""
                    if file_path:
                        try:
                            file_path_obj = Path(file_path)
                            if file_path_obj.exists():
                                file_hash = hashlib.sha256(file_path_obj.read_bytes()).hexdigest()
                        except Exception as hash_error:
                            logger.warning(f"Could not compute startup recovery file hash for {file_path}: {hash_error}")

                    # Create registry entry
                    registry["documents"][doc_id] = {
                        "document_id": doc_id,
                        "document_name": doc_name,
                        "source": source,
                        "file_path": file_path,
                        "file_size": doc.get('metadata', {}).get('file_size', 0),
                        "file_hash": file_hash,
                        "added_date": datetime.now().isoformat(),
                        "last_updated": datetime.now().isoformat(),
                        "chunking_methods": workflow_data.get("chunking_methods", []),
                        "embedding_models": workflow_data.get("embedding_models", []),
                        "total_chunks": sum(workflow_data.get("chunks_by_method", {}).values()),
                        "total_embeddings": sum(workflow_data.get("embeddings_by_model", {}).values()),
                        "chunks_by_method": workflow_data.get("chunks_by_method", {}),
                        "embeddings_by_model": workflow_data.get("embeddings_by_model", {}),
                        "chroma_collections": workflow_data.get("chroma_collections", {}),
                        "workflow_id": workflow_id,
                        "status": "recovered_on_startup"
                    }

                    recovered_count += 1
                    logger.info(f"Startup recovery: registered {doc_name} (ID: {doc_id}) from workflow {workflow_id[:8]}")

            except Exception as e:
                logger.warning(f"Error processing workflow {workflow_dir.name} during startup recovery: {e}")

        # Save updated registry if we recovered any documents
        if recovered_count > 0:
            try:
                registry["last_updated"] = datetime.now().isoformat()
                with open(registry_path, 'w') as f:
                    json.dump(registry, f, indent=2, default=str)
                logger.info(f"Startup recovery complete: {recovered_count} documents recovered and registered")

                # Also link recovered documents to workflows in VectorDatabaseManager
                try:
                    vector_db = VectorDatabaseManager(str(self.chroma_db_path))
                    linked_count = 0

                    for doc_id, doc_info in registry["documents"].items():
                        workflow_id = doc_info.get("workflow_id")
                        if workflow_id and doc_info.get("status") == "recovered_on_startup":
                            try:
                                vector_db.link_document_to_workflow(
                                    doc_id=doc_id,
                                    workflow_id=workflow_id
                                )
                                linked_count += 1
                            except Exception as link_error:
                                logger.warning(f"Failed to link recovered document {doc_id} to workflow {workflow_id}: {link_error}")

                    if linked_count > 0:
                        logger.info(f"Linked {linked_count} recovered documents to workflows in VectorDatabaseManager")
                except Exception as e:
                    logger.error(f"Failed to link recovered documents in VectorDatabaseManager: {e}")

            except Exception as e:
                logger.error(f"Failed to save registry after startup recovery: {e}")
        else:
            logger.info("Startup recovery complete: no unregistered documents found")

        return recovered_count

    def shutdown(self):
        """Shutdown workflow manager and clean up resources"""
        logger.info("Shutting down workflow manager")

        # Cleanup embedding models
        self.embedding_engine.cleanup_models()

        logger.info("Workflow manager shutdown complete")
