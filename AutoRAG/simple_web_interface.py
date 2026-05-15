#!/usr/bin/env python3
"""
Enhanced Web Interface for Model Comparison Workflow
Complete Flask application with navigation and all features
"""

# CRITICAL: Set environment variables BEFORE any other imports
import os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['OBJC_DISABLE_INITIALIZE_FORK_SAFETY'] = 'YES'

# Set multiprocessing start method to 'spawn' to prevent fork issues
import multiprocessing
try:
    multiprocessing.set_start_method('spawn', force=True)
except RuntimeError:
    pass  # Already set

import json
import uuid
import time
import logging
import traceback
import warnings
import threading
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import sys

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    from pathlib import Path

    # Load .env from the same directory as this file
    env_path = Path(__file__).parent / '.env'
    load_dotenv(env_path)

    # Also try loading from current directory
    load_dotenv('.env')
except ImportError:
    pass

# Configure matplotlib to use non-interactive backend to avoid GUI issues
import matplotlib
matplotlib.use('Agg')

# Suppress deprecation warnings from transformers library
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers.utils.generic")
warnings.filterwarnings("ignore", category=FutureWarning, module="torch.utils._pytree")

from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, send_file, send_from_directory, make_response, Response
from flask_cors import CORS
from werkzeug.utils import secure_filename
import numpy as np
from sklearn.decomposition import PCA
import plotly.graph_objects as go

# Add the project root directory to Python path
sys.path.append(str(Path(__file__).parent.parent))

# Use absolute imports
from AutoRAG.simple_model_comparison_workflow import SimpleModelComparisonWorkflow, get_workflow
from AutoRAG.api.evaluation_routes import evaluation_bp
from AutoRAG.api.scientist_routes import scientist_bp
from AutoRAG.api.document_compat_routes import document_compat_bp
from AutoRAG.api.enhanced_document_routes import enhanced_document_bp
from AutoRAG.api.fine_tuning_routes import fine_tuning_bp
from AutoRAG.vector_indexing_routes import (
    vector_indexing_bp,
    evaluation_page as vector_indexing_evaluation_page,
)
# Import orphan cleanup API routes
try:
    from AutoRAG.api.orphan_cleanup_routes import orphan_cleanup_bp
except ImportError:
    logger.warning("Orphan cleanup routes not available")
    orphan_cleanup_bp = None
from AutoRAG.improved_pubmed_retriever import ImprovedPubMedRetriever, SearchField
from AutoRAG.unified_visualizer import UnifiedEmbeddingVisualizer
from AutoRAG.simple_progress_tracker import get_progress_tracker
from AutoRAG.simple_status_routes import setup_simple_status_routes
from workflow_progress_manager import get_progress_manager, WorkflowStage
from AutoRAG.utils.workflow_paths import (
    get_root,
    get_workflow_dirs,
    workflow_file,
    list_workflows as iter_workflows,
)
try:
    from AutoRAG.vector_db_manager import VectorDatabaseManager
except Exception as vector_import_error:  # pragma: no cover - optional dependency
    VectorDatabaseManager = None
    logging.getLogger(__name__).warning(
        "VectorDatabaseManager import failed: %s. Vector DB features disabled.",
        vector_import_error
    )

# Configure Flask app
app = Flask(__name__, 
           template_folder='templates',
           static_folder='static')
app.secret_key = 'dev-secret-key'  # Change in production
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size (for large document updates)
app.config['MAX_FORM_MEMORY_SIZE'] = 100 * 1024 * 1024  # 100MB max form memory (for FormData)

# Enable CORS for API access
CORS(app, resources={
    r"/api/*": {
        "origins": "*",
        "methods": ["GET", "POST", "DELETE", "PUT", "OPTIONS"],
        "allow_headers": ["Content-Type", "X-Requested-With", "Authorization"]
    }
})

# Add CORS headers to all responses
@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization,X-Requested-With')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants and paths
UPLOAD_DIR = Path('./simple_uploads')
WORKFLOW_ROOT = get_root(Path('./workflow_results'))
WORKFLOW_RESULTS_DIR = WORKFLOW_ROOT  # Alias for backward compatibility
WORKFLOW_STATUS_FILE = WORKFLOW_ROOT / 'workflow_status.json'
VECTOR_DB_DIR = Path('./simple_vector_db')
ALLOWED_EXTENSIONS = {'pdf', 'txt', 'docx'}

# Ensure directories exist
UPLOAD_DIR.mkdir(exist_ok=True)
VECTOR_DB_DIR.mkdir(exist_ok=True)

# Global workflow status
workflow_status = {}

# Setup simplified status routes
setup_simple_status_routes(app, workflow_status)


def _workflow_dirs(workflow_id: str, create: bool = False) -> Dict[str, Path]:
    """Return canonical directories for a workflow."""
    return get_workflow_dirs(workflow_id, base_dir=WORKFLOW_ROOT, create=create)


def _workflow_result_path(workflow_id: str) -> Path:
    """Return the path to the workflow_result.json file."""
    return workflow_file(workflow_id, "workflow_result.json", base_dir=WORKFLOW_ROOT, create_parent=False)


def _load_workflow_result(workflow_id: str) -> Optional[Dict[str, Any]]:
    """Load workflow result JSON if available."""
    result_path = _workflow_result_path(workflow_id)
    if not result_path.exists():
        return None
    try:
        with open(result_path, 'r') as f:
            data = json.load(f)
        data.setdefault('workflow_id', workflow_id)
        return data
    except Exception as exc:
        logger.error(f"Failed to load workflow result for {workflow_id}: {exc}")
        return None


def _load_workflow_configuration(workflow_id: str) -> Dict[str, Any]:
    """
    Retrieve the persisted configuration (chunking, embedding, language, pubmed flags)
    that was used for a workflow so incremental operations can reuse it.
    """
    logger.info("=" * 80)
    logger.info("📥 LOADING WORKFLOW CONFIGURATION")
    logger.info("=" * 80)
    logger.info(f"Workflow ID: {workflow_id}")

    workflow_result = _load_workflow_result(workflow_id)
    config_source = "workflow_result"

    if workflow_result is None:
        config_source = "workflow_status"
        workflow_result = workflow_status.get(workflow_id)
        logger.info(f"⚠️  No workflow_result.json found, using workflow_status")

    if not workflow_result:
        logger.error(f"❌ Workflow {workflow_id} not found in either source")
        raise ValueError(f"Workflow {workflow_id} not found. Cannot determine configuration.")

    logger.info(f"✅ Loaded workflow data from {config_source}")
    logger.info(f"   Workflow data keys: {list(workflow_result.keys())}")

    # Extract chunking methods with detailed logging
    chunking_methods = workflow_result.get('selected_chunking_methods') or workflow_result.get('chunking_methods') or []
    logger.info(f"   Chunking methods found: {chunking_methods}")

    # Extract embedding models with detailed logging
    embedding_models_raw = workflow_result.get('selected_embedding_models') or workflow_result.get('embedding_models') or []
    logger.info(f"   Embedding models (raw from {config_source}): {embedding_models_raw}")
    logger.info(f"   Embedding models type: {type(embedding_models_raw)}")
    embedding_models = _normalize_embedding_models(embedding_models_raw)
    if embedding_models_raw and not embedding_models:
        logger.warning("   ⚠️  No valid embedding models remained after normalization")
    elif embedding_models:
        for idx, model in enumerate(embedding_models):
            logger.info(f"      Normalized model {idx}: '{model}'")

    if not chunking_methods:
        logger.error(f"❌ No chunking methods found in workflow data")
        raise ValueError(f"Workflow {workflow_id} has no recorded chunking methods ({config_source}).")
    if not embedding_models:
        logger.error(f"❌ No embedding models found in workflow data")
        raise ValueError(f"Workflow {workflow_id} has no recorded embedding models ({config_source}).")

    # CRITICAL: Default to False to prevent unwanted synthetic dataset generation
    # when adding documents to existing workflows. This was a dangerous bug that
    # caused expensive/resource-intensive operations during simple document additions.
    synthetic_dataset_config = {
        "enabled": workflow_result.get('generate_synthetic_dataset', False),
        "target_questions": workflow_result.get('synthetic_dataset_target_questions'),
        "options": workflow_result.get('synthetic_dataset_options') or {},
        "metadata": {
            "semantic": workflow_result.get('synthetic_dataset_semantic'),
            "recursive": workflow_result.get('synthetic_dataset_recursive'),
            "propositional": workflow_result.get('synthetic_dataset_propositional')
        }
    }

    config = {
        "chunking_methods": chunking_methods,
        "embedding_models": embedding_models,
        "workflow_language": workflow_result.get('workflow_language') or workflow_result.get('effective_language'),
        "pubmed_config": {
            "selected_pubmed_docs": workflow_result.get('selected_pubmed_docs') or [],
            "pubmed_supplement": workflow_result.get('pubmed_supplement', False),
            "pubmed_query": workflow_result.get('pubmed_query'),
            "pubmed_count": workflow_result.get('pubmed_count'),
            "pubmed_date_range": workflow_result.get('pubmed_date_range'),
            "pubmed_search_field": workflow_result.get('pubmed_search_field')
        },
        "synthetic_dataset": synthetic_dataset_config
    }

    logger.info("✅ Configuration loaded successfully:")
    logger.info(f"   Chunking methods: {config['chunking_methods']}")
    logger.info(f"   Embedding models: {config['embedding_models']}")
    logger.info(f"   Language: {config['workflow_language']}")
    logger.info(f"   Synthetic dataset enabled: {config['synthetic_dataset']['enabled']}")
    logger.info("=" * 80)

    return config


def _incremental_output_dir(parent_workflow_id: str) -> Path:
    """Ensure incremental artefact directory exists for a workflow."""
    parent_dirs = _workflow_dirs(parent_workflow_id, create=True)
    incremental_dir = parent_dirs['workflow_dir'] / "incremental"
    incremental_dir.mkdir(parents=True, exist_ok=True)
    return incremental_dir


def _normalize_embedding_models(models: Optional[List[str]]) -> List[str]:
    """
    Convert stored embedding model aliases into their canonical Hugging Face IDs.
    Removes duplicates while preserving the original order.
    """
    if not models:
        return []

    normalized: List[str] = []
    seen: set[str] = set()

    for idx, model in enumerate(models):
        resolved = SimpleModelComparisonWorkflow.MODEL_NAME_MAP.get(model, model)
        if resolved != model:
            logger.info(f"      🔁 Resolved embedding model {idx}: '{model}' → '{resolved}'")
        if resolved in seen:
            logger.info(f"      ⚠️  Duplicate embedding model '{resolved}' skipped during normalization")
            continue
        normalized.append(resolved)
        seen.add(resolved)

    return normalized


def _run_document_append_workflow(parent_workflow_id: str,
                                  ingestion_id: str,
                                  file_path: Path,
                                  config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Process a new document using the existing workflow configuration and
    register it under the parent workflow.

    IMPORTANT: This function ONLY processes, chunks, and embeds the document.
    It does NOT and SHOULD NOT generate synthetic datasets or run evaluations.
    Those operations are only appropriate for initial workflow creation, not
    for incremental document additions.

    Args:
        parent_workflow_id: The workflow to add the document to
        ingestion_id: Unique ID for this document ingestion operation
        file_path: Path to the document file to process
        config: Workflow configuration (chunking methods, embedding models, etc.)

    Returns:
        Dictionary with processing results and document registration info
    """
    # Extract configuration with detailed logging
    chunking_methods = config.get('chunking_methods') or []
    embedding_models = _normalize_embedding_models(config.get('embedding_models') or [])
    config['embedding_models'] = embedding_models  # ensure downstream consumers see canonical IDs
    synthetic_cfg = config.get('synthetic_dataset') or {}

    # Debug logging for embedding model names
    logger.info("=" * 80)
    logger.info("📋 DOCUMENT APPEND CONFIGURATION DEBUG")
    logger.info("=" * 80)
    logger.info(f"Parent Workflow ID: {parent_workflow_id}")
    logger.info(f"Ingestion ID: {ingestion_id}")
    logger.info(f"File: {file_path}")
    logger.info(f"Chunking Methods: {chunking_methods}")
    logger.info(f"Embedding Models (from config): {embedding_models}")
    logger.info(f"Embedding Models Type: {type(embedding_models)}")
    if embedding_models:
        for idx, model in enumerate(embedding_models):
            logger.info(f"  Model {idx}: '{model}' (type: {type(model)})")
    logger.info("=" * 80)

    if not chunking_methods or not embedding_models:
        raise ValueError("Workflow configuration is incomplete. Cannot append document.")

    progress_manager = get_progress_manager()
    start_time = datetime.now()
    
    # Use the same output directory as the parent workflow (not incremental directory)
    # This ensures chunks and embeddings are stored in the parent workflow's directories
    parent_workflow_output_dir = str(WORKFLOW_ROOT)

    # Always disable synthetic dataset generation for incremental document additions
    logger.info("🔧 Initializing SimpleModelComparisonWorkflow for document append...")
    logger.info(f"   Parent Workflow ID: {parent_workflow_id}")
    logger.info(f"   Output directory: {parent_workflow_output_dir}")
    logger.info(f"   Vector DB enabled: True")
    logger.info(f"   Synthetic dataset: False")
    logger.info(f"   Append mode: True (using parent workflow directories)")

    try:
        workflow = SimpleModelComparisonWorkflow(
            output_dir=parent_workflow_output_dir,
            enable_vector_db=True,
            enable_synthetic_dataset=False,  # Never enable for document additions
            openai_api_key=None  # No API key needed when synthetic dataset is disabled
        )
        logger.info(f"✅ Workflow initialized successfully")
        logger.info(f"   Workflow device: {workflow.device}")
        logger.info(f"   Vector DB manager: {workflow.vector_db_manager is not None}")
    except Exception as e:
        logger.error(f"❌ Failed to initialize workflow: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise

    file_paths = [str(file_path)]

    def progress_callback(message: str, percent: Optional[float] = None):
        if not message:
            return
        normalized = message.lower()
        if 'process' in normalized and 'document' in normalized:
            progress_manager.update_stage(ingestion_id, WorkflowStage.PROCESSING_DOCUMENTS, int(percent or 0), message)
        elif 'chunk' in normalized:
            progress_manager.update_stage(ingestion_id, WorkflowStage.CHUNKING, int(percent or 0), message)
        elif 'embedding' in normalized or 'generating' in normalized:
            progress_manager.update_stage(ingestion_id, WorkflowStage.GENERATING_EMBEDDINGS, int(percent or 0), message)
        elif 'stor' in normalized or 'vector' in normalized:
            progress_manager.update_stage(ingestion_id, WorkflowStage.STORING_VECTORS, int(percent or 0), message)
        elif 'final' in normalized:
            progress_manager.update_stage(ingestion_id, WorkflowStage.FINALIZING, int(percent or 0), message)
        else:
            progress_manager.update_progress(
                workflow_id=ingestion_id,
                stage_progress=int(percent or 0),
                message=message
            )

    progress_manager.update_stage(
        ingestion_id,
        WorkflowStage.PROCESSING_DOCUMENTS,
        5,
        "Processing uploaded document"
    )

    # Defense in depth: ALWAYS disable synthetic dataset generation for document additions
    # This ensures no expensive/resource-intensive operations occur when users just
    # want to add a document to an existing workflow. Synthetic dataset generation
    # should only happen during initial workflow creation, never for incremental additions.
    logger.info("=" * 80)
    logger.info("🚀 STARTING WORKFLOW EXECUTION")
    logger.info("=" * 80)
    logger.info(f"Files to process: {file_paths}")
    logger.info(f"Chunking methods: {chunking_methods}")
    logger.info(f"Embedding models: {embedding_models}")
    logger.info(f"PubMed supplement: False")
    logger.info(f"Generate synthetic dataset: False")
    logger.info(f"Parent Workflow ID (for storage): {parent_workflow_id}")
    logger.info(f"Ingestion ID (for progress tracking): {ingestion_id}")
    logger.info("=" * 80)

    try:
        # Use parent_workflow_id for storage, but ingestion_id is still used for progress tracking
        results = workflow.run_workflow_with_combinations(
            uploaded_files=file_paths,
            selected_chunking_methods=chunking_methods,
            selected_embedding_models=embedding_models,
            pubmed_supplement=False,
            generate_synthetic_dataset=False,  # NEVER generate synthetic datasets for incremental document additions
            workflow_id=parent_workflow_id,  # Use parent workflow ID for storage
            append_to_workflow=True,  # Enable append mode to merge with existing chunks/embeddings
            progress_callback=progress_callback
        )
        logger.info("✅ Workflow execution completed successfully")
        logger.info(f"   Results keys: {list(results.keys())}")
        logger.info(f"   Status: {results.get('status')}")
        if 'combinations_processed' in results:
            logger.info(f"   Combinations processed: {len(results.get('combinations_processed', []))}")
    except Exception as e:
        logger.error("❌ Workflow execution failed")
        logger.error(f"   Error: {e}")
        logger.error(f"   Error type: {type(e).__name__}")
        import traceback
        logger.error("Full traceback:")
        logger.error(traceback.format_exc())
        raise

    # Load workflow results from parent workflow (where storage actually happened)
    workflow_result = workflow.get_workflow_results(parent_workflow_id) or results
    processed_documents_meta = {doc.get('file_name'): doc for doc in (workflow_result or {}).get('processed_documents', [])}

    documents = workflow._process_uploaded_documents(file_paths)
    for doc in documents:
        doc['source'] = doc.get('source', 'upload')
        meta = processed_documents_meta.get(doc.get('file_name'))
        if meta and meta.get('id'):
            doc['id'] = meta['id']
        else:
            doc.setdefault('id', f"{Path(doc.get('file_name', 'doc')).stem}-{uuid.uuid4().hex[:8]}")

    progress_manager.update_stage(
        ingestion_id,
        WorkflowStage.FINALIZING,
        90,
        "Registering document"
    )

    # Use parent_workflow_id for registration since that's where the workflow results are stored
    registration = workflow.register_documents_in_management_system(
        workflow_id=parent_workflow_id,  # Use parent workflow ID since storage happened there
        documents=documents,
        workflow_results_override=workflow_result,
        target_workflow_id=parent_workflow_id  # Documents should be registered under parent workflow
    )

    duration_seconds = (datetime.now() - start_time).total_seconds()
    progress_manager.complete_workflow(
        ingestion_id,
        duration_seconds,
        message="Document appended successfully"
    )

    return {
        "status": "success",
        "ingestion_id": ingestion_id,
        "workflow_result": workflow_result,
        "registration": registration,
        "document_ids": [doc.get('id') for doc in documents if doc.get('id')],
        "documents": documents
    }

def _build_workflow_summary(workflow_id: str, workflow_data: Dict[str, Any]) -> Dict[str, Any]:
    """Construct a summary dictionary for UI/API consumption."""
    processed_docs = workflow_data.get('processed_documents', []) or []
    uploaded_files: List[str] = []
    pubmed_docs: List[Dict[str, Any]] = []

    for doc in processed_docs:
        source = doc.get('source')
        filename = doc.get('filename') or doc.get('file_name') or doc.get('document_name')
        if source == 'upload' and filename:
            uploaded_files.append(filename)
        elif source == 'pubmed':
            pubmed_docs.append({
                'filename': filename or f"PubMed_{doc.get('id', 'unknown')}",
                'title': doc.get('metadata', {}).get('title') or doc.get('title', 'Unknown')
            })

    if not uploaded_files:
        uploaded_files = workflow_data.get('uploaded_files', []) or []

    deleted_docs = workflow_data.get('deleted_documents', []) or []

    chunks_by_method = workflow_data.get('chunks_by_method') or workflow_data.get('chunk_counts') or {}
    total_chunks = sum(chunks_by_method.values()) if chunks_by_method else workflow_data.get('total_chunks_created', 0)

    embeddings_by_model = workflow_data.get('embeddings_by_model') or {}
    if not embeddings_by_model and 'embedding_results' in workflow_data:
        for method_results in workflow_data['embedding_results'].values():
            for model_name, info in method_results.items():
                if isinstance(info, dict):
                    embeddings_by_model[model_name] = embeddings_by_model.get(model_name, 0) + info.get('num_chunks', 0)
    total_embeddings = sum(embeddings_by_model.values()) if embeddings_by_model else workflow_data.get('total_embeddings_created', 0)

    return {
        'id': workflow_id,
        'status': workflow_data.get('status', 'unknown'),
        'created_at': workflow_data.get('started_at') or workflow_data.get('timestamp', ''),
        'duration': workflow_data.get('duration_seconds', workflow_data.get('duration', 0)),
        'uploaded_files': uploaded_files,
        'pubmed_documents': pubmed_docs,
        'chunking_methods': list(chunks_by_method.keys()) or workflow_data.get('selected_chunking_methods', []),
        'embedding_models': list(embeddings_by_model.keys()) or workflow_data.get('selected_embedding_models', []),
        'has_deleted_documents': bool(deleted_docs),
        'deleted_documents_count': len(deleted_docs),
        'total_chunks': total_chunks,
        'total_embeddings': total_embeddings
    }


def _parse_datetime(value: Any) -> Optional[datetime]:
    """Parse timestamps that may arrive as epoch seconds or ISO strings."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value))
        except (ValueError, OSError):
            return None
    if isinstance(value, str) and value:
        try:
            # Replace trailing Z to support UTC ISO strings
            return datetime.fromisoformat(value.replace('Z', '+00:00'))
        except ValueError:
            return None
    return None


def _collect_recent_evaluations(limit: int = 10) -> List[Dict[str, Any]]:
    """
    Gather recent evaluation summaries for dashboard display.

    Returns a list of dictionaries with workflow metadata expected by the UI.
    """
    evaluations_dir = Path('./evaluation_results')
    if not evaluations_dir.exists():
        return []

    evaluation_entries: List[Dict[str, Any]] = []
    evaluation_files = sorted(
        evaluations_dir.glob('evaluation_*.json'),
        key=lambda path: path.stat().st_mtime,
        reverse=True
    )

    for file_path in evaluation_files:
        if len(evaluation_entries) >= limit:
            break

        try:
            with open(file_path, 'r') as f:
                evaluation_data = json.load(f)
        except Exception as exc:
            logger.warning(f"Failed to load evaluation file {file_path}: {exc}")
            continue

        workflow_id = evaluation_data.get('workflow_id') or file_path.stem.replace('evaluation_', '')
        summary = evaluation_data.get('summary', {})
        overall_average = summary.get('overall_averages', {}).get('average_score')

        try:
            overall_average = float(overall_average) * 100 if overall_average is not None else None
        except (TypeError, ValueError):
            overall_average = None

        evaluation_timestamp = evaluation_data.get('evaluation_timestamp') or evaluation_data.get('evaluated_at')
        evaluated_at = _parse_datetime(evaluation_timestamp)

        # Pull workflow status from in-memory cache or persisted workflow result files
        workflow_data = workflow_status.get(workflow_id, {})
        workflow_state = workflow_data.get('status')
        completed_at = workflow_data.get('completed_at') or workflow_data.get('updated_at')

        if not workflow_state:
            workflow_result = _load_workflow_result(workflow_id)
            if workflow_result:
                workflow_state = workflow_result.get('status', 'unknown')
                if not evaluated_at:
                    evaluated_at = _parse_datetime(
                        workflow_result.get('completed_at') or workflow_result.get('started_at')
                    )
            else:
                workflow_state = 'unknown'

        evaluated_at_iso = (evaluated_at or _parse_datetime(completed_at) or datetime.now()).isoformat()

        evaluation_entries.append({
            'workflow_id': workflow_id,
            'workflow_status': workflow_state or 'unknown',
            'has_evaluation': True,
            'overall_average': overall_average,
            'created_at': evaluated_at_iso,
            'evaluation_file': str(file_path),
        })

    return evaluation_entries


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_workflow_status():
    """Load workflow status from file."""
    global workflow_status
    try:
        if WORKFLOW_STATUS_FILE.exists():
            with open(WORKFLOW_STATUS_FILE, 'r') as f:
                loaded_data = json.load(f)
                # Serialize any Path objects that might exist in loaded data
                workflow_status = _serialize_path(loaded_data)
                logger.info(f"Loaded workflow status for {len(workflow_status)} workflows")
        else:
            workflow_status = {}
            logger.info("No existing workflow status file found, starting fresh")
    except Exception as e:
        logger.error(f"Error loading workflow status: {e}")
        workflow_status = {}

def save_workflow_status():
    """Save workflow status to file with path serialization."""
    try:
        # Serialize all data before saving
        serialized_status = _serialize_path(workflow_status)

        WORKFLOW_STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(WORKFLOW_STATUS_FILE, 'w') as f:
            json.dump(serialized_status, f, indent=2)
        logger.debug(f"Saved workflow status for {len(workflow_status)} workflows")
    except Exception as e:
        logger.error(f"Error saving workflow status: {e}")

def _reset_stuck_workflows():
    """Reset workflows that are stuck in processing states."""
    current_time = datetime.now()
    reset_count = 0
    
    for workflow_id, data in workflow_status.items():
        if data.get('status') in ['queued', 'running']:
            # Reset if no timestamp or if stuck for more than 10 minutes
            created_at = data.get('created_at')
            if not created_at:
                data.update({
                    'status': 'failed',
                    'progress': 'Workflow was stuck (no timestamp) and has been reset.',
                    'error': 'Workflow stuck - no timestamp',
                    'reset_at': current_time.isoformat()
                })
                reset_count += 1
            else:
                try:
                    created_time = datetime.fromisoformat(created_at.replace('Z', '+00:00'))
                    if (current_time - created_time).total_seconds() > 600:  # 10 minutes
                        data.update({
                            'status': 'failed',
                            'progress': 'Workflow was stuck for too long and has been reset.',
                            'error': 'Workflow stuck - timeout',
                            'reset_at': current_time.isoformat()
                        })
                        reset_count += 1
                except Exception:
                    data.update({
                        'status': 'failed',
                        'progress': 'Workflow was stuck (invalid timestamp) and has been reset.',
                        'error': 'Workflow stuck - invalid timestamp',
                        'reset_at': current_time.isoformat()
                    })
                    reset_count += 1
    
    if reset_count > 0:
        logger.info(f"Reset {reset_count} stuck workflows")

def _serialize_path(obj):
    """Convert Path objects and other non-serializable objects to JSON-serializable format."""
    if isinstance(obj, Path):
        return str(obj)
    elif isinstance(obj, list):
        return [_serialize_path(item) for item in obj]
    elif isinstance(obj, dict):
        return {key: _serialize_path(value) for key, value in obj.items()}
    elif hasattr(obj, 'dtype'):  # NumPy arrays
        return obj.tolist()
    elif hasattr(obj, 'item'):  # NumPy scalars (float32, int64, etc.)
        return obj.item()
    elif isinstance(obj, (np.floating, np.integer)):
        return float(obj)
    elif hasattr(obj, '__dict__'):
        # Handle custom objects with __dict__
        return _serialize_path(obj.__dict__)
    else:
        return obj

# Load workflow status from disk at startup
load_workflow_status()

def update_workflow_status(workflow_id: str, status: str, progress: str, error: str = None,
                          current_stage: str = None, current_step: int = None, total_steps: int = None,
                          progress_percent: float = None, **kwargs):
    """Enhanced function to update workflow status with detailed progress tracking."""
    if workflow_id not in workflow_status:
        workflow_status[workflow_id] = {}

    # Log pubmed_documents updates for debugging
    if 'pubmed_documents' in kwargs:
        pubmed_docs = kwargs['pubmed_documents']
        if pubmed_docs:
            if isinstance(pubmed_docs[0], dict):
                logger.info(f"📋 Setting pubmed_documents with processed objects (first title: {pubmed_docs[0].get('title', 'NO TITLE')})")
            else:
                logger.info(f"📋 Setting pubmed_documents with strings: {pubmed_docs}")
        else:
            logger.info(f"📋 Setting pubmed_documents to None/empty")
    else:
        # Check if we're potentially losing pubmed_documents
        current_pubmed = workflow_status[workflow_id].get('pubmed_documents') if workflow_id in workflow_status else None
        if current_pubmed:
            logger.warning(f"📋 Status update for {workflow_id} does not include pubmed_documents - current status has them!")
    
    # Serialize any Path objects in kwargs
    serialized_kwargs = _serialize_path(kwargs)
    
    # Update basic status
    workflow_status[workflow_id].update({
        'status': status,
        'progress': progress,
        'updated_at': datetime.now().isoformat(),
        'last_update': datetime.now().isoformat(),
        **serialized_kwargs
    })

    # Update detailed progress tracking
    if current_stage is not None:
        workflow_status[workflow_id]['current_stage'] = current_stage
    if current_step is not None:
        workflow_status[workflow_id]['current_step'] = current_step
    if total_steps is not None:
        workflow_status[workflow_id]['total_steps'] = total_steps
    if progress_percent is not None:
        workflow_status[workflow_id]['progress_percent'] = progress_percent

    if error:
        workflow_status[workflow_id]['error'] = error

    # Note: Workflow status is tracked in-memory for runtime progress.
    # Completed workflows are persisted in workflow_result.json files.

def run_workflow_simple_with_progress(workflow_id: str, file_paths: List[str],
                               chunking_methods: List[str], embedding_models: List[str],
                               selected_pubmed_docs: List[str] = None,
                               enable_pubmed: bool = False,
                               pubmed_query: str = None,
                               pubmed_count: int = 10,
                               pubmed_search_field: str = "Title/Abstract",
                               pubmed_date_range: str = None):
    """
    Run workflow with streamlined progress tracking.
    Note: Synthetic dataset generation is now ALWAYS enabled (required for fine-tuning).
    """
    start_time = datetime.now()

    try:
        # Initialize new progress manager
        from workflow_progress_manager import get_progress_manager, WorkflowStage
        progress_manager = get_progress_manager()

        logger.info(f"🔬 Starting workflow {workflow_id}")
        logger.info(f"   Chunking methods: {chunking_methods}")
        logger.info(f"   Embedding models: {embedding_models}")
        logger.info(f"   Generate synthetic dataset: ALWAYS ENABLED")

        # Workflow is already created in process_upload_workflow, just start it
        progress_manager.start_workflow(workflow_id)
        logger.info("✅ Workflow started in progress manager")

        # Initialize workflow instance
        workflow = SimpleModelComparisonWorkflow(
            output_dir=WORKFLOW_RESULTS_DIR,
            enable_vector_db=True
            # enable_synthetic_dataset is now ALWAYS True (removed parameter)
        )

        # Stage 1: Loading Models
        progress_manager.update_stage(workflow_id, WorkflowStage.LOADING_MODELS, 50, "Loading embedding models...")
        logger.info("📥 Loading models...")

        # Enhanced progress callback that provides detailed stage tracking
        def progress_callback(message: str, percent: float = None):
            """Enhanced progress callback with detailed stage mapping and progress calculation"""
            logger.info(f"Progress: {message}" + (f" ({percent:.1f}%)" if percent else ""))

            # Calculate total combinations for progress estimation
            total_combinations = len(chunking_methods) * len(embedding_models)
            
            # Map messages to appropriate stages with more granular progress
            if 'document' in message.lower() and 'process' in message.lower():
                progress_manager.update_stage(workflow_id, WorkflowStage.PROCESSING_DOCUMENTS, percent or 0, message)
            elif 'chunk' in message.lower():
                progress_manager.update_stage(workflow_id, WorkflowStage.CHUNKING, percent or 0, message)
            elif 'embedding' in message.lower() or 'generating' in message.lower():
                progress_manager.update_stage(workflow_id, WorkflowStage.GENERATING_EMBEDDINGS, percent or 0, message)
            elif 'stor' in message.lower() or 'saving' in message.lower():
                progress_manager.update_stage(workflow_id, WorkflowStage.STORING_VECTORS, percent or 0, message)
            elif 'final' in message.lower() or 'complet' in message.lower():
                progress_manager.update_stage(workflow_id, WorkflowStage.FINALIZING, percent or 0, message)
            elif 'loading' in message.lower() and 'model' in message.lower():
                progress_manager.update_stage(workflow_id, WorkflowStage.LOADING_MODELS, percent or 0, message)
            elif 'combination' in message.lower():
                # Handle combination-specific progress updates
                # Extract combination numbers from message if possible
                import re
                combination_match = re.search(r'combination (\d+)/(\d+)', message.lower())
                if combination_match:
                    current_combo = int(combination_match.group(1))
                    total_combo = int(combination_match.group(2))
                    # Calculate stage progress based on combination progress
                    stage_percent = int((current_combo / total_combo) * 100)
                    progress_manager.update_stage(
                        workflow_id, WorkflowStage.GENERATING_EMBEDDINGS,
                        stage_percent, message
                    )
                else:
                    progress_manager.update_stage(workflow_id, WorkflowStage.GENERATING_EMBEDDINGS, percent or 0, message)
            else:
                # For any other progress updates, update the current progress
                progress_manager.update_progress(
                    workflow_id=workflow_id,
                    progress_percent=int(percent) if percent else 50,
                    message=message
                )

        # Stage 2: Processing Documents
        progress_manager.update_stage(workflow_id, WorkflowStage.PROCESSING_DOCUMENTS, 0, "Processing uploaded documents...")

        # Process selected PubMed documents if any
        pubmed_documents = None
        if selected_pubmed_docs:
            logger.info(f"Processing {len(selected_pubmed_docs)} selected PubMed documents...")
            pubmed_documents = workflow._process_selected_pubmed_documents(selected_pubmed_docs)
            logger.info(f"✅ Processed {len(pubmed_documents)} PubMed documents")
            progress_manager.update_stage(workflow_id, WorkflowStage.PROCESSING_DOCUMENTS, 100,
                                        f"Processed {len(pubmed_documents)} PubMed documents")

        # Stage 3: Main Workflow Execution
        progress_manager.update_stage(workflow_id, WorkflowStage.CHUNKING, 0, "Starting chunking and embedding...")

        workflow_pubmed_supplement = enable_pubmed and not selected_pubmed_docs

        # Calculate total combinations for better progress tracking
        total_combinations = len(chunking_methods) * len(embedding_models)
        logger.info(f"📊 Total combinations to process: {total_combinations}")

        results = workflow.run_workflow_with_combinations(
            file_paths,
            selected_chunking_methods=chunking_methods,
            selected_embedding_models=embedding_models,
            pubmed_supplement=workflow_pubmed_supplement,
            pubmed_query=pubmed_query,
            pubmed_count=pubmed_count,
            pubmed_date_range=pubmed_date_range,
            pubmed_search_field=pubmed_search_field,
            # generate_synthetic_dataset parameter removed - now ALWAYS True
            progress_callback=progress_callback,
            pubmed_documents=pubmed_documents
        )

        # Stage 4: Finalizing
        progress_manager.update_stage(workflow_id, WorkflowStage.FINALIZING, 50, "Finalizing results...")

        # Calculate duration
        duration = (datetime.now() - start_time).total_seconds()

        # Complete workflow with correct parameter order
        progress_manager.complete_workflow(
            workflow_id,
            message="Workflow completed successfully",
            duration=duration
        )

        # Also update legacy status system for backward compatibility
        update_workflow_status(
            workflow_id, 'completed', 'Workflow completed successfully',
            current_stage='Completed',
            progress_percent=100,
            duration=duration,
            completed_at=datetime.now().isoformat(),
            results=results
        )

        logger.info(f"✅ Workflow {workflow_id} completed in {duration:.2f}s")
        return results

    except Exception as e:
        logger.exception(f"❌ Workflow {workflow_id} failed: {e}")
        progress_manager.fail_workflow(workflow_id, error=str(e), message="Workflow execution failed")
        # Also update legacy status system
        update_workflow_status(
            workflow_id, 'failed', f'Workflow failed: {str(e)}',
            current_stage='Failed',
            error=str(e)
        )
        raise

def run_workflow_simple(workflow_id: str, file_paths: List[str],
                       selected_chunking_methods: List[str],
                       selected_embedding_models: List[str],
                       generate_synthetic_dataset: bool = False):
    """Enhanced workflow execution with detailed progress tracking and automatic 3D visualization generation."""
    start_time = datetime.now()

    # Import progress manager for status tracking
    from workflow_progress_manager import get_progress_manager
    progress_manager = get_progress_manager()

    try:
        logger.info(f"=== WORKFLOW {workflow_id} STARTED ===")
        logger.info(f"Files: {[Path(f).name for f in file_paths]}")
        logger.info(f"Chunking methods: {selected_chunking_methods}")
        logger.info(f"Embedding models: {selected_embedding_models}")
        logger.info(f"Generate synthetic dataset: {generate_synthetic_dataset}")
        
        # Log workflow start
        logger.info(f"Workflow {workflow_id} started at {start_time.isoformat()}")
        
        # Initialize workflow with synthetic dataset flag
        init_start = datetime.now()
        logger.info("Initializing workflow...")
        openai_api_key = os.getenv("OPENAI_API_KEY") if generate_synthetic_dataset else None
        workflow = SimpleModelComparisonWorkflow(
            output_dir=WORKFLOW_RESULTS_DIR,
            enable_vector_db=True,
            enable_synthetic_dataset=generate_synthetic_dataset
        )
        init_time = (datetime.now() - init_start).total_seconds()
        logger.info(f"✅ Workflow initialization completed in {init_time:.2f}s")
        
        # Log workflow progress
        logger.info("Processing documents and generating embeddings...")
        
        # Run the complete workflow with combinations
        workflow_start = datetime.now()
        logger.info("Starting main workflow execution...")
        results = workflow.run_workflow_with_combinations(
            uploaded_files=file_paths,
            selected_chunking_methods=selected_chunking_methods,
            selected_embedding_models=selected_embedding_models,
            pubmed_supplement=False,  # Not handling PubMed in this simple version
            generate_synthetic_dataset=generate_synthetic_dataset,  # Pass the parameter
            workflow_id=workflow_id  # Use the same workflow_id for consistent results
        )
        workflow_time = (datetime.now() - workflow_start).total_seconds()
        logger.info(f"✅ Main workflow execution completed in {workflow_time:.2f}s")
        
        # Register documents in management system
        doc_reg_start = datetime.now()
        try:
            logger.info("Registering documents in management system...")
            # Process documents to get them in the right format for registration
            documents = workflow._process_uploaded_documents(file_paths)
            doc_registration = workflow.register_documents_in_management_system(workflow_id, documents)
            if doc_registration['status'] == 'success':
                logger.info(f"✅ Registered {doc_registration['documents_registered']} documents")
            else:
                logger.warning(f"Document registration failed: {doc_registration.get('error', 'Unknown error')}")
        except Exception as e:
            logger.warning(f"Error registering documents: {e}")
        doc_reg_time = (datetime.now() - doc_reg_start).total_seconds()
        logger.info(f"✅ Document registration completed in {doc_reg_time:.2f}s")
        
        # Generate 3D visualizations
        viz_start = datetime.now()
        try:
            logger.info("Generating 3D visualizations...")
            from unified_visualizer import UnifiedEmbeddingVisualizer
            visualizer = UnifiedEmbeddingVisualizer()
            visualization_results, index_path = visualizer.generate_all_visualizations()
            results['visualization_results'] = visualization_results
            logger.info("✅ 3D visualizations generated successfully")
        except Exception as e:
            logger.error(f"Error generating visualizations: {e}")
            results['visualization_results'] = {'error': str(e)}
        viz_time = (datetime.now() - viz_start).total_seconds()
        logger.info(f"✅ Visualization generation completed in {viz_time:.2f}s")
        
        # Calculate total duration
        duration_seconds = (datetime.now() - start_time).total_seconds()
        
        # Log detailed timing breakdown
        logger.info(f"=== WORKFLOW {workflow_id} COMPLETED ===")
        logger.info(f"📊 TIMING BREAKDOWN:")
        logger.info(f"   Initialization: {init_time:.2f}s")
        logger.info(f"   Main workflow: {workflow_time:.2f}s")
        logger.info(f"   Document registration: {doc_reg_time:.2f}s")
        logger.info(f"   Visualization: {viz_time:.2f}s")
        logger.info(f"   TOTAL: {duration_seconds:.2f}s")
        logger.info(f"📈 RESULTS:")
        logger.info(f"   Chunks created: {results.get('total_chunks_created', 0)}")
        logger.info(f"   Embeddings created: {results.get('total_embeddings_created', 0)}")
        logger.info(f"   Combinations processed: {results.get('total_combinations', 0)}")
        
        # Add timing info to results
        results['timing'] = {
            'initialization': init_time,
            'main_workflow': workflow_time,
            'document_registration': doc_reg_time,
            'visualization': viz_time,
            'total': duration_seconds
        }

        # Mark workflow as completed in progress manager
        logger.info(f"Updating workflow {workflow_id} status to completed...")

        # Update new progress manager
        progress_manager.complete_workflow(
            workflow_id,
            message="Workflow completed successfully",
            duration=duration_seconds
        )

        # Update legacy status system for backward compatibility
        update_workflow_status(
            workflow_id, 'completed', 'Workflow completed successfully',
            current_stage='Completed',
            progress_percent=100,
            duration=duration_seconds,
            completed_at=datetime.now().isoformat(),
            results=results
        )

        logger.info(f"✅ Workflow {workflow_id} status updated to completed")
        logger.info(f"Workflow {workflow_id} completed successfully in {duration_seconds:.2f}s")
        return results
        
    except Exception as e:
        # Handle failure
        duration = (datetime.now() - start_time).total_seconds()
        error_msg = str(e)

        logger.error(f"Workflow {workflow_id} failed after {duration:.2f}s: {error_msg}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")

        # Mark workflow as failed in progress manager
        logger.info(f"Updating workflow {workflow_id} status to failed...")

        # Update new progress manager
        progress_manager.fail_workflow(
            workflow_id,
            error=error_msg,
            message=f"Workflow failed: {error_msg}"
        )

        # Update legacy status system for backward compatibility
        update_workflow_status(
            workflow_id, 'failed', f'Workflow failed: {error_msg}',
            current_stage='Failed',
            error=error_msg,
            duration=duration,
            completed_at=datetime.now().isoformat()
        )

        logger.info(f"❌ Workflow {workflow_id} status updated to failed")

        return {
            'workflow_id': workflow_id,
            'status': 'failed',
            'error': error_msg,
            'duration': duration,
            'failed_at': datetime.now().isoformat()
        }

# Load initial workflow status
load_workflow_status()





# Register blueprints
app.register_blueprint(evaluation_bp)
app.register_blueprint(scientist_bp)
app.register_blueprint(document_compat_bp)
app.register_blueprint(enhanced_document_bp)
app.register_blueprint(fine_tuning_bp)
app.register_blueprint(vector_indexing_bp)

# Register orphan cleanup API
if orphan_cleanup_bp:
    app.register_blueprint(orphan_cleanup_bp)
    logger.info("Orphan cleanup API registered")

@app.route('/scientist-interface')
def scientist_interface():
    """Scientist interface - advanced document processing with full control."""
    return render_template('scientist_interface.html')


@app.route('/evaluation')
def evaluation_page():
    """Redirect to vector indexing evaluation page."""
    return vector_indexing_evaluation_page()


@app.route('/evaluation/status')
def evaluation_status_overview():
    """Provide recent evaluation summaries for the dashboard view."""
    try:
        evaluations = _collect_recent_evaluations(limit=10)
        return jsonify({
            "status": "success",
            "evaluation_status": evaluations
        })
    except Exception as exc:
        logger.exception("Error loading evaluation status overview")
        return jsonify({
            "status": "error",
            "message": str(exc)
        }), 500

@app.route('/enhanced-document-management')
def enhanced_document_management():
    """Enhanced document management interface."""
    return render_template('enhanced_document_management.html')


@app.route('/clinician-interface')
def clinician_interface():
    """Clinician interface - simplified document processing."""
    return render_template('clinician_interface.html')

@app.route('/model-comparison')
def model_comparison_home():
    """Model comparison home page."""
    try:
        # Try to import the engines
        try:
            from core.chunking import ChunkingEngine
            from core.embedding import EmbeddingEngine
            
            chunking_engine = ChunkingEngine()
            embedding_engine = EmbeddingEngine()
            
            chunking_methods = chunking_engine.METHODS
            embedding_models = embedding_engine.MODELS
            
        except ImportError as import_error:
            logger.warning(f"Could not import core engines: {import_error}")
            # Provide fallback methods and models
            chunking_methods = {
                'recursive': {
                    'name': 'Recursive Text Splitting',
                    'chunk_size': 512,
                    'chunk_overlap': 100
                },
                'semantic': {
                    'name': 'Semantic Chunking',
                    'chunk_size': 512,
                    'chunk_overlap': 100
                }
            }
            embedding_models = {
                'gte-large': {
                    'name': 'GTE Large',
                    'dimension': 1024,
                    'type': 'Sentence Transformer'
                },
                'bge-large': {
                    'name': 'BGE Large',
                    'dimension': 1024,
                    'type': 'Sentence Transformer'
                }
            }
        
        return render_template('model_comparison.html',
                             chunking_methods=chunking_methods,
                             embedding_models=embedding_models)
    except Exception as e:
        logger.error(f"Error loading model comparison: {e}")
        # Provide minimal fallback
        fallback_chunking = {
            'recursive': {'name': 'Recursive Text Splitting', 'chunk_size': 512, 'chunk_overlap': 100}
        }
        fallback_embedding = {
            'gte-large': {'name': 'GTE Large', 'dimension': 1024, 'type': 'Sentence Transformer'}
        }
        return render_template('model_comparison.html',
                             chunking_methods=fallback_chunking,
                             embedding_models=fallback_embedding,
                             error=str(e))

def process_upload_workflow(files, selected_chunking_methods, selected_embedding_models,
                           selected_pubmed_docs, enable_pubmed, pubmed_query, pubmed_count,
                           pubmed_search_field, pubmed_date_range,
                           language='en', is_clinician_mode=False):
    """
    Common workflow processing logic for both clinician and scientist modes.
    Note: Synthetic dataset generation is now ALWAYS enabled (required for fine-tuning).
    """
    try:
        logger.info(f"Processing workflow with language: {language}")
        # Save uploaded files
        file_paths = []
        for i, file in enumerate(files):
            logger.info(f"Processing file {i}: {file.filename}")
            if file and file.filename and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                if not filename:
                    logger.warning("Skipping file with empty secure filename")
                    continue
                file_path = UPLOAD_DIR / filename
                if file_path.exists():
                    base_name = Path(filename)
                    counter = 1
                    while True:
                        candidate = UPLOAD_DIR / f"{base_name.stem}_{counter}{base_name.suffix}"
                        if not candidate.exists():
                            file_path = candidate
                            break
                        counter += 1
                try:
                    file.save(file_path)
                    file_paths.append(str(file_path))
                    logger.info(f"Saved file: {file_path}")
                except Exception as save_error:
                    logger.error(f"Error saving file {filename}: {save_error}")
            else:
                logger.warning(f"Skipping invalid file: {file.filename}")
        
        if not file_paths:
            error_msg = 'No valid files uploaded.'
            logger.warning(error_msg)
            return jsonify({'success': False, 'error': error_msg}), 400
        
        # Generate workflow ID
        workflow_id = str(uuid.uuid4())
        logger.info(f"Generated workflow ID: {workflow_id}")
        
        # Initialize workflow status and start workflow immediately
        try:
            logger.info("Initializing workflow status...")
            # Process PubMed documents to get full document objects for storage
            processed_pubmed_docs = None
            if selected_pubmed_docs:
                try:
                    workflow = SimpleModelComparisonWorkflow(
                        output_dir=WORKFLOW_RESULTS_DIR,
                        enable_vector_db=True
                        # enable_synthetic_dataset is now ALWAYS True (removed parameter)
                    )
                    processed_pubmed_docs = workflow._process_selected_pubmed_documents(selected_pubmed_docs)
                    logger.info(f"📋 Processed {len(processed_pubmed_docs)} PubMed documents for status storage")
                except Exception as e:
                    logger.warning(f"Could not process PubMed documents for status storage: {e}")
                    processed_pubmed_docs = selected_pubmed_docs  # Fallback to PMIDs

            # Initialize in new progress manager FIRST (before thread starts)
            from workflow_progress_manager import get_progress_manager
            progress_manager = get_progress_manager()
            progress_manager.create_workflow(
                workflow_id=workflow_id,
                chunking_methods=selected_chunking_methods,
                embedding_models=selected_embedding_models,
                uploaded_files=file_paths,
                pubmed_documents=processed_pubmed_docs
            )
            logger.info("✅ Workflow created in progress manager")

            # Also update old system for backward compatibility
            update_workflow_status(workflow_id, 'queued', 'Workflow queued...',
                                 uploaded_files=file_paths,
                                 selected_chunking_methods=selected_chunking_methods,
                                 selected_embedding_models=selected_embedding_models,
                                 created_at=datetime.now().isoformat(),
                                 pubmed_documents=processed_pubmed_docs)
            logger.info("✅ Workflow status initialized successfully")

            # Execute workflow in background thread for real-time status updates
            def run_workflow_background():
                try:
                    logger.info(f"🚀 Background thread started for workflow {workflow_id}")
                    run_workflow_simple_with_progress(
                        workflow_id,
                        file_paths,
                        selected_chunking_methods,
                        selected_embedding_models,
                        selected_pubmed_docs,
                        enable_pubmed,
                        pubmed_query,
                        pubmed_count,
                        pubmed_search_field,
                        pubmed_date_range
                    )
                    logger.info(f"✅ Workflow {workflow_id} completed in background thread")
                except Exception as exc:
                    logger.error(f"❌ Error in background workflow {workflow_id}: {exc}")
                    import traceback
                    logger.error(traceback.format_exc())
                    # Mark workflow as failed
                    progress_manager.fail_workflow(workflow_id, str(exc), "Workflow execution failed")
                    update_workflow_status(workflow_id, 'failed', f'Workflow failed: {str(exc)}',
                                         error=str(exc))

            # Start background thread
            workflow_thread = threading.Thread(
                target=run_workflow_background,
                name=f"Workflow-{workflow_id[:8]}",
                daemon=True
            )
            workflow_thread.start()
            logger.info(f"🧵 Background thread started for workflow {workflow_id}")
            
        except Exception as status_error:
            logger.error(f"Error initializing workflow status: {status_error}")
            raise
        
        # Return success response
        logger.info(f"=== WORKFLOW STARTED SUCCESSFULLY ===")
        logger.info(f"Workflow ID: {workflow_id}")
        
        if is_clinician_mode:
            return jsonify({
                'success': True,
                'workflow_id': workflow_id,
                'message': f'Clinician workflow started! ID: {workflow_id[:8]}...'
            })
        else:
            return jsonify({
                'success': True,
                'workflow_id': workflow_id,
                'redirect_url': url_for('workflow_status_page', workflow_id=workflow_id),
                'message': f'Workflow started! ID: {workflow_id[:8]}...'
            })
        
    except Exception as e:
        error_msg = str(e)
        logger.error(f"=== WORKFLOW PROCESSING ERROR ===")
        logger.error(f"Error in workflow processing: {error_msg}")
        logger.error(f"Exception type: {type(e)}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        
        return jsonify({'success': False, 'error': error_msg}), 500

@app.route('/clinician-upload', methods=['POST', 'OPTIONS'])
def clinician_upload():
    """Handle clinician file upload with fixed parameters."""
    if request.method == 'OPTIONS':
        response = make_response()
        response.headers.add("Access-Control-Allow-Origin", "*")
        response.headers.add('Access-Control-Allow-Headers', "*")
        response.headers.add('Access-Control-Allow-Methods', "*")
        return response
        
    try:
        logger.info("=== CLINICIAN UPLOAD REQUEST RECEIVED ===")
        logger.info(f"Request method: {request.method}")
        logger.info(f"Request content type: {request.content_type}")
        logger.info(f"Request files keys: {list(request.files.keys())}")
        logger.info(f"Request form keys: {list(request.form.keys())}")
        
        # Check if request has file part
        if 'files' not in request.files:
            logger.error("No 'files' key in request.files")
            logger.error(f"Available keys: {list(request.files.keys())}")
            return jsonify({'success': False, 'error': 'No file part in request'}), 400
        
        # Validate files
        files = request.files.getlist('files')
        logger.info(f"Number of files received: {len(files)}")
        for i, file in enumerate(files):
            if file and file.filename:
                logger.info(f"File {i}: {file.filename}, type: {file.content_type}, size: {file.content_length}")
            else:
                logger.warning(f"File {i}: None or no filename")
        
        if not files or not files[0].filename:
            logger.error("No valid files found")
            return jsonify({'success': False, 'error': 'No files selected.'}), 400
        
        # Clinician mode uses fixed parameters
        selected_chunking_methods = ['recursive']
        selected_embedding_models = ['gte-large']
        selected_pubmed_docs = request.form.getlist('selected_pubmed_docs')
        
        # Get PubMed supplementation options
        enable_pubmed = len(selected_pubmed_docs) > 0
        pubmed_query = request.form.get('pubmed_query', '').strip()
        pubmed_count = int(request.form.get('pubmed_count', 10))
        pubmed_search_field = request.form.get('pubmed_search_field', 'Title/Abstract')
        pubmed_date_range = request.form.get('pubmed_date_range', '').strip()
        
        logger.info(f"Clinician mode - Fixed chunking: {selected_chunking_methods}")
        logger.info(f"Clinician mode - Fixed embedding: {selected_embedding_models}")
        logger.info(f"Selected PubMed documents: {selected_pubmed_docs}")
        
        # Process the upload using the common workflow logic
        return process_upload_workflow(
            files, selected_chunking_methods, selected_embedding_models,
            selected_pubmed_docs, enable_pubmed, pubmed_query, pubmed_count,
            pubmed_search_field, pubmed_date_range, 'en', True  # Default to English for clinician mode
        )
        
    except Exception as e:
        logger.error(f"Clinician upload error: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/scientist-upload', methods=['POST', 'OPTIONS'])
def scientist_upload():
    """Handle scientist file upload with user-selected parameters."""
    if request.method == 'OPTIONS':
        response = make_response()
        response.headers.add("Access-Control-Allow-Origin", "*")
        response.headers.add('Access-Control-Allow-Headers', "*")
        response.headers.add('Access-Control-Allow-Methods', "*")
        return response
        
    try:
        logger.info("=== SCIENTIST UPLOAD REQUEST RECEIVED ===")
        logger.info(f"Request method: {request.method}")
        logger.info(f"Request content type: {request.content_type}")
        logger.info(f"Request files keys: {list(request.files.keys())}")
        logger.info(f"Request form keys: {list(request.form.keys())}")
        
        # Check if request has file part
        if 'files' not in request.files:
            logger.error("No 'files' key in request.files")
            logger.error(f"Available keys: {list(request.files.keys())}")
            return jsonify({'success': False, 'error': 'No file part in request'}), 400
        
        # Validate files
        files = request.files.getlist('files')
        logger.info(f"Number of files received: {len(files)}")
        for i, file in enumerate(files):
            if file and file.filename:
                logger.info(f"File {i}: {file.filename}, type: {file.content_type}, size: {file.content_length}")
            else:
                logger.warning(f"File {i}: None or no filename")
        
        if not files or not files[0].filename:
            logger.error("No valid files found")
            return jsonify({'success': False, 'error': 'No files selected.'}), 400
        
        # Get scientist-selected parameters
        selected_chunking_methods = request.form.getlist('chunking_methods')
        selected_embedding_models = request.form.getlist('embedding_models')
        language = request.form.get('language', '')
        
        # Handle selected PubMed documents (can be JSON string or list)
        selected_pubmed_docs_raw = request.form.get('selected_pubmed_docs', '[]')
        try:
            if isinstance(selected_pubmed_docs_raw, str):
                selected_pubmed_docs = json.loads(selected_pubmed_docs_raw)
            else:
                selected_pubmed_docs = selected_pubmed_docs_raw
        except (json.JSONDecodeError, TypeError):
            selected_pubmed_docs = []
        
        # Validate that at least one method and model are selected
        if not selected_chunking_methods:
            return jsonify({'success': False, 'error': 'Please select at least one chunking method.'}), 400
        
        if not selected_embedding_models:
            return jsonify({'success': False, 'error': 'Please select at least one embedding model.'}), 400
            
        if not language or language not in ['de', 'en']:
            return jsonify({'success': False, 'error': 'Please select a valid language (German or English).'}), 400
        
        # Get PubMed supplementation options
        enable_pubmed = len(selected_pubmed_docs) > 0
        pubmed_query = request.form.get('pubmed_query', '').strip()
        pubmed_count = int(request.form.get('pubmed_count', 10))
        pubmed_search_field = request.form.get('pubmed_search_field', 'Title/Abstract')
        pubmed_date_range = request.form.get('pubmed_date_range', '').strip()
        
        logger.info(f"Scientist mode - Selected chunking: {selected_chunking_methods}")
        logger.info(f"Scientist mode - Selected embedding: {selected_embedding_models}")
        logger.info(f"Selected PubMed documents: {selected_pubmed_docs}")
        
        # Process the upload using the common workflow logic
        return process_upload_workflow(
            files, selected_chunking_methods, selected_embedding_models,
            selected_pubmed_docs, enable_pubmed, pubmed_query, pubmed_count,
            pubmed_search_field, pubmed_date_range, language, False
        )
        
    except Exception as e:
        logger.error(f"Scientist upload error: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/scientist-workflows')
def scientist_workflows():
    """List of scientist workflows."""
    try:
        # Get list of scientist workflows
        workflow_files = list(WORKFLOW_RESULTS_DIR.glob('*_status.json'))
        scientist_workflows = []
        
        for workflow_file in workflow_files:
            try:
                with open(workflow_file, 'r') as f:
                    workflow_data = json.load(f)
                    # Check if it's a scientist workflow (has multiple methods/models or custom parameters)
                    chunking_methods = workflow_data.get('selected_chunking_methods', [])
                    embedding_models = workflow_data.get('selected_embedding_models', [])
                    
                    # Scientist workflows have multiple methods/models or custom parameters
                    is_scientist_workflow = (
                        len(chunking_methods) > 1 or 
                        len(embedding_models) > 1 or
                        (chunking_methods != ['recursive'] and embedding_models != ['gte-large'])
                    )
                    
                    if is_scientist_workflow:
                        scientist_workflows.append({
                            'workflow_id': workflow_data.get('workflow_id', 'unknown'),
                            'status': workflow_data.get('status', 'unknown'),
                            'created_at': workflow_data.get('created_at', 'unknown'),
                            'selected_chunking_methods': chunking_methods,
                            'selected_embedding_models': embedding_models,
                            'num_documents': len(workflow_data.get('documents', [])),
                            'num_pubmed_docs': len(workflow_data.get('pubmed_documents', []))
                        })
            except Exception as e:
                logger.warning(f"Error reading workflow file {workflow_file}: {e}")
                continue
        
        # Sort by creation date (newest first)
        scientist_workflows.sort(key=lambda x: x.get('created_at', ''), reverse=True)
        
        return render_template('scientist_workflows.html', 
                             workflows=scientist_workflows)
    except Exception as e:
        logger.error(f"Error loading scientist workflows: {e}")
        return render_template('error.html', error=str(e))

@app.route('/clinician-workflow-status/<workflow_id>')
def clinician_workflow_status(workflow_id):
    """Clinician workflow status page - redirects to unified status page."""
    # Redirect to unified workflow status page
    return redirect(url_for('workflow_status_page', workflow_id=workflow_id))

@app.route('/scientist-workflow-status/<workflow_id>')
def scientist_workflow_status(workflow_id):
    """Scientist workflow status page - redirects to unified status page."""
    # Redirect to unified workflow status page
    return redirect(url_for('workflow_status_page', workflow_id=workflow_id))

@app.route('/api/clinician/workflow/<workflow_id>/status-page')
def api_clinician_workflow_status_page(workflow_id):
    """API route for clinician workflow status page - redirects to unified status page."""
    # Redirect to unified workflow status page
    return redirect(url_for('workflow_status_page', workflow_id=workflow_id))

@app.route('/scientist-workflow-results/<workflow_id>')
def scientist_workflow_results(workflow_id):
    """Scientist workflow results page - redirects to unified results page."""
    return redirect(url_for('workflow_results_page', workflow_id=workflow_id))

@app.route('/clinician-workflow-results/<workflow_id>')
def clinician_workflow_results(workflow_id):
    """Clinician workflow results page - redirects to unified results page."""
    return redirect(url_for('workflow_results_page', workflow_id=workflow_id))

@app.route('/clinician-workflows')
def clinician_workflows():
    """List of clinician workflows."""
    try:
        # Get list of clinician workflows
        workflow_files = list(WORKFLOW_RESULTS_DIR.glob('*_status.json'))
        clinician_workflows = []
        
        for workflow_file in workflow_files:
            try:
                with open(workflow_file, 'r') as f:
                    workflow_data = json.load(f)
                    # Check if it's a clinician workflow (has fixed parameters)
                    if (workflow_data.get('selected_chunking_methods') == ['recursive'] and 
                        workflow_data.get('selected_embedding_models') == ['gte-large']):
                        clinician_workflows.append(workflow_data)
            except Exception as e:
                logger.warning(f"Could not read workflow file {workflow_file}: {e}")
        
        # Sort by creation date
        clinician_workflows.sort(key=lambda x: x.get('created_at', ''), reverse=True)
        
        return render_template('clinician_workflows.html', workflows=clinician_workflows)
    except Exception as e:
        logger.error(f"Error loading clinician workflows: {e}")
        return render_template('error.html', error=str(e))

@app.route('/api/workflow-status/<workflow_id>')
def api_workflow_status(workflow_id):
    """API endpoint to get workflow status."""
    try:
        status_file = WORKFLOW_RESULTS_DIR / f'{workflow_id}_status.json'
        if status_file.exists():
            with open(status_file, 'r') as f:
                workflow_status = json.load(f)
            return jsonify(workflow_status)
        else:
            return jsonify({'error': 'Workflow not found'}), 404
    except Exception as e:
        logger.error(f"Error getting workflow status: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/pubmed/search', methods=['POST'])
def api_pubmed_search():
    """API endpoint for PubMed search."""
    try:
        data = request.get_json()
        query = data.get('query', '').strip()
        count = data.get('count', 10)
        search_field = data.get('search_field', 'Title/Abstract')
        date_range = data.get('date_range', '').strip()
        
        if not query:
            return jsonify({'error': 'Query is required'}), 400
        
        # Use the existing PubMed retriever
        try:
            from improved_pubmed_retriever import ImprovedPubMedRetriever, SearchField
            
            retriever = ImprovedPubMedRetriever()
            
            # Map search field to enum
            field_mapping = {
                'TITLE': SearchField.TITLE,
                'ABSTRACT': SearchField.ABSTRACT,
                'TITLE_ABSTRACT': SearchField.TITLE_ABSTRACT,
                'ALL_FIELDS': SearchField.ALL_FIELDS,
                'AUTHOR': SearchField.AUTHOR,
                'JOURNAL': SearchField.JOURNAL,
                'MESH_TERMS': SearchField.MESH_TERMS,
                # Legacy support
                'Title': SearchField.TITLE,
                'Abstract': SearchField.ABSTRACT,
                'Title/Abstract': SearchField.TITLE_ABSTRACT
            }
            search_field_enum = field_mapping.get(search_field, SearchField.TITLE_ABSTRACT)
            
            # Perform search
            results = retriever.search_pubmed(
                query=query,
                max_results=count,
                search_field=search_field_enum,
                date_range=date_range if date_range else None
            )
            
            return jsonify({
                'success': True,
                'results': results,
                'query': query,
                'count': len(results)
            })
            
        except ImportError:
            # Fallback if PubMed retriever is not available
            logger.warning("PubMed retriever not available, using mock results")
            mock_results = [
                {
                    'title': f'Mock PubMed Result for: {query}',
                    'authors': ['Author 1', 'Author 2'],
                    'publication_date': '2024',
                    'pmid': f'mock_{i}',
                    'abstract': f'This is a mock abstract for the query: {query}'
                }
                for i in range(min(count, 5))
            ]
            return jsonify({
                'success': True,
                'results': mock_results,
                'query': query,
                'count': len(mock_results)
            })
            
    except Exception as e:
        logger.error(f"PubMed search error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/upload_files', methods=['POST', 'OPTIONS'])
def upload_files():
    """Handle file upload and start workflow."""
    if request.method == 'OPTIONS':
        # Handle preflight request
        response = make_response()
        response.headers.add("Access-Control-Allow-Origin", "*")
        response.headers.add('Access-Control-Allow-Headers', "*")
        response.headers.add('Access-Control-Allow-Methods', "*")
        return response
        
    try:
        # Debug logging
        logger.info("=== UPLOAD REQUEST RECEIVED ===")
        logger.info(f"Method: {request.method}")
        logger.info(f"Content-Type: {request.content_type}")
        logger.info(f"Headers: {dict(request.headers)}")
        logger.info(f"Files keys: {list(request.files.keys())}")
        logger.info(f"Form keys: {list(request.form.keys())}")
        
        # Check if request has file part
        if 'files' not in request.files:
            error_msg = 'No file part in request'
            logger.error(error_msg)
            if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
                return jsonify({'success': False, 'error': error_msg}), 400
            flash(error_msg, 'error')
            return redirect(url_for('model_comparison_home'))
        
        # Validate files
        files = request.files.getlist('files')
        logger.info(f"Number of files: {len(files)}")
        
        if not files or not files[0].filename:
            error_msg = 'No files selected.'
            logger.warning(error_msg)
            if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
                return jsonify({'success': False, 'error': error_msg}), 400
            flash(error_msg, 'error')
            return redirect(url_for('model_comparison_home'))
        
        # Validate selections
        selected_chunking_methods = request.form.getlist('chunking_methods')
        selected_embedding_models = request.form.getlist('embedding_models')
        selected_pubmed_docs = request.form.getlist('selected_pubmed_docs')
        
        # Check for PubMed supplementation options
        enable_pubmed = request.form.get('enable_pubmed') == 'on'
        pubmed_query = request.form.get('pubmed_query', '').strip()
        pubmed_count = int(request.form.get('pubmed_count', 10))
        pubmed_search_field = request.form.get('pubmed_search_field', 'Title/Abstract')
        pubmed_date_range = request.form.get('pubmed_date_range', '').strip()
        

        
        logger.info(f"Selected chunking methods: {selected_chunking_methods}")
        logger.info(f"Selected embedding models: {selected_embedding_models}")
        logger.info(f"Selected PubMed documents: {selected_pubmed_docs}")
        logger.info(f"PubMed supplementation enabled: {enable_pubmed}")
        logger.info(f"PubMed query: {pubmed_query}")
        logger.info(f"PubMed count: {pubmed_count}")
        logger.info(f"PubMed search field: {pubmed_search_field}")
        logger.info(f"PubMed date range: {pubmed_date_range}")

        # Synthetic dataset generation is now ALWAYS enabled (required for fine-tuning)
        logger.info("🧪 Synthetic dataset generation: ALWAYS ENABLED (required for fine-tuning)")

        # Validate OpenAI API key since synthetic dataset is always generated
        openai_api_key = os.getenv("OPENAI_API_KEY")
        if not openai_api_key or openai_api_key == 'REPLACE_WITH_VALID_OPENAI_API_KEY':
            error_msg = 'Workflow requires a valid OpenAI API key in the .env file for synthetic dataset generation.'
            logger.warning(error_msg)
            if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
                return jsonify({'success': False, 'error': error_msg}), 400
            flash(error_msg, 'error')
            return redirect(url_for('model_comparison_home'))
        
        if not selected_chunking_methods:
            error_msg = 'Please select at least one chunking method.'
            logger.warning(error_msg)
            if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
                return jsonify({'success': False, 'error': error_msg}), 400
            flash(error_msg, 'error')
            return redirect(url_for('model_comparison_home'))
        
        if not selected_embedding_models:
            error_msg = 'Please select at least one embedding model.'
            logger.warning(error_msg)
            if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
                return jsonify({'success': False, 'error': error_msg}), 400
            flash(error_msg, 'error')
            return redirect(url_for('model_comparison_home'))
        
        # Use the common workflow processing function
        return process_upload_workflow(
            files, selected_chunking_methods, selected_embedding_models,
            selected_pubmed_docs, enable_pubmed, pubmed_query, pubmed_count,
            pubmed_search_field, pubmed_date_range, 'en', False  # Default to English, removed generate_synthetic_dataset - now always True
        )
        
    except Exception as e:
        error_msg = str(e)
        logger.error(f"=== UPLOAD ERROR ===")
        logger.error(f"Error in upload: {error_msg}")
        logger.error(f"Exception type: {type(e)}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        
        if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
            return jsonify({
                'success': False,
                'error': error_msg
            }), 500
        flash(f'Error: {error_msg}', 'error')
        return redirect(url_for('model_comparison_home'))

@app.route('/start_workflow', methods=['POST'])
def start_workflow():
    """Handle workflow start - redirects to upload_files for now."""
    return upload_files()

@app.route('/api/start_workflow', methods=['POST'])
def api_start_workflow():
    """API endpoint for starting workflow - always returns JSON."""
    try:
        # Validate files
        files = request.files.getlist('files')
        if not files or not files[0].filename:
            return jsonify({'success': False, 'error': 'No files selected.'}), 400
        
        # Validate selections
        selected_chunking_methods = request.form.getlist('chunking_methods')
        selected_embedding_models = request.form.getlist('embedding_models')
        
        if not selected_chunking_methods:
            return jsonify({'success': False, 'error': 'Please select at least one chunking method.'}), 400
        
        if not selected_embedding_models:
            return jsonify({'success': False, 'error': 'Please select at least one embedding model.'}), 400
        
        # Get synthetic dataset flag
        generate_synthetic_dataset = request.form.get('generate_synthetic_dataset', 'off') == 'on'
        logger.info(f"🧪 Synthetic dataset generation requested: {generate_synthetic_dataset}")
        
        # Save uploaded files
        file_paths = []
        for file in files:
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                if not filename:
                    logger.warning("Skipping file with empty secure filename")
                    continue
                file_path = UPLOAD_DIR / filename
                if file_path.exists():
                    base_name = Path(filename)
                    counter = 1
                    while True:
                        candidate = UPLOAD_DIR / f"{base_name.stem}_{counter}{base_name.suffix}"
                        if not candidate.exists():
                            file_path = candidate
                            break
                        counter += 1
                file.save(file_path)
                file_paths.append(str(file_path))
        
        if not file_paths:
            return jsonify({'success': False, 'error': 'No valid files uploaded.'}), 400
        
        # Generate workflow ID
        workflow_id = str(uuid.uuid4())
        
        # Initialize workflow status
        update_workflow_status(workflow_id, 'queued', 'Workflow queued...',
                             uploaded_files=file_paths,
                             selected_chunking_methods=selected_chunking_methods,
                             selected_embedding_models=selected_embedding_models,
                             generate_synthetic_dataset=generate_synthetic_dataset,
                             created_at=datetime.now().isoformat())
        
        # Process workflow synchronously
        results = run_workflow_simple(workflow_id, file_paths, selected_chunking_methods, 
                                    selected_embedding_models, generate_synthetic_dataset)
        
        return jsonify({
            'success': True,
            'workflow_id': workflow_id,
            'results': results,
            'message': f'Workflow completed! ID: {workflow_id[:8]}...'
        })
        
    except Exception as e:
        logger.error(f"Error in API upload: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/workflow_results/<workflow_id>')
def workflow_results(workflow_id):
    """Workflow results page - alias for workflow_results_page."""
    return workflow_results_page(workflow_id)

@app.route('/compare_embeddings/<workflow_id>')
def compare_embeddings(workflow_id):
    """Compare embeddings page."""
    try:
        if workflow_id not in workflow_status:
            flash('Workflow not found.', 'error')
            return redirect(url_for('list_workflows'))
        
        workflow_data = workflow_status[workflow_id]
        results = workflow_data.get('results', {})
        
        return render_template('simple_embedding_comparison.html',
                             workflow_id=workflow_id,
                             workflow=workflow_data,
                             results=results)
    except Exception as e:
        logger.error(f"Error loading embedding comparison: {e}")
        flash(f'Error: {str(e)}', 'error')
        return redirect(url_for('list_workflows'))

@app.route('/vector_db_management')
def vector_db_management():
    """Vector database management page - alias for vector_db_management_page."""
    try:
        logger.info("=== VECTOR_DB_MANAGEMENT ROUTE CALLED (underscore route) ===")
        result = vector_db_management_page()
        logger.info("=== VECTOR_DB_MANAGEMENT PAGE RETURNED SUCCESSFULLY ===")
        return result
    except Exception as e:
        logger.error(f"Error in vector_db_management wrapper: {e}")
        logger.error(traceback.format_exc())
        flash(f'Error loading vector database management: {str(e)}', 'error')
        return redirect(url_for('list_workflows'))

@app.route('/document_management')
def document_management():
    """Document management page - alias for document_management_page."""
    return document_management_page()

@app.route('/status/<workflow_id>')
def workflow_status_page(workflow_id):
    """New streamlined workflow status page."""
    logger.info(f"=== WORKFLOW STATUS PAGE ACCESSED ===")
    logger.info(f"Workflow ID: {workflow_id}")

    try:
        # Try new progress manager first
        from workflow_progress_manager import get_progress_manager
        progress_manager = get_progress_manager()
        progress_data = progress_manager.get_progress_dict(workflow_id)

        if progress_data:
            logger.info(f"Using new progress manager for {workflow_id}")
            return render_template('workflow_status.html',
                                 workflow_id=workflow_id,
                                 workflow=progress_data)

        # Fallback to old system for backward compatibility
        if workflow_id not in workflow_status:
            logger.error(f"Workflow {workflow_id} not found")
            flash('Workflow not found.', 'error')
            return redirect(url_for('list_workflows'))

        workflow_data = workflow_status[workflow_id]
        logger.info(f"Using legacy system for workflow {workflow_id}")

        # Convert old format to new format
        converted_data = {
            'status': workflow_data.get('status', 'unknown'),
            'current_stage': workflow_data.get('current_stage', 'Unknown'),
            'overall_progress': workflow_data.get('progress_percent', 0),
            'stage_progress': workflow_data.get('progress_percent', 0),
            'message': workflow_data.get('progress', 'Processing...'),
            'error': workflow_data.get('error'),
            'duration': workflow_data.get('duration'),
            'chunking_methods': workflow_data.get('selected_chunking_methods', []),
            'embedding_models': workflow_data.get('selected_embedding_models', []),
            'uploaded_files': workflow_data.get('uploaded_files', []),
            'pubmed_documents': workflow_data.get('pubmed_documents', []),
            'parent_workflow_id': workflow_data.get('parent_workflow_id')
        }

        return render_template('workflow_status.html',
                             workflow_id=workflow_id,
                             workflow=converted_data)

    except Exception as e:
        logger.error(f"Error loading workflow status: {e}")
        import traceback
        logger.error(traceback.format_exc())
        flash(f'Error: {str(e)}', 'error')
        return redirect(url_for('list_workflows'))

@app.route('/api/status/<workflow_id>')
def get_workflow_status(workflow_id):
    """API endpoint for workflow status with new progress manager."""
    try:
        # Try new progress manager first
        from workflow_progress_manager import get_progress_manager
        progress_manager = get_progress_manager()
        progress_data = progress_manager.get_progress_dict(workflow_id)

        if progress_data:
            return jsonify(progress_data)

        # Fallback to old system
        if workflow_id not in workflow_status:
            return jsonify({
                'status': 'error',
                'error': 'Workflow not found',
                'message': 'Workflow not found'
            }), 404

        status_data = workflow_status[workflow_id]

        # Convert old format to new format
        converted_data = {
            'status': status_data.get('status', 'unknown'),
            'current_stage': status_data.get('current_stage', 'Unknown'),
            'overall_progress': status_data.get('progress_percent', 0),
            'stage_progress': status_data.get('progress_percent', 0),
            'message': status_data.get('progress', 'Processing...'),
            'error': status_data.get('error'),
            'duration': status_data.get('duration'),
            'chunking_methods': status_data.get('selected_chunking_methods', []),
            'embedding_models': status_data.get('selected_embedding_models', []),
            'uploaded_files': status_data.get('uploaded_files', []),
            'pubmed_documents': status_data.get('pubmed_documents', []),
            'parent_workflow_id': status_data.get('parent_workflow_id')
        }

        return jsonify(_serialize_path(converted_data))

    except Exception as e:
        logger.error(f"Error getting workflow status: {e}")
        return jsonify({
            'status': 'error',
            'error': str(e),
            'message': 'Error getting status'
        }), 500

@app.route('/synthetic-dataset/<workflow_id>')
def view_synthetic_dataset(workflow_id):
    """View synthetic dataset for a workflow."""
    try:
        from evaluation.workflow import EvaluationWorkflow

        # Get dataset statistics
        eval_workflow = EvaluationWorkflow()
        stats = eval_workflow.get_dataset_statistics(workflow_id)

        if 'error' in stats:
            flash(f'Dataset not found: {stats["error"]}', 'warning')
            return redirect(url_for('workflow_results', workflow_id=workflow_id))

        # Load dataset (evaluation set by default)
        dataset = eval_workflow.load_synthetic_dataset_from_workflow(workflow_id, prefer_evaluation_set=True)

        if not dataset:
            flash('No synthetic dataset found for this workflow.', 'warning')
            return redirect(url_for('workflow_results', workflow_id=workflow_id))

        # Get workflow info
        workflow_info = workflow_status.get(workflow_id, {})

        return render_template(
            'synthetic_dataset_viewer.html',
            workflow_id=workflow_id,
            statistics=stats,
            dataset=dataset,
            workflow=workflow_info
        )

    except Exception as e:
        logger.error(f"Error viewing synthetic dataset: {e}")
        import traceback
        logger.error(traceback.format_exc())
        flash(f'Error loading dataset: {str(e)}', 'error')
        return redirect(url_for('list_workflows'))

@app.route('/api/synthetic-dataset/<workflow_id>/regenerate', methods=['POST'])
def api_regenerate_dataset(workflow_id):
    """API endpoint to regenerate synthetic dataset."""
    try:
        data = request.get_json() or {}
        target_questions = data.get('target_questions', 60)

        # Get workflow instance
        from simple_model_comparison_workflow import get_workflow
        workflow = get_workflow()

        # Regenerate dataset
        result = workflow.regenerate_synthetic_dataset(workflow_id, target_questions)

        if result.get('status') == 'success':
            return jsonify({
                'success': True,
                'message': 'Dataset regenerated successfully',
                'statistics': {
                    'total_questions': len(result.get('questions', [])),
                    'easy_questions': len([q for q in result.get('questions', []) if q.get('type') in ['easy', 'einfach']]),
                    'moderate_questions': len([q for q in result.get('questions', []) if q.get('type') in ['moderate', 'mittel']]),
                    'difficult_questions': len([q for q in result.get('questions', []) if q.get('type') in ['difficult', 'schwer', 'schwierig']])
                }
            })
        else:
            return jsonify({
                'success': False,
                'error': result.get('error', 'Unknown error')
            }), 500

    except Exception as e:
        logger.error(f"Error regenerating dataset: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/list')
def list_workflows():
    """List all workflows - reads directly from workflow_results directory."""
    try:
        workflows: List[Dict[str, Any]] = []
        for workflow_id in iter_workflows(WORKFLOW_ROOT):
            workflow_data = _load_workflow_result(workflow_id)
            if not workflow_data:
                continue
            workflows.append(_build_workflow_summary(workflow_id, workflow_data))

        workflows.sort(key=lambda x: x.get('created_at', '') or '', reverse=True)
        return render_template('workflow_list.html', workflows=workflows)
    except Exception as e:
        logger.error(f"Error listing workflows: {e}")
        flash(f'Error: {str(e)}', 'error')
        return render_template('workflow_list.html', workflows=[])

@app.route('/workflows')
def api_list_workflows():
    """API endpoint to list all workflows in JSON format."""
    try:
        workflows: List[Dict[str, Any]] = []
        for workflow_id in iter_workflows(WORKFLOW_ROOT):
            workflow_data = _load_workflow_result(workflow_id)
            if not workflow_data:
                continue
            workflows.append(_build_workflow_summary(workflow_id, workflow_data))

        return jsonify({'status': 'success', 'workflows': workflows})
    except Exception as e:
        logger.error(f"Error listing workflows via API: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/results/<workflow_id>')
def workflow_results_page(workflow_id):
    """Workflow results page."""
    try:
        logger.info(f"=== WORKFLOW RESULTS PAGE ACCESSED ===")
        logger.info(f"Workflow ID: {workflow_id}")

        # Try to load from workflow_result.json file first (scientist workflow)
        workflow_dirs = _workflow_dirs(workflow_id, create=False)
        result_file = _workflow_result_path(workflow_id)
        if result_file.exists():
            logger.info(f"Loading workflow result from {result_file}")
            with open(result_file, 'r') as f:
                workflow_data = json.load(f)

            # Calculate total chunks and embeddings
            total_chunks = sum(workflow_data.get('chunks_by_method', {}).values())
            total_embeddings = sum(workflow_data.get('embeddings_by_model', {}).values())

            # Don't include timing breakdown for scientist workflow (only has total duration)
            results = {
                'total_chunks_created': total_chunks,
                'total_embeddings_created': total_embeddings
            }

            logger.info(f"Loaded scientist workflow results: {total_chunks} chunks, {total_embeddings} embeddings")

        else:
            # Workflow not found in new system
            logger.error(f"Workflow {workflow_id} not found")
            flash('Workflow not found.', 'error')
            return redirect(url_for('list_workflows'))
        
        # If results are not in a dedicated field, try to extract them from workflow_data
        if not results:
            # Copy potentially relevant fields from workflow_data
            results = {
                'documents_processed': workflow_data.get('documents_processed', 0),
                'total_documents': workflow_data.get('total_documents', 0),
                'total_chunks_created': workflow_data.get('total_chunks_created', 0),
                'total_embeddings_created': workflow_data.get('total_embeddings_created', 0),
                'successful_combinations': workflow_data.get('successful_combinations', 0),
                'total_combinations': workflow_data.get('total_combinations', 0),
                'combinations_processed': workflow_data.get('combinations_processed', [])
            }
        
        # Enrich workflow data with field name compatibility
        workflow_data_enriched = {
            **workflow_data,
            'selected_chunking_methods': workflow_data.get('chunking_methods', workflow_data.get('selected_chunking_methods', [])),
            'selected_embedding_models': workflow_data.get('embedding_models', workflow_data.get('selected_embedding_models', []))
        }
        
        # Detailed logging of workflow data
        logger.info("=== WORKFLOW DATA INSPECTION ===")
        logger.info(f"Status: {workflow_data.get('status')}")
        logger.info(f"Uploaded files: {workflow_data.get('uploaded_files', [])}")
        logger.info(f"PubMed documents: {workflow_data.get('pubmed_documents', [])}")
        logger.info(f"Selected chunking methods: {workflow_data.get('chunking_methods', workflow_data.get('selected_chunking_methods', []))}")
        logger.info(f"Selected embedding models: {workflow_data.get('embedding_models', workflow_data.get('selected_embedding_models', []))}")
        
        # Detailed logging of results data
        logger.info("\n=== RESULTS DATA INSPECTION ===")
        logger.info(f"Results type: {type(results)}")
        logger.info(f"Results keys: {list(results.keys()) if isinstance(results, dict) else 'Not a dict'}")
        if isinstance(results, dict):
            logger.info(f"Documents processed: {results.get('documents_processed', 0)}")
            logger.info(f"Total documents: {results.get('total_documents', 0)}")
            logger.info(f"Total chunks created: {results.get('total_chunks_created', 0)}")
            logger.info(f"Total embeddings created: {results.get('total_embeddings_created', 0)}")
            logger.info(f"Successful combinations: {results.get('successful_combinations', 0)}")
            logger.info(f"Total combinations: {results.get('total_combinations', 0)}")
            
            # Log each combination processed
            combinations = results.get('combinations_processed', [])
            logger.info("\nProcessed combinations:")
            for combo in combinations:
                logger.info(f"- {combo.get('chunking_method', 'unknown')} + {combo.get('embedding_model', 'unknown')}: "
                          f"{combo.get('status', 'unknown')} "
                          f"(chunks: {combo.get('chunks_created', 0)}, "
                          f"embeddings: {combo.get('embeddings_created', 0)})")
        
        # Check for deleted documents
        deleted_documents = []
        try:
            # Get current documents from document manager
            workflow = get_workflow()
            if workflow.enable_vector_db:
                current_documents = workflow.vector_db_manager.list_all_documents_detailed()
            else:
                current_documents = workflow.list_documents()
            
            # Handle case where current_documents might be None
            if current_documents is None:
                current_documents = []
            
            # Check uploaded files from workflow
            uploaded_files = workflow_data.get('uploaded_files', [])
            # Handle case where uploaded_files might be None
            if uploaded_files is None:
                uploaded_files = []
            
            # Create a mapping of filenames to document IDs for easier lookup
            filename_to_doc_id = {}
            for doc in current_documents:
                if isinstance(doc, dict):
                    # Check various possible fields for filename
                    doc_filename = doc.get('filename') or doc.get('title') or doc.get('original_filename')
                    if doc_filename:
                        filename_to_doc_id[doc_filename] = doc.get('document_id')
                    # Also check if the document_id itself is a filename
                    doc_id = doc.get('document_id')
                    if doc_id and (doc_id.endswith('.pdf') or doc_id.endswith('.txt') or doc_id.endswith('.docx')):
                        filename_to_doc_id[doc_id] = doc_id
            
            for file_info in uploaded_files:
                # Handle both dict and string formats
                if isinstance(file_info, dict):
                    filename = file_info.get('filename') or file_info.get('original_name', '')
                    file_path = file_info.get('filepath', '')
                else:
                    # Legacy string format
                    file_path = str(file_info)
                    filename = file_path.split('/')[-1] if '/' in file_path else file_path
                
                # Check if this document still exists by looking up the filename
                if filename and filename not in filename_to_doc_id:
                    deleted_documents.append({
                        'name': filename,
                        'type': 'uploaded_file',
                        'original_path': file_path
                    })
            
            # Check PubMed documents from workflow
            pubmed_documents = workflow_data.get('pubmed_documents', [])
            # Handle case where pubmed_documents might be None
            if pubmed_documents is None:
                pubmed_documents = []
            
            # Create a mapping of PubMed document IDs for easier lookup
            pubmed_doc_ids = set()
            for doc in current_documents:
                if isinstance(doc, dict):
                    # Check if this is a PubMed document
                    metadata = doc.get('metadata', {})
                    if metadata.get('pmid'):
                        pubmed_doc_ids.add(f"pubmed_{metadata['pmid']}.txt")
                    # Also check the document_id itself
                    doc_id = doc.get('document_id', '')
                    if doc_id.startswith('pubmed_') and doc_id.endswith('.txt'):
                        pubmed_doc_ids.add(doc_id)
            
            # Note: Skip deletion checks for PubMed documents as they are workflow-specific
            # and not stored in the permanent document registry
            # PubMed documents are ephemeral and tied to specific workflow executions
                        
        except Exception as e:
            logger.error(f"Error checking for deleted documents: {e}")
            deleted_documents = []
        
        # Ensure all required fields are present
        if isinstance(results, dict):
            if 'documents_processed' not in results:
                results['documents_processed'] = 0
            if 'total_chunks_created' not in results:
                results['total_chunks_created'] = 0
            if 'total_embeddings_created' not in results:
                results['total_embeddings_created'] = 0
            if 'combinations_processed' not in results:
                results['combinations_processed'] = 0
        else:
            # If results is not a dict, create a default structure
            results = {
                'status': 'completed' if workflow_data.get('status') == 'completed' else 'error',
                'workflow_id': workflow_id,
                'error': f'Invalid results format: {type(results)}',
                'duration': workflow_data.get('duration', 0),
                'documents_processed': 0,
                'total_chunks_created': 0,
                'total_embeddings_created': 0,
                'combinations_processed': 0
            }
        
        logger.info(f"Final results keys: {list(results.keys())}")
        logger.info(f"Deleted documents found: {len(deleted_documents)}")
        logger.info("About to render template")
        
        # Render the new streamlined results template
        logger.info("Rendering results template")
        return render_template('workflow_results.html',
                             workflow_id=workflow_id,
                             workflow=workflow_data_enriched,
                             results=results)

    except Exception as e:
        logger.error(f"Error loading workflow results: {e}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        # Show error in results page
        return render_template('workflow_results.html',
                             workflow_id=workflow_id,
                             workflow={'status': 'error', 'error': str(e)},
                             results={'error': str(e), 'status': 'error'})

@app.route('/visualizations')
def visualizations_page():
    """Show the beautiful modern 3D visualizations page."""
    try:
        # Just render the template immediately without generating visualizations
        return render_template('visualizations.html')
    except Exception as e:
        logger.error(f"Error in visualizations page: {e}")
        return render_template('error.html',
                            error="Error loading visualizations page.")

@app.route('/visualizations/simple')
def simple_visualizations_page():
    """Show the original simple 3D visualizations page."""
    try:
        # Only get status, don't generate visualizations upfront
        visualizer = UnifiedEmbeddingVisualizer()
        status = visualizer.get_status()

        # Convert status format to match template expectations
        formatted_status = {
            'collections': {}
        }

        for collection_name, collection_info in status['collections'].items():
            # Map 'available' to 'ready' for template compatibility
            display_status = 'ready' if collection_info['status'] == 'available' else collection_info['status']

            formatted_status['collections'][collection_name] = {
                'model_name': collection_info['model_name'],
                'status': display_status,
                'document_count': collection_info.get('document_count', 0),
                'chunk_count': collection_info.get('chunk_count', collection_info.get('count', 0))
            }

        return render_template('visualizations.html',
                            visualization_files={},  # Empty - will be loaded on demand
                            status=formatted_status)
    except Exception as e:
        logger.error(f"Error loading visualization status: {e}")
        return render_template('error.html',
                            error="Error loading visualization status. Please ensure you have processed some documents first.")

@app.route('/visualizations/index')
def visualizations_index():
    """Redirect to main visualizations page."""
    return redirect(url_for('visualizations_page'))

@app.route('/workflow/<workflow_id>/visualizations')
def workflow_visualizations_page(workflow_id):
    """Show 3D visualizations for a specific workflow."""
    try:
        # Load workflow data to pass to template
        workflow_result_file = _workflow_result_path(workflow_id)
        if not workflow_result_file.exists():
            return render_template('error.html', error="Workflow not found")

        with open(workflow_result_file, 'r') as f:
            workflow_data = json.load(f)

        return render_template('workflow_visualizations.html',
                             workflow_id=workflow_id,
                             workflow_data=workflow_data)
    except Exception as e:
        logger.error(f"Error loading workflow visualizations: {e}")
        return render_template('error.html', error=str(e))

# API endpoints for 3D visualizations
@app.route('/api/visualizations/models')
def get_visualization_models():
    """Get available models for visualization."""
    try:
        visualizer = UnifiedEmbeddingVisualizer()
        status = visualizer.get_status()
        return jsonify({
            'success': True,
            'status': status
        })
    except Exception as e:
        logger.error(f"Error getting visualization models: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/visualizations/model/<collection_name>')
def get_model_visualization(collection_name):
    """Get 3D visualization data for a specific model/collection."""
    try:
        visualizer = UnifiedEmbeddingVisualizer()

        # Get embeddings from the collection
        embeddings, metadata, documents, chunk_ids = visualizer.get_collection_embeddings(collection_name)

        if len(embeddings) == 0:
            return jsonify({
                'success': False,
                'error': 'No embeddings found for this collection'
            }), 404

        if len(embeddings) < 3:
            return jsonify({
                'success': False,
                'error': f'Not enough embeddings ({len(embeddings)}) for 3D visualization. Need at least 3.'
            }), 400

        # Apply PCA to reduce to 3D
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        embeddings_scaled = scaler.fit_transform(embeddings)

        n_components = min(3, embeddings_scaled.shape[1], len(embeddings_scaled))
        pca = PCA(n_components=n_components)
        pca_result = pca.fit_transform(embeddings_scaled)

        explained_var = pca.explained_variance_ratio_ * 100

        # Group by document
        def extract_chunk_index(chunk_id, metadata_index, fallback):
            """Extract chunk index from metadata or chunk ID."""
            # First try metadata
            if metadata_index is not None:
                return metadata_index
            # Try to extract from chunk_id (usually ends with _N where N is the index)
            if chunk_id:
                import re
                match = re.search(r'_(\d+)$', str(chunk_id))
                if match:
                    return int(match.group(1))
            return fallback

        doc_groups = {}
        for i, meta in enumerate(metadata):
            doc_name = meta.get('document_name', meta.get('document_id', 'Unknown'))
            if doc_name not in doc_groups:
                doc_groups[doc_name] = {
                    'x': [], 'y': [], 'z': [],
                    'chunk_ids': [], 'chunk_indices': [],
                    'chunk_contents': [], 'metadata': []
                }

            # Get chunk index from metadata or extract from chunk_id
            chunk_id = chunk_ids[i] if i < len(chunk_ids) else None
            chunk_index = extract_chunk_index(chunk_id, meta.get('chunk_index'), i)

            doc_groups[doc_name]['x'].append(float(pca_result[i, 0]))
            doc_groups[doc_name]['y'].append(float(pca_result[i, 1]) if n_components > 1 else 0.0)
            doc_groups[doc_name]['z'].append(float(pca_result[i, 2]) if n_components > 2 else 0.0)
            doc_groups[doc_name]['chunk_ids'].append(chunk_id)
            doc_groups[doc_name]['chunk_indices'].append(chunk_index)
            doc_groups[doc_name]['chunk_contents'].append(documents[i] if i < len(documents) else '')
            doc_groups[doc_name]['metadata'].append(meta)

        # Create traces for Plotly
        traces = []
        colors = visualizer._generate_beautiful_colors(len(doc_groups))

        for idx, (doc_name, group_data) in enumerate(doc_groups.items()):
            # Create custom data for each point (for click events)
            customdata = []
            for i in range(len(group_data['x'])):
                customdata.append({
                    'chunk_id': group_data['chunk_ids'][i],
                    'chunk_index': group_data['chunk_indices'][i],
                    'chunk_content': group_data['chunk_contents'][i],
                    'document_name': doc_name,
                    'metadata': group_data['metadata'][i]
                })

            traces.append({
                'type': 'scatter3d',
                'mode': 'markers',
                'name': doc_name,
                'x': group_data['x'],
                'y': group_data['y'],
                'z': group_data['z'],
                'customdata': customdata,
                'marker': {
                    'size': 7,
                    'color': colors[idx],
                    'opacity': 0.85,
                    'line': {'color': 'white', 'width': 1.5}
                },
                'hovertemplate': '<b>%{customdata.document_name}</b><br>' +
                                'Chunk %{customdata.chunk_index}<br>' +
                                '<extra></extra>'
            })

        # Create layout
        layout = {
            'title': {
                'text': f'<b>{collection_name}</b><br>' +
                       f'<span style="font-size:14px; color:#666;">{len(embeddings):,} embeddings • {sum(explained_var):.1f}% variance captured</span>',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 20, 'family': 'Inter, system-ui, sans-serif'}
            },
            'scene': {
                'xaxis': {
                    'title': f'<b>PC1</b> ({explained_var[0]:.1f}%)',
                    'showgrid': True,
                    'gridcolor': 'rgba(200,200,200,0.3)'
                },
                'yaxis': {
                    'title': f'<b>PC2</b> ({explained_var[1]:.1f}%)' if len(explained_var) > 1 else '<b>PC2</b> (0%)',
                    'showgrid': True,
                    'gridcolor': 'rgba(200,200,200,0.3)'
                },
                'zaxis': {
                    'title': f'<b>PC3</b> ({explained_var[2]:.1f}%)' if len(explained_var) > 2 else '<b>PC3</b> (0%)',
                    'showgrid': True,
                    'gridcolor': 'rgba(200,200,200,0.3)'
                },
                'camera': {
                    'up': {'x': 0, 'y': 0, 'z': 1},
                    'center': {'x': 0, 'y': 0, 'z': 0},
                    'eye': {'x': 1.8, 'y': 1.8, 'z': 1.8}
                },
                'bgcolor': 'rgba(255,255,255,1)',
                'aspectmode': 'cube'
            },
            'margin': {'l': 0, 'r': 0, 'b': 0, 't': 100},
            'paper_bgcolor': 'white',
            'plot_bgcolor': 'white',
            'font': {'family': 'Inter, system-ui, sans-serif', 'size': 12},
            'legend': {
                'yanchor': 'top', 'y': 0.98,
                'xanchor': 'left', 'x': 0.02,
                'bgcolor': 'rgba(255,255,255,0.95)',
                'bordercolor': 'rgba(200,200,200,0.5)',
                'borderwidth': 1
            }
        }

        return jsonify({
            'success': True,
            'data': {
                'traces': traces,
                'layout': layout
            }
        })

    except Exception as e:
        logger.error(f"Error generating visualization for {collection_name}: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/generate_all_visualizations', methods=['POST'])
def generate_all_visualizations():
    """Generate all visualizations for available models."""
    try:
        visualizer = UnifiedEmbeddingVisualizer()
        visualization_files, index_path = visualizer.generate_all_visualizations()

        return jsonify({
            'success': True,
            'message': f'Generated {len(visualization_files)} visualizations',
            'files': visualization_files,
            'index_path': index_path
        })
    except Exception as e:
        logger.error(f"Error generating visualizations: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/documents')
def document_management_page():
    """Document management page."""
    try:
        from AutoRAG.core.enhanced_document_manager import create_enhanced_document_manager
        from AutoRAG.utils.workflow_paths import get_root, list_workflows
        from pathlib import Path
        import json
        
        # Get documents from EnhancedDocumentManager
        doc_manager = create_enhanced_document_manager()
        result = doc_manager.list_documents(detailed=True)
        documents = result.get('documents', [])
        
        # Get all workflows from workflow_results directory
        workflow_root = get_root(Path('./workflow_results'), create=False)
        workflows = []
        
        for workflow_id in list_workflows(workflow_root):
            workflow_result_file = workflow_root / workflow_id / "workflow_result.json"
            if workflow_result_file.exists():
                try:
                    with open(workflow_result_file, 'r') as f:
                        workflow_data = json.load(f)
                    
                    # Get documents for this workflow
                    workflow_docs = [doc for doc in documents if doc.get('workflow_id') == workflow_id]
                    # Determine if any documents are missing their original files
                    has_missing_documents = any(
                        (not (bool(doc.get('file_path')) and os.path.exists(doc.get('file_path'))))
                        for doc in workflow_docs
                    )
                    
                    workflows.append({
                        'workflow_id': workflow_id,
                        'workflow_id_short': workflow_id[:8],
                        'status': workflow_data.get('status', 'unknown'),
                        'started_at': workflow_data.get('started_at', workflow_data.get('progress', {}).get('updated_at')),
                        'chunking_methods': workflow_data.get('chunking_methods', []),
                        'embedding_models': workflow_data.get('embedding_models', []),
                        'document_count': len(workflow_docs),
                        'documents': workflow_docs,
                        'has_missing_documents': has_missing_documents
                    })
                except Exception as e:
                    logger.warning(f"Failed to load workflow {workflow_id}: {e}")
        
        # Sort workflows by date (newest first)
        workflows.sort(key=lambda w: w.get('started_at', ''), reverse=True)
        
        return render_template('document_management.html',
                             workflows=workflows,
                             total_documents=len(documents))
    except Exception as e:
        logger.error(f"Error loading documents: {e}")
        return render_template('document_management.html',
                             workflows=[],
                             total_documents=0,
                             error=str(e))

def _transform_document_for_frontend(doc):
    """Transform document from enhanced document manager to frontend format."""
    workflow_id = doc.get('workflow_id', '')
    processed_at = doc.get('last_updated') or doc.get('added_date')
    filename = doc.get('document_name') or doc.get('title') or doc.get('document_id')
    file_path_val = doc.get('file_path')
    file_exists = bool(file_path_val) and os.path.exists(file_path_val)
    if filename and '_' in filename:
        prefix, remainder = filename.split('_', 1)
        if (prefix.isdigit() and len(prefix) >= 10) or 'doc-' in prefix:
            filename = remainder
    
    return {
        'id': doc.get('document_id'),
        'document_id': doc.get('document_id'),
        'filename': filename,
        'document_name': filename,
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
        'file_path': file_path_val,
        'file_missing': (not file_exists),
        'file_size': doc.get('file_size', 0),
    }

@app.route('/api/workflows-with-documents')
def get_workflows_with_documents():
    """API endpoint to get workflows with their associated documents."""
    try:
        from AutoRAG.core.enhanced_document_manager import create_enhanced_document_manager
        from AutoRAG.utils.workflow_paths import get_root, list_workflows
        from pathlib import Path
        import json
        
        # Get documents
        doc_manager = create_enhanced_document_manager()
        result = doc_manager.list_documents(detailed=True)
        documents = result.get('documents', [])
        
        # Get workflows
        workflow_root = get_root(Path('./workflow_results'), create=False)
        workflows = []
        
        for workflow_id in list_workflows(workflow_root):
            workflow_result_file = workflow_root / workflow_id / "workflow_result.json"
            if workflow_result_file.exists():
                try:
                    with open(workflow_result_file, 'r') as f:
                        workflow_data = json.load(f)
                    
                    # Filter documents for this workflow and de-duplicate by document_id
                    workflow_doc_map = {}
                    for doc in documents:
                        if doc.get('workflow_id') != workflow_id:
                            continue
                        doc_id = doc.get('document_id') or doc.get('id')
                        if not doc_id:
                            continue
                        if doc_id not in workflow_doc_map:
                            workflow_doc_map[doc_id] = _transform_document_for_frontend(doc)
                    workflow_docs = list(workflow_doc_map.values())
                    has_missing_documents = any(d.get('file_missing') for d in workflow_docs)

                    # Per-workflow statistics
                    uploaded_count = sum(1 for d in workflow_docs if d.get('source') == 'upload')
                    pubmed_count = sum(1 for d in workflow_docs if d.get('source') == 'pubmed')
                    total_chunks = sum(int(d.get('total_chunks') or 0) for d in workflow_docs)
                    total_embeddings = sum(int(d.get('total_embeddings') or 0) for d in workflow_docs)
                    
                    workflows.append({
                        'workflow_id': workflow_id,
                        'workflow_id_short': workflow_id[:8],
                        'status': workflow_data.get('status', 'unknown'),
                        'started_at': workflow_data.get('started_at', workflow_data.get('progress', {}).get('updated_at')),
                        'chunking_methods': workflow_data.get('chunking_methods', []),
                        'embedding_models': workflow_data.get('embedding_models', []),
                        'document_count': len(workflow_docs),
                        'uploaded_count': uploaded_count,
                        'pubmed_count': pubmed_count,
                        'total_chunks': total_chunks,
                        'total_embeddings': total_embeddings,
                        'documents': workflow_docs,
                        'has_missing_documents': has_missing_documents
                    })
                except Exception as e:
                    logger.warning(f"Failed to load workflow {workflow_id}: {e}")
        
        workflows.sort(key=lambda w: w.get('started_at', ''), reverse=True)
        
        return jsonify({
            'workflows': workflows,
            'total_workflows': len(workflows),
            'total_documents': len(documents)
        })
        
    except Exception as e:
        logger.error(f"Error loading workflows with documents: {e}")
        return jsonify({
            'error': str(e),
            'workflows': [],
            'total_workflows': 0,
            'total_documents': 0
        }), 500


@app.route('/api/workflow-progress/<workflow_id>')
def get_workflow_progress(workflow_id: str):
    """API endpoint to get real-time workflow progress."""
    try:
        progress_manager = get_progress_manager()
        progress = progress_manager.get_progress(workflow_id)

        if progress is None:
            return jsonify({'error': f'Workflow {workflow_id} not found'}), 404

        return jsonify(progress.to_dict())
    except Exception as exc:
        logger.error(f"Error fetching progress for workflow {workflow_id}: {exc}")
        return jsonify({'error': str(exc)}), 500


@app.route('/api/workflows/<workflow_id>/documents', methods=['POST'])
def append_document_to_workflow(workflow_id: str):
    """API endpoint to append a new document to an existing workflow configuration."""
    try:
        config = _load_workflow_configuration(workflow_id)
    except ValueError as exc:
        return jsonify({'success': False, 'error': str(exc)}), 404

    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file provided'}), 400

    file = request.files['file']
    if not file or not file.filename:
        return jsonify({'success': False, 'error': 'Invalid file upload'}), 400

    filename = secure_filename(file.filename)
    if Path(filename).suffix.lower() != '.pdf':
        return jsonify({'success': False, 'error': 'Only PDF documents are supported for incremental uploads'}), 400

    ingestion_id = f"{workflow_id}-doc-{uuid.uuid4().hex[:8]}"
    if not filename:
        return jsonify({'success': False, 'error': 'Invalid filename'}), 400
    save_path = UPLOAD_DIR / filename
    if save_path.exists():
        base_name = Path(filename)
        counter = 1
        while True:
            candidate = UPLOAD_DIR / f"{base_name.stem}_{counter}{base_name.suffix}"
            if not candidate.exists():
                save_path = candidate
                break
            counter += 1

    try:
        file.save(save_path)
    except Exception as exc:
        logger.error(f"Failed to save uploaded document for workflow {workflow_id}: {exc}")
        return jsonify({'success': False, 'error': 'Failed to save uploaded file'}), 500

    progress_manager = get_progress_manager()
    progress_manager.create_workflow(
        workflow_id=ingestion_id,
        chunking_methods=config.get('chunking_methods', []),
        embedding_models=config.get('embedding_models', []),
        uploaded_files=[str(save_path)],
        parent_workflow_id=workflow_id
    )
    progress_manager.start_workflow(ingestion_id)

    # Run workflow in background thread so we can return immediately
    def run_workflow_background():
        try:
            result = _run_document_append_workflow(
                parent_workflow_id=workflow_id,
                ingestion_id=ingestion_id,
                file_path=save_path,
                config=config
            )
            logger.info(f"✅ Document append workflow {ingestion_id} completed successfully")
        except Exception as exc:
            logger.error(f"❌ Error in background document append workflow {ingestion_id}: {exc}")
            logger.error(traceback.format_exc())
            progress_manager.fail_workflow(
                ingestion_id,
                error=str(exc)
            )

    # Start background thread
    workflow_thread = threading.Thread(
        target=run_workflow_background,
        name=f"DocAppend-{ingestion_id[:8]}",
        daemon=True
    )
    workflow_thread.start()
    logger.info(f"🚀 Document append workflow {ingestion_id} started in background thread")

    # Return immediately so progress modal can show
    response = {
        'success': True,
        'ingestion_id': ingestion_id,
        'parent_workflow_id': workflow_id,
        'redirect_url': url_for('workflow_status_page', workflow_id=ingestion_id),
        'message': f'Document upload started. Processing in background...'
    }
    return jsonify(response)

@app.route('/vector-db')
def vector_db_management_page():
    """Vector database management page."""
    try:
        overview = _get_vector_db_overview()
        return render_template('vector_db_management.html', **overview)

    except Exception as e:
        logger.error(f"Error loading vector DB status: {e}")
        logger.error(traceback.format_exc())
        return render_template(
                'vector_db_management.html',
                manager_available=False,
                error_message=str(e)
            )

def _get_vector_db_overview() -> Dict[str, Any]:
    """
    Build a filesystem/registry-based overview of the vector database without instantiating the manager.
    """
    db_path = Path('./simple_vector_db')
    overview: Dict[str, Any] = {
        "manager_available": False,
        "collections": [],
        "summary": {
            "total_documents": 0,
            "total_workflows": 0,
            "database_size_bytes": 0,
            "database_size_mb": 0,
            "dimension_issues": [],
            "last_updated": "Not recorded"
        },
        "db_path": str(db_path.resolve()),
        "error_message": None
    }

    registry_data: Dict[str, Any] = {}

    if not db_path.exists():
        overview["error_message"] = f"Vector database directory not found at {db_path.resolve()}"
        return overview

    manager: Optional[VectorDatabaseManager] = None
    if VectorDatabaseManager is None:
        overview["error_message"] = "Vector database functionality is unavailable (manager import failed)."
        return overview
    try:
        manager = VectorDatabaseManager(str(db_path))
        registry_data = manager.registry.copy()
        overview["manager_available"] = True
        overview["summary"]["last_updated"] = registry_data.get("last_updated", "Unknown")
    except Exception as exc:
        msg = f"Unable to initialise vector database manager: {exc}"
        logger.error(msg)
        logger.error(traceback.format_exc())
        overview["error_message"] = msg
        return overview

    actual_counts: Dict[str, Optional[int]] = {}
    total_vectors = 0
    for (model_name, chunk_type), collection_name in manager.GLOBAL_COLLECTIONS.items():
        try:
            collection = manager.client.get_collection(collection_name)
            vector_count = collection.count()
            actual_counts[collection_name] = vector_count
            total_vectors += vector_count
        except Exception as exc:
            logger.warning("Could not inspect collection '%s': %s", collection_name, exc)
            actual_counts[collection_name] = None

    # If registry is empty but Chroma has data, rebuild automatically
    registry_doc_total = len(registry_data.get("document_hashes", {}))
    if registry_doc_total == 0 and any((count or 0) > 0 for count in actual_counts.values()):
        logger.info("Registry is empty but Chroma collections contain vectors. Rebuilding registry now.")
        try:
            rebuild_summary = manager.rebuild_registry_from_chromadb()
            overview["summary"]["rebuild_summary"] = rebuild_summary
            registry_data = manager.registry.copy()
            overview["summary"]["last_updated"] = registry_data.get("last_updated", "Unknown")
            # Refresh counts after rebuild (they should remain the same but ensures sync)
            actual_counts = {}
            total_vectors = 0
            for (_, _), collection_name in manager.GLOBAL_COLLECTIONS.items():
                try:
                    collection = manager.client.get_collection(collection_name)
                    vector_count = collection.count()
                    actual_counts[collection_name] = vector_count
                    total_vectors += vector_count
                except Exception as exc:
                    actual_counts[collection_name] = None
                    logger.warning("Failed to refresh count for '%s' after rebuild: %s", collection_name, exc)
        except Exception as rebuild_error:
            logger.error("Automatic registry rebuild failed: %s", rebuild_error)
            overview["summary"]["rebuild_summary"] = {
                "status": "error",
                "error": str(rebuild_error)
            }

    global_collections = registry_data.get("global_collections", {})
    collections: List[Dict[str, Any]] = []

    # Query ChromaDB directly for accurate document counts and unique documents
    unique_documents = set()
    unique_workflows = set()

    dimension_issues: List[Dict[str, Any]] = []
    for name, info in sorted(global_collections.items()):
        actual_count = actual_counts.get(name)
        status = "ready" if (actual_count or 0) > 0 else "empty"

        # Query ChromaDB for actual document count in this collection
        document_count = 0
        chunk_count = actual_count or 0
        model_name = info.get("model", "Unknown")
        expected_dimension = info.get("expected_dimension")
        actual_dimension = None
        dimension_compatible = True

        try:
            collection = manager.client.get_collection(name)
            collection_metadata = collection.metadata or {}

            if actual_count is None:
                chunk_count = collection.count()

            if expected_dimension is None:
                expected_dimension = collection_metadata.get("expected_dimension")

            if expected_dimension is None and model_name and model_name != "Unknown":
                try:
                    expected_dimension = manager._get_model_dimension(model_name)
                except Exception:
                    expected_dimension = None

            if expected_dimension is not None:
                try:
                    expected_dimension = int(expected_dimension)
                except (TypeError, ValueError):
                    expected_dimension = None

            # Get all metadata to count unique documents
            results = collection.get(include=['metadatas'])
            doc_names = set()
            for metadata in results.get('metadatas', []):
                if 'document_name' in metadata:
                    doc_names.add(metadata['document_name'])
                    unique_documents.add(metadata['document_name'])
                if 'workflow_id' in metadata:
                    unique_workflows.add(metadata['workflow_id'])
            document_count = len(doc_names)

            # Determine actual dimension from stored vectors when available.
            if chunk_count > 0:
                sample = collection.get(limit=1, include=['embeddings'])
                sample_embeddings = sample.get('embeddings', []) if isinstance(sample, dict) else []
                if sample_embeddings:
                    actual_dimension = len(sample_embeddings[0])
            elif expected_dimension is not None:
                # Empty collections still have a meaningful configured dimension.
                actual_dimension = expected_dimension

            if expected_dimension is not None and actual_dimension is not None:
                dimension_compatible = (expected_dimension == actual_dimension)
                if not dimension_compatible:
                    dimension_issues.append({
                        "collection": name,
                        "model": model_name,
                        "expected_dim": expected_dimension,
                        "actual_dim": actual_dimension,
                        "issue": f"Collection has {actual_dimension}D embeddings but model expects {expected_dimension}D"
                    })
        except Exception as exc:
            logger.warning(f"Could not query collection {name} for document count: {exc}")
            # Fallback to registry data
            documents = info.get("documents", {}) or {}
            document_count = len(documents)
            if expected_dimension is None and model_name and model_name != "Unknown":
                try:
                    expected_dimension = manager._get_model_dimension(model_name)
                except Exception:
                    expected_dimension = None

        collections.append({
            "name": name,
            "model_name": model_name,
            "display_name": model_name.split('/')[-1] if model_name else name,
            "document_count": document_count,
            "chunk_count": chunk_count,
            "registered_chunk_count": chunk_count,  # Use actual count from ChromaDB
            "status": status,
            "expected_dimension": expected_dimension,
            "actual_dimension": actual_dimension,
            "dimension_compatible": dimension_compatible,
            "created_at": info.get("created_at"),
            "updated_at": info.get("updated_at")
        })

    # Use ChromaDB-derived counts if available, otherwise fallback to registry
    total_documents = len(unique_documents) if unique_documents else len(registry_data.get("document_hashes", {}))
    total_workflows = len(unique_workflows) if unique_workflows else len([wid for wid in set(registry_data.get("document_workflows", {}).values()) if wid])

    database_size_bytes = 0
    for file_path in db_path.rglob('*'):
        if file_path.is_file():
            database_size_bytes += file_path.stat().st_size

    overview["collections"] = collections
    overview["summary"].update({
        "total_documents": total_documents,
        "total_workflows": total_workflows,
        "total_vectors": total_vectors,
        "database_size_bytes": database_size_bytes,
        "database_size_mb": database_size_bytes / (1024 * 1024) if database_size_bytes else 0,
        "dimension_issues": dimension_issues
    })

    return overview

@app.route('/api/vector-db/overview')
def api_vector_db_overview():
    """Provide a lightweight overview of the vector database registry."""
    try:
        overview = _get_vector_db_overview()
        status = 200 if overview["manager_available"] else 200
        return jsonify(overview), status
    except Exception as e:
        logger.error(f"Error building vector DB overview: {e}")
        logger.error(traceback.format_exc())
        return jsonify({
            "manager_available": False,
            "collections": [],
            "summary": {},
            "db_path": str(Path('./simple_vector_db').resolve()),
            "error_message": str(e)
        }), 500


@app.route('/api/pubmed/preview', methods=['POST'])
def preview_pubmed():
    """Preview PubMed search results."""
    try:
        data = request.get_json()
        if not data or 'query' not in data:
            return jsonify({'error': 'No query provided'}), 400
        
        # Get search parameters
        query = data['query']
        count = int(data.get('count', 10))
        search_field = data.get('search_field', 'TITLE_ABSTRACT')
        date_range = data.get('date_range')
        
        logger.info(f"PubMed preview request - Query: '{query}', Count: {count}, Field: {search_field}")
        
        # Convert string search field to enum
        try:
            search_field_enum = SearchField[search_field]
        except KeyError:
            search_field_enum = SearchField.TITLE_ABSTRACT
            logger.warning(f"Invalid search field '{search_field}', using TITLE_ABSTRACT")
        
        # Initialize PubMed retriever
        pubmed = ImprovedPubMedRetriever()
        
        # Preview documents
        documents = pubmed.preview_documents(
            query=query,
            count=count,
            search_field=search_field_enum,
            date_range=date_range
        )
        
        logger.info(f"PubMed preview returned {len(documents)} documents")
        
        # Check if no documents were returned (likely API issue)
        if not documents:
            return jsonify({
                'error': 'PubMed API is currently unavailable. This may be due to temporary maintenance or service issues. Please try again later.',
                'suggestion': 'You can continue with your document processing workflow without PubMed supplementation.'
            }), 503
        
        # Convert to JSON-serializable format
        results = []
        for doc in documents:
            results.append({
                'pmid': doc.pmid,
                'title': doc.title,
                'abstract': doc.abstract,
                'authors': doc.authors,
                'journal': doc.journal,
                'publication_date': doc.publication_date,
                'doi': doc.doi,
                'url': doc.url
            })
        
        return jsonify(results)
        
    except Exception as e:
        logger.error(f"Error previewing PubMed documents: {e}")
        logger.error(f"Exception type: {type(e).__name__}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/pubmed/status')
def check_pubmed_status():
    """Check if PubMed API is available."""
    try:
        from improved_pubmed_retriever import ImprovedPubMedRetriever, SearchField
        
        pubmed = ImprovedPubMedRetriever()
        # Try a simple search to test connectivity
        results = pubmed.search_pubmed('test', 1, SearchField.ALL_FIELDS)
        
        if results:
            return jsonify({
                'status': 'available',
                'message': 'PubMed API is working correctly'
            })
        else:
            return jsonify({
                'status': 'unavailable',
                'message': 'PubMed API is currently unavailable. This may be due to temporary maintenance.',
                'suggestion': 'You can continue with your document processing workflow without PubMed supplementation.'
            }), 503
            
    except Exception as e:
        logger.error(f"Error checking PubMed status: {e}")
        return jsonify({
            'status': 'error',
            'message': f'Error checking PubMed API: {str(e)}'
        }), 500


@app.route('/api/chunking-methods')
def get_chunking_methods():
    """Get available chunking methods."""
    try:
        from core.chunking import ChunkingEngine
        chunking_engine = ChunkingEngine()
        return jsonify({
            'status': 'success',
            'methods': chunking_engine.METHODS
        })
    except Exception as e:
        logger.error(f"Failed to get chunking methods: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/api/comparison/<workflow_id>/download')
def download_comparison_results(workflow_id):
    """Download comparison results as JSON."""
    try:
        if workflow_id not in workflow_status:
            return jsonify({'error': 'Workflow not found'}), 404
        
        workflow_data = workflow_status[workflow_id]
        results = workflow_data.get('results', {})
        
        # Create comparison data
        comparison_data = {
            'workflow_id': workflow_id,
            'workflow_status': workflow_data,
            'results': results,
            'download_timestamp': datetime.now().isoformat()
        }
        
        return jsonify(comparison_data)
        
    except Exception as e:
        logger.error(f"Error downloading comparison results: {e}")
        return jsonify({'error': str(e)}), 500

# Root route - serve role selection page
@app.route('/')
def index():
    """Serve the main role selection page."""
    return render_template('role_selection.html')


def run_startup_tasks():
    """Run tasks on application startup."""
    logger.info("Running startup tasks...")
    
    # Automatic orphan cleanup on startup
    try:
        from AutoRAG.vector_db_manager import VectorDatabaseManager
        from AutoRAG.core.orphan_cleanup_manager import OrphanCleanupManager
        
        logger.info("Checking for orphaned chunks...")
        try:
            vector_db = VectorDatabaseManager()
            cleanup_manager = OrphanCleanupManager(vector_db)
            
            # First identify orphans
            orphan_info = cleanup_manager.identify_orphans()
            
            orphan_chunks = orphan_info['total_orphaned_chunks']
            orphan_embeddings = orphan_info['total_orphaned_embeddings']
            orphan_docs = len(orphan_info['orphaned_document_ids'])
            
            if orphan_chunks > 0:
                logger.warning(f"Found {orphan_chunks} orphaned chunks ({orphan_embeddings} embeddings) from {orphan_docs} deleted documents")
                logger.info("Cleaning up orphaned data...")
                
                # Cleanup orphans
                result = cleanup_manager.cleanup_orphans(dry_run=False)
                
                if result['status'] == 'completed':
                    logger.info(f"Cleanup complete: Removed {result['orphaned_chunks_deleted']} chunks, {result['orphaned_embeddings_deleted']} embeddings")
                else:
                    logger.warning(f"Cleanup finished with status: {result['status']}")
            else:
                logger.info("No orphaned chunks found - database is clean")
        except Exception as vector_db_error:
            logger.warning(f"Could not initialize VectorDatabaseManager during startup: {vector_db_error}")
            logger.warning("Skipping orphan cleanup - application will continue without vector database initialization")
            
    except Exception as e:
        logger.error(f"Error during startup orphan cleanup: {e}")
        # Don't fail startup if cleanup fails
        logger.warning("Continuing startup despite cleanup error")


if __name__ == "__main__":
    # Run startup tasks before starting the server
    # Temporarily disabled due to ChromaDB corruption issue
    # run_startup_tasks()
    logger.warning("Startup tasks disabled due to ChromaDB database corruption")
    logger.info("Application starting without orphan cleanup")

    # Run document registration recovery on startup
    try:
        from AutoRAG.workflows.scientist_workflow import ScientistWorkflowManager
        logger.info("Running startup document registration recovery...")
        wf_manager = ScientistWorkflowManager(
            base_output_dir="./workflow_results",
            chroma_db_path="./simple_vector_db"
        )
        recovered_count = wf_manager.recover_unregistered_documents()
        if recovered_count > 0:
            logger.info(f"Startup recovery: {recovered_count} previously orphaned documents registered")
        else:
            logger.info("Startup recovery: all documents properly registered")
    except Exception as e:
        logger.error(f"Startup document recovery failed: {e}")
        logger.warning("Continuing startup despite recovery error")

    app.run(host="0.0.0.0", port=8888, debug=False)
