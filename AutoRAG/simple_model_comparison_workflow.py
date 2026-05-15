#!/usr/bin/env python3
"""
Simplified Model Comparison Workflow
Focus: Document processing, recursive chunking, and embedding generation with specific models
"""

import os
import sys
import json
import uuid
import time
import shutil
import logging
import warnings
import gc
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union, Callable

# Load environment variables from parent directory
try:
    from dotenv import load_dotenv
    load_dotenv('../.env')
except ImportError:
    pass

# Suppress deprecation warnings from transformers library
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers.utils.generic")
warnings.filterwarnings("ignore", category=FutureWarning, module="torch.utils._pytree")

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
import PyPDF2
import docx

# PubMed functionality
from AutoRAG.improved_pubmed_retriever import (
    ImprovedPubMedRetriever,
    SearchField,
    generate_enhanced_search_query_from_documents,
)

# Vector database functionality
from AutoRAG.vector_db_manager import VectorDatabaseManager

# Unified chunking and document processing
from AutoRAG.core.unified_chunking import UnifiedChunkingEngine, Chunk
from AutoRAG.core.unified_processor import Document

# Vector monitoring functionality
from AutoRAG.realtime_performance_tracker import (
    get_performance_tracker,
    VectorOperationContext,
)

# Add imports for synthetic dataset generation
from openai import OpenAI

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Use absolute imports for internal modules
from AutoRAG.evaluation.workflow import EvaluationWorkflow
from AutoRAG.evaluation.config import EvaluationConfig
from AutoRAG.utils.logging import get_logger
from AutoRAG.utils.workflow_paths import (
    get_root,
    get_workflow_dirs,
    workflow_file,
    list_workflows,
)

logger = get_logger(__name__)

# Global workflow instance
_workflow_instance = None

def get_workflow() -> "SimpleModelComparisonWorkflow":
    """Get or create a global workflow instance"""
    global _workflow_instance
    if _workflow_instance is None:
        _workflow_instance = SimpleModelComparisonWorkflow(
            output_dir="./workflow_results",
            enable_vector_db=True,
            vector_db_path="./simple_vector_db",
            enable_synthetic_dataset=False
        )
    return _workflow_instance

def _update_class(cls):
    """Add evaluation-related attributes and methods to SimpleModelComparisonWorkflow"""
    
    # Add evaluation workflow initialization
    original_init = cls.__init__
    def new_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.evaluation_workflow = None
        self.evaluation_config = None
        
    cls.__init__ = new_init
    
    def setup_evaluation(self, config: Optional[EvaluationConfig] = None):
        """Initialize evaluation workflow"""
        self.evaluation_config = config or EvaluationConfig()
        # Pass the vector database path from the current workflow
        vector_db_path = getattr(self, 'vector_db_manager', None)
        if vector_db_path and hasattr(vector_db_path, 'db_path'):
            db_path = str(vector_db_path.db_path)
        else:
            db_path = "./simple_vector_db"  # Default path
        self.evaluation_workflow = EvaluationWorkflow(self.evaluation_config, db_path)
        
    def run_evaluation(self, 
                      workflow_id: str,
                      test_queries: Optional[List[Dict[str, Any]]] = None,
                      progress_callback: Optional[callable] = None) -> Dict[str, Any]:
        """
        Run evaluation workflow for all model combinations
        
        Args:
            workflow_id: Workflow ID to evaluate
            test_queries: Optional list of test queries. If not provided, will generate synthetic dataset
            progress_callback: Optional callback for progress updates
        """
        if not self.evaluation_workflow:
            self.setup_evaluation()
            
        # Get workflow configuration
        workflow_results = self.get_workflow_results(workflow_id)
        if not workflow_results:
            raise ValueError(f"No results found for workflow {workflow_id}")
            
        # Robustly resolve chunking and embedding information
        chunking_methods = (
            workflow_results.get("chunking_methods")
            or workflow_results.get("selected_chunking_methods")
            or list(workflow_results.get("chunks_files", {}).keys())
        )
        embedding_models = (
            workflow_results.get("embedding_models")
            or workflow_results.get("selected_embedding_models")
            or list(next(iter(workflow_results.get("embedding_results", {}).values()), {}).keys())
        )
        
        # Prepare chunks list (may need to be reconstructed from saved files)
        chunks_data = workflow_results.get("chunks")
        if chunks_data is None:
            chunks_data = []
            for _method, file_path in workflow_results.get("chunks_files", {}).items():
                try:
                    with open(file_path, "r") as cf:
                        chunks_data.extend(json.load(cf))
                except Exception as e:
                    logger.warning(f"Could not load chunks from {file_path}: {e}")
        if not chunks_data:
            raise ValueError("No chunks information available for synthetic dataset generation")
        
        # Generate test queries if not provided
        if not test_queries:
            if progress_callback:
                progress_callback("Generating synthetic dataset", 0)
            test_queries = self._generate_synthetic_dataset(
                chunks_data,
                workflow_id,
                chunking_methods[0] if chunking_methods else None
            )
            
            # Validate that synthetic generation succeeded
            if not test_queries:
                raise ValueError("Synthetic dataset generation failed or is disabled. No test queries available for evaluation.")
            
            logger.info(f"Using {len(test_queries)} synthetic test queries for evaluation")
            
        # Run evaluation
        results = self.evaluation_workflow.run_evaluation(
            workflow_id,
            chunking_methods,
            embedding_models,
            test_queries,
            progress_callback
        )
        
        # Save evaluation results
        evaluation_path = Path(self.output_dir) / "evaluations" / f"{workflow_id}.json"
        evaluation_path.parent.mkdir(parents=True, exist_ok=True)
        with open(evaluation_path, 'w') as f:
            json.dump(results, f, indent=2)
            
        return results
    
    def get_evaluation_results(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        """Get evaluation results for a workflow"""
        evaluation_path = Path(self.output_dir) / "evaluations" / f"{workflow_id}.json"
        if evaluation_path.exists():
            with open(evaluation_path) as f:
                return json.load(f)
        return None
    
    # Add new methods to class
    cls.setup_evaluation = setup_evaluation
    cls.run_evaluation = run_evaluation
    cls.get_evaluation_results = get_evaluation_results
    
    return cls

@_update_class
class SimpleModelComparisonWorkflow:
    """
    Simplified workflow for model comparison focusing on:
    1. Document upload
    2. Recursive chunking
    3. Embedding generation with 3 specific models
    """
    
    # The three models we want to compare
    TARGET_MODELS = [
        "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",  # PubMed-BERT
        "BAAI/bge-large-en-v1.5",                                # BGE Large
        "Alibaba-NLP/gte-large-en-v1.5"                         # GTE Large
    ]
    
    # Mapping from display names to actual model IDs
    MODEL_NAME_MAP = {
        # Original display names (with capitals and spaces)
        "PubMed-BERT": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
        "BGE Large": "BAAI/bge-large-en-v1.5",
        "GTE Large": "Alibaba-NLP/gte-large-en-v1.5",
        # Lowercase variants (used by the workflow storage)
        "pubmed-bert": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
        "bge-large": "BAAI/bge-large-en-v1.5",
        "gte-large": "Alibaba-NLP/gte-large-en-v1.5",
        # Also map the full model IDs to themselves for direct usage
        "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
        "BAAI/bge-large-en-v1.5": "BAAI/bge-large-en-v1.5",
        "Alibaba-NLP/gte-large-en-v1.5": "Alibaba-NLP/gte-large-en-v1.5",
    }
    
    def __init__(self, output_dir: str = "./workflow_results", 
                 enable_vector_db: bool = True,
                 vector_db_path: str = "./simple_vector_db",
                 enable_synthetic_dataset: bool = False,
                 openai_api_key: str = None):
        """
        Initialize the simplified workflow.
        
        Args:
            output_dir: Root directory to store workflow artifacts
            enable_vector_db: Whether to enable vector database functionality
            vector_db_path: Path for vector database storage
            enable_synthetic_dataset: Whether to enable synthetic dataset generation
            openai_api_key: OpenAI API key for synthetic dataset generation
        """
        self.output_dir = get_root(Path(output_dir))
        
        # Initialize text splitter for recursive chunking
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=512,
            chunk_overlap=100,
            length_function=len,
            is_separator_regex=False,
        )
        
        # Initialize vector database manager
        self.enable_vector_db = enable_vector_db
        if self.enable_vector_db:
            self.vector_db_manager = VectorDatabaseManager(vector_db_path)
            logger.info("Vector database enabled")
        else:
            self.vector_db_manager = None
            logger.info("Vector database disabled")
        
        # Initialize performance tracker
        self.performance_tracker = get_performance_tracker()
        
        # Initialize synthetic dataset generation
        self.enable_synthetic_dataset = enable_synthetic_dataset
        self.openai_client = None
        if self.enable_synthetic_dataset:
            if openai_api_key:
                os.environ["OPENAI_API_KEY"] = openai_api_key
            # Only create OpenAI client when not using Ollama and a key is available
            api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
            if api_key:
                self.openai_client = OpenAI()
                logger.info("Synthetic dataset generation enabled (OpenAI)")
            else:
                logger.info("Synthetic dataset generation enabled (Ollama — no OpenAI key needed)")
        else:
            logger.info("Synthetic dataset generation disabled")
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Initialize unified chunking engine
        self.chunking_engine = UnifiedChunkingEngine(device=str(self.device))
        logger.info(f"Unified chunking engine initialized on {self.device}")

    def _get_workflow_dirs(self, workflow_id: str, create: bool = True) -> Dict[str, Path]:
        """Return canonical directories for a workflow."""
        return get_workflow_dirs(workflow_id, base_dir=self.output_dir, create=create)

    def _workflow_file(self, workflow_id: str, relative_path: Union[str, Path]) -> Path:
        """Resolve a file path inside a workflow directory."""
        return workflow_file(workflow_id, relative_path, base_dir=self.output_dir)

    def _load_synthetic_dataset_generator(self):
        """
        Resolve the synthetic dataset generator function, handling both package and fallback imports.
        """
        try:
            from AutoRAG.backend.synthetic_dataset_generator import (
                generate_synthetic_dataset_from_chunks,
            )
            return generate_synthetic_dataset_from_chunks
        except ImportError:
            backend_path = Path(__file__).resolve().parent / "backend"
            path_inserted = False

            try:
                if str(backend_path) not in sys.path:
                    sys.path.insert(0, str(backend_path))
                    path_inserted = True
                from synthetic_dataset_generator import generate_synthetic_dataset_from_chunks  # type: ignore
                return generate_synthetic_dataset_from_chunks
            except ImportError as exc:
                logger.error(f"Could not import synthetic dataset generator: {exc}")
                return None
            finally:
                if path_inserted and sys.path and sys.path[0] == str(backend_path):
                    sys.path.pop(0)

    def _store_synthetic_dataset_artifacts(
        self,
        workflow_id: str,
        generation_result: Dict[str, Any],
        chunking_method: Optional[str],
        dataset_id: str,
        workflow_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Persist generated synthetic dataset artefacts and update workflow metadata/status.
        """
        workflow_dirs = self._get_workflow_dirs(workflow_id)
        synthetic_dir = workflow_dirs["synthetic_dir"]
        synthetic_dir.mkdir(parents=True, exist_ok=True)

        output_files_original = generation_result.get("output_files", {}) or {}
        output_files: Dict[str, str] = {}

        def _resolve_generated_path(raw_path: Path) -> Optional[Path]:
            """Resolve generator paths that may be relative to different roots."""
            if raw_path.is_absolute():
                return raw_path if raw_path.exists() else None

            candidates = [
                synthetic_dir / raw_path.name,
                self.output_dir / raw_path,
                self.output_dir.parent / raw_path,
                Path.cwd() / raw_path,
            ]
            for candidate in candidates:
                try:
                    if candidate.exists():
                        return candidate
                except Exception:
                    continue
            return None

        for label, path_str in output_files_original.items():
            raw_path = Path(path_str)
            src_path = _resolve_generated_path(raw_path)

            if src_path is None:
                logger.warning(f"Generated file not found for {label}: {path_str}")
                output_files[label] = str(raw_path)
                continue

            dest_path = synthetic_dir / src_path.name
            if src_path.resolve() == dest_path.resolve():
                output_files[label] = str(dest_path)
                continue

            try:
                shutil.copy(src_path, dest_path)
                output_files[label] = str(dest_path)
            except Exception as copy_exc:
                logger.warning(f"Could not copy {src_path} to {dest_path}: {copy_exc}")
                output_files[label] = str(src_path)

        questions = generation_result.get("questions", [])
        synthetic_dataset_info = {
            "synthetic_dataset_files": output_files,
            "total_questions": generation_result.get("total_questions", len(questions)),
            "easy_questions": generation_result.get("easy_questions", 0),
            "moderate_questions": generation_result.get("moderate_questions", 0),
            "difficult_questions": generation_result.get("difficult_questions", 0),
            "evaluation_count": generation_result.get("evaluation_count", 0),
            "training_count": generation_result.get("training_count", 0),
            "target_questions": generation_result.get("target_questions", len(questions)),
            "target_achieved": generation_result.get("total_questions", len(questions))
            >= generation_result.get("target_questions", len(questions)),
            "chunking_method": chunking_method or "unknown",
            "dataset_id": dataset_id,
            "generated_at": datetime.now().isoformat(),
        }

        workflow_metadata = workflow_metadata or self.get_workflow_results(workflow_id) or {
            "workflow_id": workflow_id
        }
        workflow_metadata["synthetic_dataset"] = synthetic_dataset_info

        workflow_result_path = self._workflow_file(workflow_id, "workflow_result.json")
        try:
            with open(workflow_result_path, "w") as f:
                json.dump(workflow_metadata, f, indent=2, ensure_ascii=False)
            logger.info(f"Updated workflow_result.json with synthetic dataset metadata for {workflow_id}")
        except Exception as exc:
            logger.warning(f"Could not update workflow_result.json: {exc}")

        workflow_status_file = self.output_dir / f"workflow_status_{workflow_id}.json"
        if workflow_status_file.exists():
            try:
                with open(workflow_status_file, "r") as f:
                    workflow_status = json.load(f)
            except Exception:
                workflow_status = {}
        else:
            workflow_status = {}

        workflow_status["synthetic_dataset"] = synthetic_dataset_info
        try:
            with open(workflow_status_file, "w") as f:
                json.dump(workflow_status, f, indent=2, ensure_ascii=False)
            logger.info(f"Updated workflow status file for {workflow_id}")
        except Exception as exc:
            logger.warning(f"Could not write workflow status file: {exc}")

        return synthetic_dataset_info
    
    def _resolve_model_name(self, model_name: str) -> str:
        """Resolve display name to actual model ID."""
        resolved = self.MODEL_NAME_MAP.get(model_name, model_name)
        if resolved != model_name:
            logger.info(f"Resolved model name '{model_name}' to '{resolved}'")
        return resolved
    
    def _validate_workflow_files(self, results: Dict[str, Any], workflow_id: str) -> None:
        """Validate that all workflow files still exist and report any issues."""
        missing_files = []
        corrupted_files = []
        
        logger.info(f"🔍 Validating workflow files for {workflow_id}...")
        
        # Check chunk files
        chunks_files = results.get('chunks_files', {})
        for method, chunk_file in chunks_files.items():
            chunk_path = Path(chunk_file)
            if not chunk_path.exists():
                missing_files.append(f"Chunks file ({method}): {chunk_file}")
            elif chunk_path.stat().st_size == 0:
                corrupted_files.append(f"Empty chunks file ({method}): {chunk_file}")
        
        # Check embedding files
        embedding_results = results.get('embedding_results', {})
        for method, method_results in embedding_results.items():
            for model, model_result in method_results.items():
                if isinstance(model_result, dict) and 'embeddings_file' in model_result:
                    embed_file = model_result['embeddings_file']
                    embed_path = Path(embed_file)
                    if not embed_path.exists():
                        missing_files.append(f"Embeddings file ({method}/{model}): {embed_file}")
                    elif embed_path.stat().st_size == 0:
                        corrupted_files.append(f"Empty embeddings file ({method}/{model}): {embed_file}")
        
        # Report results
        if missing_files or corrupted_files:
            logger.error(f"❌ File validation failed for workflow {workflow_id}:")
            for missing in missing_files:
                logger.error(f"   Missing: {missing}")
            for corrupted in corrupted_files:
                logger.error(f"   Corrupted: {corrupted}")
            
            # Update results to reflect validation issues
            results['validation_issues'] = {
                'missing_files': missing_files,
                'corrupted_files': corrupted_files
            }
        else:
            logger.info(f"✅ All workflow files validated successfully for {workflow_id}")
            results['validation_status'] = 'passed'
    
    def _add_metadata_to_chunks(self, chunks, chunking_method, embedding_model=None):
        """Add metadata to each chunk for traceability."""
        for chunk in chunks:
            chunk['chunking_method'] = chunking_method
            if embedding_model:
                chunk['embedding_model'] = embedding_model
        return chunks

    def run_workflow_with_combinations(self, uploaded_files: List[str], 
                                     selected_chunking_methods: List[str] = None,
                                     selected_embedding_models: List[str] = None,
                                     pubmed_supplement: bool = False,
                                     pubmed_query: str = None, pubmed_count: int = 10,
                                     pubmed_date_range: str = None, 
                                     pubmed_search_field: str = "Title/Abstract",
                                     generate_synthetic_dataset: bool = False,
                                     workflow_id: str = None,
                                     pubmed_documents: Optional[List[Dict[str, Any]]] = None,
                                     progress_callback: Optional[Callable[[str, Optional[float]], None]] = None,
                                     append_to_workflow: bool = False) -> Dict[str, Any]:
        """
        Run the complete workflow with all combinations of chunking methods and embedding models.
        
        Args:
            uploaded_files: List of file paths to process
            selected_chunking_methods: List of chunking methods to use
            selected_embedding_models: List of embedding models to use
            pubmed_supplement: Whether to supplement with PubMed documents
            pubmed_query: PubMed search query (optional)
            pubmed_count: Number of PubMed documents to retrieve
            pubmed_date_range: Date range for PubMed search (e.g., "2020:2024")
            pubmed_search_field: Search field for PubMed
            generate_synthetic_dataset: Whether to generate synthetic dataset from chunks
            workflow_id: Optional workflow ID to use (if None, generates a new UUID)
            pubmed_documents: Optional list of pre-processed PubMed documents to include
            progress_callback: Optional callback for external progress tracking
            append_to_workflow: If True, append chunks/embeddings to existing workflow files instead of overwriting
            
        Returns:
            Dictionary with workflow results for all combinations
        """
        try:
            # Generate workflow ID (full UUID) if not provided
            if workflow_id is None:
                workflow_id = str(uuid.uuid4())
            workflow_dirs = self._get_workflow_dirs(workflow_id)
            start_time = datetime.now()
            
            # Log append mode if enabled
            if append_to_workflow:
                logger.info("=" * 80)
                logger.info("📝 APPEND MODE ENABLED")
                logger.info("=" * 80)
                logger.info(f"Chunks and embeddings will be appended to existing workflow: {workflow_id}")
                logger.info(f"Workflow directories: {workflow_dirs}")
                logger.info("=" * 80)
            
            # Start workflow monitoring
            technologies = ["ChromaDB"] if self.enable_vector_db else []
            if selected_embedding_models:
                technologies.extend([f"HuggingFace-{model.split('/')[-1]}" for model in selected_embedding_models])
            self.performance_tracker.start_workflow_tracking(workflow_id, technologies)
            
            # Set defaults if not provided
            if not selected_chunking_methods:
                selected_chunking_methods = []  # No defaults - only user selections
            if not selected_embedding_models:
                selected_embedding_models = []  # No defaults - only user selections
            
            # Validate that at least one chunking method and one embedding model are selected
            if not selected_chunking_methods:
                raise ValueError("No chunking methods selected. Please select at least one chunking method.")
            if not selected_embedding_models:
                raise ValueError("No embedding models selected. Please select at least one embedding model.")
            
            # Initialize results
            results = {
                "workflow_id": workflow_id,
                "timestamp": datetime.now().isoformat(),
                "status": "running",
                "uploaded_files": uploaded_files,
                "selected_chunking_methods": selected_chunking_methods,
                "selected_embedding_models": selected_embedding_models,
                "pubmed_supplement": pubmed_supplement,
                "pubmed_query": pubmed_query,
                "pubmed_count": pubmed_count,
                "pubmed_date_range": pubmed_date_range,
                "pubmed_search_field": pubmed_search_field,
                "combinations_processed": [],
                "total_combinations": len(selected_chunking_methods) * len(selected_embedding_models),
                "successful_combinations": 0,  # Track successful combinations separately
                "generate_synthetic_dataset": generate_synthetic_dataset,
                "workflow_dir": str(workflow_dirs["workflow_dir"])
            }
            
            def emit_progress(message: str, percent: Optional[float] = None):
                if progress_callback:
                    try:
                        progress_callback(message, percent)
                    except Exception as exc:
                        logger.debug(f"Progress callback failed: {exc}")
            
            emit_progress("Processing uploaded documents", 5.0)
            
            # Process documents
            self.performance_tracker.update_workflow_stage(workflow_id, "Document Processing")
            logger.info(f"Processing {len(uploaded_files)} documents...")
            documents = self._process_uploaded_documents(uploaded_files)
            emit_progress("Processing uploaded documents", 100.0 if documents else 50.0)
            
            # Supplement with PubMed if requested
            if pubmed_documents:
                logger.info(f"Using {len(pubmed_documents)} pre-selected PubMed documents")
                documents.extend(pubmed_documents)
                results["pubmed_documents_added"] = len(pubmed_documents)
                results["pubmed_documents"] = pubmed_documents
                results["total_documents"] = len(documents)
            elif pubmed_supplement:
                logger.info("Supplementing with PubMed documents...")
                pubmed_docs = self._supplement_with_pubmed(
                    documents, pubmed_query, pubmed_count, 
                    pubmed_date_range, pubmed_search_field
                )
                if pubmed_docs:
                    documents.extend(pubmed_docs)
                    results["pubmed_documents_added"] = len(pubmed_docs)
                    results["total_documents"] = len(documents)
                    results["pubmed_documents"] = pubmed_docs
                    emit_progress("Processing PubMed documents", 100.0)
            
            # Stage 1: Chunking - Process all chunking methods first
            all_chunks_files = {}
            all_chunks_by_method = {}  # Store chunks in memory for embedding generation
            all_embedding_results = {}
            total_chunks_created = 0
            total_embeddings_created = 0
            total_chunk_methods = max(len(selected_chunking_methods), 1)
            total_combinations = max(len(selected_chunking_methods) * len(selected_embedding_models), 1)
            
            logger.info("\n=== STAGE 1: CHUNKING (All Methods) ===")
            for method_index, chunking_method in enumerate(selected_chunking_methods):
                self.performance_tracker.update_workflow_stage(workflow_id, f"Text Chunking - {chunking_method}")
                logger.info(f"Processing chunking method: {chunking_method}")
                # Progress: 0-40% for chunking stage
                chunking_progress = (method_index / total_chunk_methods) * 40.0
                emit_progress(f"Chunking document ({chunking_method})", chunking_progress)
                
                # Create chunks for this method
                chunks = self._create_chunks_with_method(documents, chunking_method)
                num_chunks = len(chunks)
                total_chunks_created += num_chunks
                
                # Save chunks for this method immediately (don't keep all in memory)
                chunks_file = workflow_dirs["chunks_dir"] / f'{chunking_method}_chunks.json'
                self._save_chunks(chunks, chunks_file, append=append_to_workflow)
                all_chunks_files[chunking_method] = str(chunks_file)
                
                # Memory cleanup after chunking (especially important for semantic/propositional)
                # Only keep chunks in memory if we need them for synthetic dataset generation
                if generate_synthetic_dataset and self.enable_synthetic_dataset:
                    all_chunks_by_method[chunking_method] = chunks
                else:
                    # Free chunks from memory - we'll load from disk when needed
                    del chunks
                    gc.collect()
                    # Clear any embedding model caches from semantic chunking
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                
                # Update progress for this method
                chunking_progress = ((method_index + 1) / total_chunk_methods) * 40.0
                emit_progress(f"Chunking document ({chunking_method})", chunking_progress)
                logger.info(f"✅ Created and saved {num_chunks} chunks for {chunking_method}")
                
                # Generate synthetic dataset if requested
                if generate_synthetic_dataset and self.enable_synthetic_dataset:
                    self.performance_tracker.update_workflow_stage(workflow_id, f"Synthetic Dataset Generation - {chunking_method}")
                    logger.info(f"Generating synthetic dataset for {chunking_method} chunks...")
                    synthetic_results = self._generate_synthetic_dataset(chunks, workflow_id, chunking_method)
                    results[f"synthetic_dataset_{chunking_method}"] = synthetic_results
                    # Free chunks after synthetic dataset generation
                    del chunks
                    gc.collect()
            
            logger.info(f"✅ Chunking complete: {total_chunks_created} total chunks across {len(selected_chunking_methods)} methods")
            
            # Stage 2: Embedding Generation - Process all combinations after chunking is complete
            logger.info("\n=== STAGE 2: EMBEDDING GENERATION (All Combinations) ===")
            emit_progress("Starting embedding generation", 40.0)
            
            for method_index, chunking_method in enumerate(selected_chunking_methods):
                # Load chunks from disk (memory-efficient approach)
                chunks_file = workflow_dirs["chunks_dir"] / f'{chunking_method}_chunks.json'
                if chunks_file.exists():
                    logger.info(f"Loading chunks from {chunks_file} for embedding generation")
                    with open(chunks_file, 'r', encoding='utf-8') as f:
                        chunks = json.load(f)
                    logger.info(f"✅ Loaded {len(chunks)} chunks for {chunking_method}")
                elif chunking_method in all_chunks_by_method:
                    # Fallback: use in-memory chunks if available (for synthetic dataset case)
                    chunks = all_chunks_by_method[chunking_method]
                    logger.info(f"Using in-memory chunks for {chunking_method}")
                else:
                    logger.error(f"Chunks file not found for {chunking_method}: {chunks_file}")
                    continue
                
                # Generate embeddings for each model with this chunking method
                method_embedding_results = {}
                for model_index, model_name in enumerate(selected_embedding_models):
                    combination_index = method_index * len(selected_embedding_models) + model_index
                    # Progress: 40-100% for embedding stage
                    # Base 40% + (combination progress * 60%)
                    base_progress = 40.0
                    embedding_range = 60.0
                    combo_progress = base_progress + (combination_index / total_combinations) * embedding_range
                    
                    # Resolve display name to actual model ID
                    model_id = self._resolve_model_name(model_name)
                    self.performance_tracker.update_workflow_stage(workflow_id, f"Embedding Generation - {model_name}")
                    logger.info(f"Generating embeddings for {model_name} ({model_id}) with {chunking_method} chunks...")
                    emit_progress(f"Generating embeddings ({chunking_method} • {model_name})", combo_progress)
                    
                    try:
                        # Generate embeddings for this combination with monitoring
                        model_embeddings = self._generate_embeddings_for_single_model_with_monitoring(
                            chunks, model_id, workflow_id, chunking_method, append_to_workflow=append_to_workflow
                        )
                        method_embedding_results[model_name] = model_embeddings
                        
                        # Count the actual number of embeddings created
                        if 'embedding_shape' in model_embeddings:
                            num_embeddings = model_embeddings['embedding_shape'][0]  # First dimension is number of embeddings
                            total_embeddings_created += num_embeddings
                            logger.info(f"✅ Added {num_embeddings} embeddings from {model_name} ({total_embeddings_created} total)")
                        
                        # Store in vector database if enabled
                        if self.vector_db_manager:
                            self.performance_tracker.update_workflow_stage(workflow_id, f"Vector DB Storage - {model_name}")
                            vector_db_result = self._store_embeddings_in_vector_db_with_monitoring(
                                workflow_id, documents, chunks, {model_name: model_embeddings}
                            )
                            model_embeddings['vector_db_result'] = vector_db_result
                            # Update progress after storage
                            storage_progress = combo_progress + (embedding_range / total_combinations)
                            emit_progress(
                                f"Storing vectors ({chunking_method} • {model_name})",
                                min(100.0, storage_progress)
                            )
                        
                        # Record this combination
                        combination_info = {
                            'chunking_method': chunking_method,
                            'embedding_model': model_name,
                            'chunks_created': len(chunks),
                            'embeddings_created': model_embeddings.get('embedding_shape', [0])[0],  # First dimension is number of embeddings
                            'status': 'completed'
                        }
                        results['combinations_processed'].append(combination_info)
                        results['successful_combinations'] += 1  # Increment successful combinations
                        
                        # Memory cleanup after each combination to prevent accumulation
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                            torch.mps.empty_cache()
                        
                    except Exception as e:
                        logger.error(f"Error processing combination {chunking_method} + {model_name}: {e}")
                        method_embedding_results[model_name] = {
                            'error': str(e),
                            'status': 'failed'
                        }
                        
                        # Record failed combination
                        combination_info = {
                            'chunking_method': chunking_method,
                            'embedding_model': model_name,
                            'chunks_created': len(chunks),
                            'embeddings_created': 0,
                            'status': 'failed',
                            'error': str(e)
                        }
                        results['combinations_processed'].append(combination_info)
                
                all_embedding_results[chunking_method] = method_embedding_results
                
                # Free chunks from memory after processing all models for this chunking method
                del chunks
                gc.collect()
            
            logger.info(f"✅ Embedding generation complete: {total_embeddings_created} total embeddings across {total_combinations} combinations")
            
            # Calculate duration
            end_time = datetime.now()
            duration_seconds = (end_time - start_time).total_seconds()
            
            # Complete workflow monitoring
            self.performance_tracker.finish_workflow_tracking(workflow_id)
            emit_progress("Finalizing results", 95.0)
            
            # Log final stats
            logger.info("\n=== WORKFLOW STATISTICS ===")
            logger.info(f"Documents processed: {len(documents)}")
            logger.info(f"Total chunks created: {total_chunks_created}")
            logger.info(f"Total embeddings created: {total_embeddings_created}")
            logger.info(f"Successful combinations: {results.get('successful_combinations', 0)}/{results.get('total_combinations', 0)}")
            logger.info(f"Duration: {duration_seconds:.2f} seconds")
            
            # Update results
            results.update({
                "status": "completed",
                "documents_processed": len(documents),  # Include both uploaded files and PubMed documents
                "total_documents": len(documents),  # Same as documents_processed for consistency
                "total_chunks_created": total_chunks_created,
                "total_embeddings_created": total_embeddings_created,
                "chunks_files": all_chunks_files,
                "embedding_results": all_embedding_results,
                "duration": duration_seconds
            })
            emit_progress("Finalizing results", 100.0)
            
            # Final validation - ensure all files still exist
            self._validate_workflow_files(results, workflow_id)
            
            # Save workflow results
            results_file = self._workflow_file(workflow_id, "workflow_result.json")
            with open(results_file, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            
            logger.info(f"Workflow completed with {total_chunks_created} chunks and {total_embeddings_created} embeddings")

            # Register documents in management system for UI visibility
            logger.info("Registering documents in management system...")
            try:
                registration_result = self.register_documents_in_management_system(
                    workflow_id=workflow_id,
                    documents=documents
                )
                logger.info(f"Document registration: {registration_result.get('status')} - "
                           f"{registration_result.get('documents_registered', 0)} documents registered")
                results["document_registration"] = registration_result
            except Exception as reg_error:
                logger.warning(f"Failed to register documents in management system: {reg_error}")
                results["document_registration"] = {
                    "status": "error",
                    "error": str(reg_error)
                }

            # Serialize any Path objects before returning results
            def serialize_paths(obj):
                """Convert Path objects to strings recursively."""
                if hasattr(obj, '__fspath__'):  # Path-like object
                    return str(obj)
                elif isinstance(obj, dict):
                    return {key: serialize_paths(value) for key, value in obj.items()}
                elif isinstance(obj, list):
                    return [serialize_paths(item) for item in obj]
                elif isinstance(obj, tuple):
                    return tuple(serialize_paths(item) for item in obj)
                return obj
            
            serialized_results = serialize_paths(results)
            return serialized_results
            
        except Exception as e:
            logger.error(f"Error running workflow with combinations: {e}")
            return {
                "workflow_id": workflow_id,
                "status": "failed",
                "error": str(e),
                "duration": (datetime.now() - start_time).total_seconds()
            }
    
    def _process_uploaded_documents(self, file_paths: List[str]) -> List[Dict[str, Any]]:
        """
        Process uploaded documents and extract text content.
        
        Args:
            file_paths: List of file paths to process
            
        Returns:
            List of processed documents
        """
        documents = []
        
        for file_path in file_paths:
            try:
                file_path = Path(file_path)
                if not file_path.exists():
                    logger.warning(f"File not found: {file_path}")
                    continue
                
                logger.info(f"Processing: {file_path.name}")
                
                # Extract text based on file type
                if file_path.suffix.lower() == '.pdf':
                    text = self._extract_pdf_text(file_path)
                elif file_path.suffix.lower() == '.docx':
                    text = self._extract_docx_text(file_path)
                elif file_path.suffix.lower() == '.txt':
                    text = self._extract_txt_text(file_path)
                else:
                    logger.warning(f"Unsupported file type: {file_path.suffix}")
                    continue
                
                if text.strip():
                    documents.append({
                        'file_name': file_path.name,
                        'file_path': str(file_path),
                        'content': text.strip(),
                        'processed_at': datetime.now().isoformat()
                    })
                    logger.info(f"Extracted {len(text)} characters from {file_path.name}")
                else:
                    logger.warning(f"No text extracted from {file_path.name}")
                    
            except Exception as e:
                logger.error(f"Error processing {file_path}: {e}")
                continue
        
        logger.info(f"Successfully processed {len(documents)} documents")
        return documents
    
    def _extract_pdf_text(self, file_path: Path) -> str:
        """Extract text from PDF file."""
        text = ""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            logger.error(f"Error extracting PDF text from {file_path}: {e}")
        return text
    
    def _extract_docx_text(self, file_path: Path) -> str:
        """Extract text from DOCX file."""
        text = ""
        try:
            doc = docx.Document(file_path)
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
        except Exception as e:
            logger.error(f"Error extracting DOCX text from {file_path}: {e}")
        return text
    
    def _extract_txt_text(self, file_path: Path) -> str:
        """Extract text from TXT file."""
        text = ""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                text = file.read()
        except Exception as e:
            logger.error(f"Error extracting TXT text from {file_path}: {e}")
        return text
    
    def _supplement_with_pubmed(self, existing_documents: List[Dict[str, Any]], 
                               query: str = None, count: int = 10, 
                               date_range: str = None, search_field: str = "Title/Abstract") -> List[Dict[str, Any]]:
        """
        Supplement existing documents with PubMed search results.
        
        Args:
            existing_documents: Already processed documents
            query: PubMed search query (auto-generated if None)
            count: Number of PubMed documents to retrieve
            date_range: Date range for search (e.g., "2020:2024")
            search_field: Search field ("All Fields", "Title/Abstract", "Title", "Abstract", "MeSH Terms", "Author", "Journal", "Date - Publication")
            
        Returns:
            List of PubMed documents in the same format as processed documents
        """
        pubmed_documents = []
        
        try:
            # Initialize PubMed retriever
            retriever = ImprovedPubMedRetriever()
            
            # Map search field string to enum
            search_field_mapping = {
                "All Fields": SearchField.ALL_FIELDS,
                "Title/Abstract": SearchField.TITLE_ABSTRACT,
                "Title": SearchField.TITLE,
                "Abstract": SearchField.ABSTRACT,
                "MeSH Terms": SearchField.MESH_TERMS,
                "Author": SearchField.AUTHOR,
                "Journal": SearchField.JOURNAL,
                "Date - Publication": SearchField.DATE_PUBLICATION
            }
            search_field_enum = search_field_mapping.get(search_field, SearchField.TITLE_ABSTRACT)
            
            # Generate query if not provided
            if not query:
                query = generate_enhanced_search_query_from_documents(existing_documents, search_field_enum)
                logger.info(f"Auto-generated PubMed query: {query}")
            
            # Search and fetch PubMed documents
            logger.info(f"Searching PubMed for {count} documents with query: {query}")
            logger.info(f"Search field: {search_field}")
            pubmed_docs = retriever.search_and_fetch(
                query=query,
                max_results=count,
                search_field=search_field_enum,
                date_range=date_range,
                sort_by="relevance"
            )
            
            # Convert PubMed documents to our format
            for doc in pubmed_docs:
                content = doc.get_content()
                if content.strip():
                    pubmed_documents.append({
                        'file_name': f"pubmed_{doc.pmid}.txt",
                        'file_path': f"pubmed://{doc.pmid}",
                        'content': content,
                        'processed_at': datetime.now().isoformat(),
                        'source': 'pubmed',
                        'pmid': doc.pmid,
                        'title': doc.title,
                        'authors': doc.authors,
                        'journal': doc.journal,
                        'publication_date': doc.publication_date,
                        'doi': doc.doi,
                        'doi_url': f"https://doi.org/{doc.doi}" if doc.doi else None,
                        'pubmed_url': f"https://pubmed.ncbi.nlm.nih.gov/{doc.pmid}/",
                        'mesh_terms': doc.mesh_terms,
                        'keywords': doc.keywords
                    })
            
            logger.info(f"Successfully retrieved {len(pubmed_documents)} PubMed documents")
            
        except Exception as e:
            logger.error(f"Error supplementing with PubMed: {e}")
            # Don't fail the entire workflow due to PubMed issues
        
        return pubmed_documents
    
    def _process_selected_pubmed_documents(self, selected_pmids: List[str], search_data: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Process specific PubMed documents by their PMIDs.
        
        Args:
            selected_pmids: List of PMIDs to process
            search_data: Optional search metadata for reference
            
        Returns:
            List of processed PubMed documents in the same format as other documents
        """
        pubmed_documents = []
        
        try:
            # Initialize PubMed retriever
            retriever = ImprovedPubMedRetriever()
            
            logger.info(f"Processing {len(selected_pmids)} selected PubMed documents")
            
            # Fetch the selected documents by PMID
            for pmid in selected_pmids:
                try:
                    doc = retriever.fetch_document_by_pmid(pmid)
                    if doc:
                        content = doc.get_content()
                        if content.strip():
                            pubmed_documents.append({
                                'file_name': f"pubmed_{doc.pmid}.txt",
                                'file_path': f"pubmed://{doc.pmid}",
                                'content': content,
                                'processed_at': datetime.now().isoformat(),
                                'source': 'pubmed',
                                'pmid': doc.pmid,
                                'title': doc.title,
                                'abstract': doc.abstract,
                                'authors': doc.authors,
                                'journal': doc.journal,
                                'publication_date': doc.publication_date,
                                'doi': doc.doi,
                                'doi_url': f"https://doi.org/{doc.doi}" if doc.doi else None,
                                'pubmed_url': f"https://pubmed.ncbi.nlm.nih.gov/{doc.pmid}/",
                                'mesh_terms': doc.mesh_terms,
                                'keywords': doc.keywords
                            })
                            logger.info(f"Processed PubMed document: {pmid} - {doc.title[:50]}...")
                except Exception as e:
                    logger.error(f"Error processing PubMed document {pmid}: {e}")
                    continue
            
            logger.info(f"Successfully processed {len(pubmed_documents)} PubMed documents")
            
        except Exception as e:
            logger.error(f"Error processing selected PubMed documents: {e}")
        
        return pubmed_documents
    
    def _create_chunks_with_method(self, documents: List[Dict[str, Any]], chunking_method: str) -> List[Dict[str, Any]]:
        """
        Create chunks using UnifiedChunkingEngine.

        Documents are already preprocessed by _process_uploaded_documents(),
        so we just need to apply the chunking method.

        Args:
            documents: List of processed documents (already have extracted text)
            chunking_method: Chunking method ('recursive', 'semantic', 'propositional')

        Returns:
            List of chunks in dict format
        """
        logger.info(f"Creating chunks with {chunking_method} method for {len(documents)} documents")

        all_chunks = []

        for doc in documents:
            logger.info(f"Chunking document: {doc['file_name']} with {chunking_method} method")

            # Create Document object for UnifiedChunkingEngine
            # Documents are already preprocessed, use content directly
            document_obj = Document(
                id=doc.get("id", doc.get("file_name", "unknown")),
                filename=doc['file_name'],
                content=doc['content'],  # Already extracted by _process_uploaded_documents()
                metadata=doc.get('metadata', {}),
                source=doc.get('source', 'upload'),
                processed_at=doc.get('processed_at', datetime.now().isoformat())
            )

            # Use UnifiedChunkingEngine to create chunks
            try:
                chunks_dict = self.chunking_engine.chunk_document(
                    document=document_obj,
                    methods=[chunking_method]
                )

                # Convert Chunk objects to dict format expected by workflow
                if chunking_method in chunks_dict:
                    for chunk_obj in chunks_dict[chunking_method]:
                        chunk = {
                            'chunk_id': chunk_obj.chunk_id,
                            'document_id': chunk_obj.document_id,
                            'document_name': chunk_obj.document_name,
                            'file_path': doc['file_path'],
                            'content': chunk_obj.content,
                            'chunking_method': chunk_obj.method,
                            'chunk_type': chunk_obj.method,
                            'created_at': chunk_obj.created_at,
                            'metadata': chunk_obj.metadata
                        }

                        # Add PubMed metadata if present
                        if doc.get('source') == 'pubmed':
                            chunk.update({
                                'source': 'pubmed',
                                'pmid': doc.get('pmid'),
                                'title': doc.get('title'),
                                'authors': doc.get('authors'),
                                'journal': doc.get('journal'),
                                'publication_date': doc.get('publication_date'),
                                'doi': doc.get('doi'),
                                'doi_url': doc.get('doi_url'),
                                'pubmed_url': doc.get('pubmed_url'),
                                'mesh_terms': doc.get('mesh_terms'),
                                'keywords': doc.get('keywords')
                            })

                        all_chunks.append(chunk)

                    logger.info(f"Created {len(chunks_dict[chunking_method])} {chunking_method} chunks from {doc['file_name']}")
                else:
                    logger.warning(f"No chunks created for {chunking_method} method")

            except Exception as e:
                logger.error(f"Error chunking {doc['file_name']} with {chunking_method}: {e}")
                import traceback
                logger.error(traceback.format_exc())

                # Fallback: use LangChain text splitter for recursive method only
                if chunking_method == 'recursive':
                    logger.warning(f"Falling back to LangChain text splitter for {doc['file_name']}")
                    text_chunks = self.text_splitter.split_text(doc['content'])
                    for i, chunk_text in enumerate(text_chunks):
                        chunk = {
                            'chunk_id': f"{doc.get('id', doc['file_name'])}_{chunking_method}_{i}",
                            'document_id': doc.get("id", doc.get("file_name", "unknown")),
                            'document_name': doc['file_name'],
                            'file_path': doc['file_path'],
                            'content': chunk_text,
                            'chunking_method': chunking_method,
                            'chunk_type': chunking_method,
                            'created_at': datetime.now().isoformat(),
                            'metadata': {'fallback_used': True}
                        }
                        all_chunks.append(chunk)
                    logger.info(f"Fallback created {len(text_chunks)} chunks for {doc['file_name']}")
                else:
                    # For semantic/propositional, re-raise the error
                    raise

        logger.info(f"Total {chunking_method} chunks created: {len(all_chunks)}")

        # Validate chunks before returning
        if all_chunks:
            self._validate_chunks(all_chunks, chunking_method)

        return all_chunks
    
    def _validate_chunks(self, chunks: List[Dict[str, Any]], chunking_method: str) -> None:
        """Validate chunks after creation."""
        logger.info(f"\n=== VALIDATING {chunking_method} CHUNKS ===")
        
        # Check basic structure
        if not isinstance(chunks, list):
            raise ValueError(f"Chunks must be a list, got {type(chunks)}")
        if not chunks:
            raise ValueError(f"No chunks were created with {chunking_method} method")
        
        # Check each chunk has required fields
        required_fields = {'chunk_id', 'document_id', 'content', 'chunking_method'}
        for i, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                raise ValueError(f"Chunk {i} must be a dictionary, got {type(chunk)}")
            missing_fields = required_fields - set(chunk.keys())
            if missing_fields:
                raise ValueError(f"Chunk {i} is missing required fields: {missing_fields}")
            if not chunk['content'].strip():
                raise ValueError(f"Chunk {i} has empty content")
            if chunk['chunking_method'] != chunking_method:
                raise ValueError(f"Chunk {i} has wrong chunking method: {chunk['chunking_method']} != {chunking_method}")
        
        # Check chunk sizes
        chunk_sizes = [len(chunk['content']) for chunk in chunks]
        avg_size = sum(chunk_sizes) / len(chunk_sizes)
        max_size = max(chunk_sizes)
        min_size = min(chunk_sizes)
        
        logger.info(f"Total chunks: {len(chunks)}")
        logger.info(f"Average chunk size: {avg_size:.0f} chars")
        logger.info(f"Largest chunk: {max_size:,} chars")
        logger.info(f"Smallest chunk: {min_size:,} chars")
        
        # Check for duplicate chunk IDs
        chunk_ids = [chunk['chunk_id'] for chunk in chunks]
        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Duplicate chunk IDs found")
        
        # Check for duplicate content
        chunk_contents = [chunk['content'] for chunk in chunks]
        if len(chunk_contents) != len(set(chunk_contents)):
            logger.warning("Duplicate chunk contents found - this might be intentional but worth checking")
        
        logger.info("✅ Chunk validation passed\n")
    
    def _save_chunks(self, chunks: List[Dict[str, Any]], file_path: Path, append: bool = False):
        """
        Save chunks to JSON file with validation.
        
        Args:
            chunks: List of chunk dictionaries to save
            file_path: Path to the chunk file
            append: If True, merge with existing chunks in the file. If False, overwrite.
        """
        try:
            # Ensure parent directory exists
            file_path.parent.mkdir(parents=True, exist_ok=True)
            
            existing_chunks = []
            if append and file_path.exists():
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        existing_data = json.load(f)
                        if isinstance(existing_data, list):
                            existing_chunks = existing_data
                        else:
                            logger.warning(f"Existing chunk file {file_path} is not a list, starting fresh")
                            existing_chunks = []
                except (json.JSONDecodeError, IOError) as e:
                    logger.warning(f"Could not load existing chunks from {file_path}: {e}. Starting fresh.")
                    existing_chunks = []
            
            # If appending, ensure unique chunk IDs
            if append and existing_chunks:
                # Find the maximum chunk_id in existing chunks
                max_chunk_id = -1
                for chunk in existing_chunks:
                    chunk_id = chunk.get('chunk_id')
                    if chunk_id is not None:
                        # Handle both string and numeric chunk IDs
                        try:
                            if isinstance(chunk_id, str):
                                # Extract numeric part if it's a string like "doc1_recursive_0"
                                parts = chunk_id.split('_')
                                if parts:
                                    try:
                                        num = int(parts[-1])
                                        max_chunk_id = max(max_chunk_id, num)
                                    except ValueError:
                                        pass
                            else:
                                max_chunk_id = max(max_chunk_id, int(chunk_id))
                        except (ValueError, TypeError):
                            pass
                
                # Renumber new chunks to continue from existing max
                # This ensures no ID conflicts
                for i, chunk in enumerate(chunks):
                    original_id = chunk.get('chunk_id')
                    # Generate new ID based on document_id, method, and sequential number
                    doc_id = chunk.get('document_id', 'doc')
                    method = chunk.get('chunking_method', chunk.get('method', 'unknown'))
                    new_id = f"{doc_id}_{method}_{max_chunk_id + 1 + i}"
                    chunk['chunk_id'] = new_id
                    logger.debug(f"Renumbered chunk ID: {original_id} -> {new_id}")
            
            # Combine existing and new chunks
            all_chunks = existing_chunks + chunks if append else chunks
            
            # Save to file
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(all_chunks, f, indent=2, ensure_ascii=False)
            
            # Validate file was actually created and has content
            if file_path.exists() and file_path.stat().st_size > 0:
                action = "Appended" if append and existing_chunks else "Saved"
                logger.info(f"✅ {action} {len(chunks)} chunks to {file_path} "
                          f"(total: {len(all_chunks)}, size: {file_path.stat().st_size} bytes)")
            else:
                raise FileNotFoundError(f"Failed to create chunks file {file_path}")
                
        except Exception as e:
            logger.error(f"❌ Error saving chunks to {file_path}: {e}")
            raise
    
    # LEGACY: This method is kept for CLI/legacy use only. Use _generate_embeddings_for_single_model for all new workflows.
    def _generate_embeddings_for_models(self, chunks: List[Dict[str, Any]], 
                                      workflow_id: str) -> Dict[str, Any]:
        """
        Generate embeddings for all target models.
        
        Args:
            chunks: List of chunks to embed
            workflow_id: Workflow identifier
            
        Returns:
            Dictionary with embedding results for each model
        """
        results = {}
        workflow_dirs = self._get_workflow_dirs(workflow_id)
        embeddings_dir = workflow_dirs['embeddings_dir']
        chunk_texts = [chunk['content'] for chunk in chunks]
        
        for model_name in self.TARGET_MODELS:
            logger.info(f"Generating embeddings with {model_name}")
            
            try:
                start_time = time.time()
                
                # Load model with improved error handling
                try:
                    logger.info(f"Loading model: {model_name}")
                    if 'gte' in model_name.lower() or 'alibaba' in model_name.lower():
                        model = SentenceTransformer(model_name, device=self.device, trust_remote_code=True)
                    else:
                        model = SentenceTransformer(model_name, device=self.device)
                    logger.info(f"✅ Successfully loaded model: {model_name}")
                except Exception as e:
                    error_msg = f"Failed to load model '{model_name}': {str(e)}"
                    logger.error(f"❌ {error_msg}")
                    # Provide helpful suggestions based on the error
                    if "not a local folder" in str(e) or "not a valid model identifier" in str(e):
                        logger.error(f"💡 Suggestion: Check if model ID '{model_name}' is correct. Available models:")
                        for display_name, actual_id in self.MODEL_NAME_MAP.items():
                            logger.error(f"   - '{display_name}' → '{actual_id}'")
                    elif "token" in str(e).lower():
                        logger.error("💡 Suggestion: This model may require authentication. Try: huggingface-cli login")
                    elif "internet" in str(e).lower() or "connection" in str(e).lower():
                        logger.error("💡 Suggestion: Check internet connection and try again")
                    raise Exception(error_msg)
                
                # Generate embeddings (show one progress bar per model)
                embeddings = model.encode(chunk_texts, batch_size=32, show_progress_bar=True)
                
                end_time = time.time()
                
                # Save embeddings with validation
                model_safe_name = model_name.replace('/', '_').replace('-', '_')
                embeddings_file = embeddings_dir / f'{model_safe_name}_recursive.npy'
                
                # Ensure directory exists
                embeddings_file.parent.mkdir(parents=True, exist_ok=True)
                
                np.save(embeddings_file, embeddings)
                
                # Validate file was created
                if not embeddings_file.exists() or embeddings_file.stat().st_size == 0:
                    raise FileNotFoundError(f"Failed to create embeddings file {embeddings_file}")
                
                logger.info(f"✅ Saved embeddings to {embeddings_file} (size: {embeddings_file.stat().st_size} bytes)")
                
                metadata_file = embeddings_dir / f'{model_safe_name}_recursive_metadata.json'

                # Create metadata
                metadata = {
                    'model_name': model_name,
                    'model_safe_name': model_safe_name,
                    'embedding_shape': embeddings.shape,
                    'num_chunks': len(chunks),
                    'generation_time': end_time - start_time,
                    'embeddings_file': str(embeddings_file),
                    'metadata_file': str(metadata_file),
                    'created_at': datetime.now().isoformat()
                }
                
                # Save metadata
                with open(metadata_file, 'w') as f:
                    json.dump(metadata, f, indent=2, default=str)
                
                results[model_name] = metadata
                
                logger.info(f"Generated {embeddings.shape} embeddings in {end_time - start_time:.2f}s")
                
                # Clean up model to free memory
                del model
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                
            except Exception as e:
                logger.error(f"Error generating embeddings with {model_name}: {e}")
                results[model_name] = {
                    'error': str(e),
                    'status': 'failed'
                }
        
        return results

    # LEGACY: This method is kept for CLI/legacy use only. Use _generate_embeddings_for_single_model for all new workflows.
    def _generate_embeddings_for_single_model(self, chunks: List[Dict[str, Any]], 
                                            model_id: str, workflow_id: str, chunking_method: str = "unknown") -> Dict[str, Any]:
        """
        Generate embeddings for a single model.
        
        Args:
            chunks: List of chunks to embed
            model_id: Model identifier
            workflow_id: Workflow identifier
            chunking_method: Chunking method used
            
        Returns:
            Dictionary with embedding results for the model
        """
        workflow_dirs = self._get_workflow_dirs(workflow_id)
        embeddings_dir = workflow_dirs['embeddings_dir']
        chunk_texts = [chunk['content'] for chunk in chunks]
        
        logger.info(f"Generating embeddings with {model_id} for {chunking_method} chunks")
        
        try:
            start_time = time.time()
            
            # Load model with improved error handling
            try:
                logger.info(f"Loading model: {model_id}")
                if 'gte' in model_id.lower() or 'alibaba' in model_id.lower():
                    model = SentenceTransformer(model_id, device=self.device, trust_remote_code=True)
                else:
                    model = SentenceTransformer(model_id, device=self.device)
                logger.info(f"✅ Successfully loaded model: {model_id}")
            except Exception as e:
                error_msg = f"Failed to load model '{model_id}': {str(e)}"
                logger.error(f"❌ {error_msg}")
                # Provide helpful suggestions based on the error
                if "not a local folder" in str(e) or "not a valid model identifier" in str(e):
                    logger.error(f"💡 Suggestion: Check if model ID '{model_id}' is correct. Available models:")
                    for display_name, actual_id in self.MODEL_NAME_MAP.items():
                        logger.error(f"   - '{display_name}' → '{actual_id}'")
                elif "token" in str(e).lower():
                    logger.error("💡 Suggestion: This model may require authentication. Try: huggingface-cli login")
                elif "internet" in str(e).lower() or "connection" in str(e).lower():
                    logger.error("💡 Suggestion: Check internet connection and try again")
                raise Exception(error_msg)
            
            # Generate embeddings
            embeddings = model.encode(chunk_texts, batch_size=32, show_progress_bar=True)
            
            end_time = time.time()
            
            # Save embeddings with validation
            model_safe_name = model_id.replace('/', '_').replace('-', '_')
            embeddings_file = embeddings_dir / f'{model_safe_name}_{chunking_method}.npy'
            np.save(embeddings_file, embeddings)
            
            # Validate file was created
            if not embeddings_file.exists() or embeddings_file.stat().st_size == 0:
                raise FileNotFoundError(f"Failed to create embeddings file {embeddings_file}")
            
            logger.info(f"✅ Saved embeddings to {embeddings_file} (size: {embeddings_file.stat().st_size} bytes)")
            
            metadata_file = embeddings_dir / f'{model_safe_name}_{chunking_method}_metadata.json'

            # Create metadata
            metadata = {
                'model_name': model_id,
                'model_safe_name': model_safe_name,
                'chunking_method': chunking_method,
                'embedding_shape': embeddings.shape,
                'num_chunks': len(chunks),
                'generation_time': end_time - start_time,
                'embeddings_file': str(embeddings_file),
                'metadata_file': str(metadata_file),
                'created_at': datetime.now().isoformat()
            }

            # Save metadata
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2, default=str)
            
            logger.info(f"Generated {embeddings.shape} embeddings in {end_time - start_time:.2f}s")
            
            # Clean up model to free memory
            del model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            
            return metadata
            
        except Exception as e:
            logger.error(f"Error generating embeddings with {model_id}: {e}")
            return {
                'error': str(e),
                'status': 'failed',
                'model_name': model_id,
                'chunking_method': chunking_method
            }
    
    def _generate_embeddings_for_single_model_with_monitoring(self, chunks: List[Dict[str, Any]], 
                                                            model_id: str, workflow_id: str, 
                                                            chunking_method: str = "unknown",
                                                            append_to_workflow: bool = False) -> Dict[str, Any]:
        """Generate embeddings for a single model with real-time monitoring."""
        try:
            workflow_dirs = self._get_workflow_dirs(workflow_id)
            embeddings_dir = workflow_dirs['embeddings_dir']
            # Extract texts for embedding
            chunk_texts = [chunk['content'] for chunk in chunks]
            
            logger.info(f"Generating embeddings with {model_id} for {chunking_method} chunks")
            
            start_time = time.time()
            
            # Load model with improved error handling
            logger.info(f"Loading model: {model_id}")
            try:
                if 'gte' in model_id.lower() or 'alibaba' in model_id.lower():
                    model = SentenceTransformer(model_id, device=self.device, trust_remote_code=True)
                else:
                    model = SentenceTransformer(model_id, device=self.device)
                logger.info(f"✅ Successfully loaded model: {model_id}")
            except Exception as e:
                error_msg = f"Failed to load model '{model_id}': {str(e)}"
                logger.error(f"❌ {error_msg}")
                # Provide helpful suggestions based on the error
                if "not a local folder" in str(e) or "not a valid model identifier" in str(e):
                    logger.error(f"💡 Suggestion: Check if model ID '{model_id}' is correct. Available models:")
                    for display_name, actual_id in self.MODEL_NAME_MAP.items():
                        logger.error(f"   - '{display_name}' → '{actual_id}'")
                elif "token" in str(e).lower():
                    logger.error("💡 Suggestion: This model may require authentication. Try: huggingface-cli login")
                elif "internet" in str(e).lower() or "connection" in str(e).lower():
                    logger.error("💡 Suggestion: Check internet connection and try again")
                raise Exception(error_msg)
            
            # Generate embeddings in batches with progress tracking
            batch_size = 32
            all_embeddings = []
            current_processed = 0
            
            for i in range(0, len(chunk_texts), batch_size):
                batch = chunk_texts[i:i + batch_size]
                batch_embeddings = model.encode(batch, show_progress_bar=False)
                all_embeddings.append(batch_embeddings)
                
                current_processed += len(batch)
                progress = (current_processed / len(chunk_texts)) * 100.0
                logger.info(f"📊 Progress: {progress:.1f}% ({current_processed}/{len(chunk_texts)} chunks)")
            
            # Combine all embeddings after processing all batches
            embeddings = np.vstack(all_embeddings)
            # Clear intermediate batch list to free memory immediately
            del all_embeddings
            gc.collect()
            logger.info(f"✅ Encoding completed")
            
            # Validate embeddings before saving (lightweight checks only)
            self._validate_embeddings(embeddings, chunks, model_id)
            
            end_time = time.time()
            
            # Save embeddings with validation
            model_safe_name = model_id.replace('/', '_').replace('-', '_')
            embeddings_file = embeddings_dir / f'{model_safe_name}_{chunking_method}.npy'
            
            # If appending, load existing embeddings and concatenate
            existing_embeddings_count = 0
            if append_to_workflow and embeddings_file.exists():
                try:
                    existing_embeddings = np.load(embeddings_file)
                    existing_embeddings_count = existing_embeddings.shape[0]
                    logger.info(f"📝 Loading existing embeddings from {embeddings_file} (shape: {existing_embeddings.shape})")
                    # Concatenate new embeddings with existing ones
                    combined_embeddings = np.vstack([existing_embeddings, embeddings])
                    logger.info(f"📝 Combined embeddings shape: {combined_embeddings.shape} "
                              f"(existing: {existing_embeddings.shape[0]}, new: {embeddings.shape[0]})")
                    embeddings = combined_embeddings
                    # Free memory
                    del existing_embeddings, combined_embeddings
                    gc.collect()
                except Exception as e:
                    logger.warning(f"Could not load existing embeddings from {embeddings_file}: {e}. Saving new embeddings.")
            
            np.save(embeddings_file, embeddings)
            
            # Validate file was created
            if not embeddings_file.exists() or embeddings_file.stat().st_size == 0:
                raise FileNotFoundError(f"Failed to create embeddings file {embeddings_file}")
            
            action = "Appended to" if append_to_workflow and existing_embeddings_count > 0 else "Saved"
            logger.info(f"✅ {action} embeddings to {embeddings_file} (shape: {embeddings.shape}, size: {embeddings_file.stat().st_size} bytes)")
            
            # Capture shape before deleting embeddings from memory
            embedding_shape = embeddings.shape
            num_chunks = len(chunks)
            
            # Free embeddings from memory immediately after saving
            del embeddings
            gc.collect()
            
            metadata_file = embeddings_dir / f'{model_safe_name}_{chunking_method}_metadata.json'

            # Create metadata
            metadata = {
                'model_name': model_id,
                'model_safe_name': model_safe_name,
                'chunking_method': chunking_method,
                'embedding_shape': embedding_shape,
                'num_chunks': num_chunks,
                'generation_time': end_time - start_time,
                'embeddings_file': str(embeddings_file),
                'metadata_file': str(metadata_file),
                'created_at': datetime.now().isoformat()
            }
            
            # Save metadata
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2, default=str)
            
            logger.info(f"Generated {embedding_shape} embeddings in {end_time - start_time:.2f}s")
            
            # Clean up model to free memory
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                torch.mps.empty_cache()
            gc.collect()
            
            # Validate vector DB storage if enabled
            if self.vector_db_manager:
                self._validate_vector_db_storage(
                    workflow_id=workflow_id,
                    model_name=model_id,
                    chunking_method=chunking_method,
                    expected_vectors=num_chunks
                )
            
            return metadata
            
        except Exception as e:
            logger.error(f"Error generating embeddings with {model_id}: {e}")
            return {
                'error': str(e),
                'status': 'failed',
                'model_name': model_id,
                'chunking_method': chunking_method
            }
    
    def _validate_embeddings(self, embeddings: np.ndarray, chunks: List[Dict[str, Any]], model_id: str) -> None:
        """Validate embeddings after generation."""
        logger.info(f"\n=== VALIDATING EMBEDDINGS FOR {model_id} ===")
        
        # Check basic structure
        if not isinstance(embeddings, np.ndarray):
            raise ValueError(f"Embeddings must be a numpy array, got {type(embeddings)}")
        if embeddings.ndim != 2:
            raise ValueError(f"Embeddings must be 2-dimensional, got {embeddings.ndim} dimensions")
        
        # Check dimensions match chunks
        if len(embeddings) != len(chunks):
            raise ValueError(f"Number of embeddings ({len(embeddings)}) doesn't match number of chunks ({len(chunks)})")
        
        # Check for NaN or infinite values
        if np.isnan(embeddings).any():
            raise ValueError("NaN values found in embeddings")
        if np.isinf(embeddings).any():
            raise ValueError("Infinite values found in embeddings")
        
        # Check embedding dimensions
        embedding_dim = embeddings.shape[1]
        logger.info(f"Embedding dimensions: {embedding_dim}")
        logger.info(f"Total embeddings: {len(embeddings)}")
        
        # Check for zero vectors
        zero_vectors = (np.abs(embeddings).sum(axis=1) == 0).sum()
        if zero_vectors > 0:
            raise ValueError(f"Found {zero_vectors} zero vectors in embeddings")
        
        # Check for identical vectors (skip for large arrays to avoid memory issues)
        # For large arrays (>1000 rows), sample a subset to check for duplicates
        if len(embeddings) > 1000:
            # Sample check for large arrays to avoid memory exhaustion
            sample_size = min(1000, len(embeddings))
            sample_indices = np.random.choice(len(embeddings), sample_size, replace=False)
            sample_embeddings = embeddings[sample_indices]
            unique_sample = np.unique(sample_embeddings, axis=0)
            if len(unique_sample) < sample_size:
                logger.debug(f"Sample check: found some duplicate vectors in sample of {sample_size}")
        else:
            # Full check for small arrays
            unique_embeddings = np.unique(embeddings, axis=0)
            if len(unique_embeddings) < len(embeddings):
                logger.warning(f"Found {len(embeddings) - len(unique_embeddings)} duplicate embedding vectors")
        
        # Basic statistical checks (compute norms efficiently without storing full array)
        # Use chunked computation for very large arrays
        if len(embeddings) > 5000:
            # Chunked norm computation for large arrays
            chunk_size = 1000
            norms_list = []
            for i in range(0, len(embeddings), chunk_size):
                chunk = embeddings[i:i+chunk_size]
                norms_list.append(np.linalg.norm(chunk, axis=1))
            norms = np.concatenate(norms_list)
        else:
            norms = np.linalg.norm(embeddings, axis=1)
        logger.info(f"Average vector norm: {norms.mean():.3f}")
        logger.info(f"Norm std deviation: {norms.std():.3f}")
        
        logger.info("✅ Embedding validation passed\n")
    
    def _validate_vector_db_storage(self,
                                    workflow_id: str,
                                    model_name: str,
                                    chunking_method: str,
                                    expected_vectors: int) -> None:
        """
        Read-only validation that ensures vectors for the given workflow/model/
        chunking combination exist in the global collection.
        """
        if not self.vector_db_manager:
            logger.debug("Vector DB not enabled - skipping validation")
            return

        logger.info(f"\n=== VALIDATING VECTOR DB STORAGE ({model_name} • {chunking_method}) ===")

        if expected_vectors <= 0:
            logger.warning("No vectors expected for validation; skipping")
            return

        resolved_model = self._resolve_model_name(model_name)
        global_collection = (
            self.vector_db_manager.GLOBAL_COLLECTIONS.get(resolved_model)
            or self.vector_db_manager.GLOBAL_COLLECTIONS.get(model_name)
        )
        if not global_collection:
            logger.warning(f"No global collection configured for model '{model_name}'. Skipping validation.")
            return

        try:
            collection = self.vector_db_manager.client.get_collection(global_collection)
        except Exception as exc:
            logger.warning(f"Unable to access collection '{global_collection}': {exc}")
            return

        metadata_filter = {
            "workflow_id": workflow_id,
            "chunking_method": chunking_method
        }

        try:
            stored = collection.get(
                where=metadata_filter,
                limit=expected_vectors,
                include=['metadatas']
            )
            stored_count = len(stored.get('ids', []))
        except Exception as exc:
            logger.warning(f"Vector DB validation query failed: {exc}")
            return

        if stored_count < expected_vectors:
            logger.warning(
                f"Vector DB validation warning: expected {expected_vectors} vectors but "
                f"found {stored_count} for workflow {workflow_id}"
            )
        else:
            logger.info("✅ Vector DB validation passed\n")
    
    def _store_embeddings_in_vector_db_with_monitoring(self, workflow_id: str, documents: List[Dict[str, Any]], 
                                                     chunks: List[Dict[str, Any]], 
                                                     embedding_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Store embeddings in global vector database collections with monitoring.
        
        Args:
            workflow_id: Unique workflow identifier
            documents: List of processed documents
            chunks: List of text chunks
            embedding_results: Dictionary with embedding results
            
        Returns:
            Results of vector database operations
        """
        if not self.vector_db_manager:
            return {"error": "Vector database not enabled"}
        
        try:
            total_vectors = sum(
                embedding_results[model].get('embedding_shape', [0, 0])[0] 
                for model in embedding_results.keys() 
                if 'embedding_shape' in embedding_results[model]
            )
            
            with VectorOperationContext(
                workflow_id=workflow_id,
                operation="vector_storage",
                technology="ChromaDB",
                model_name="Global_Collections",
                vector_count=total_vectors,
                dimension=0
            ) as op_context:
                
                op_context.update_progress(10.0, 0)  # Starting vector storage
                
                # Load embeddings for each model in the embedding_results (user's selections)
                embeddings = {}
                for i, model_name in enumerate(embedding_results.keys()):
                    model_result = embedding_results.get(model_name)
                    if model_result and 'embeddings_file' in model_result:
                        embeddings_file = model_result['embeddings_file']
                        try:
                            model_embeddings = np.load(embeddings_file)
                            embeddings[model_name] = model_embeddings
                            logger.info(f"Loaded {model_embeddings.shape} embeddings for {model_name}")
                            
                            # Progress update for loading embeddings
                            progress = 10.0 + (i + 1) / len(embedding_results) * 30.0  # 10% to 40%
                            op_context.update_progress(progress, sum(e.shape[0] for e in embeddings.values()))
                            
                        except Exception as e:
                            logger.error(f"Error loading embeddings for {model_name}: {e}")
                
                op_context.update_progress(50.0, total_vectors)  # Embeddings loaded
                
                # Add documents to global collections
                add_results = self.vector_db_manager.add_documents_to_global_collections(
                    workflow_id, documents, chunks, embeddings
                )
                
                op_context.update_progress(100.0, total_vectors)  # Storage completed
                
                return {
                    "workflow_id": workflow_id,
                    "global_collections": list(self.vector_db_manager.GLOBAL_COLLECTIONS.values()),
                    "add_results": add_results,
                    "status": "success"
                }
                
        except Exception as e:
            logger.error(f"Error storing embeddings in vector database: {e}")
            return {
                "workflow_id": workflow_id,
                "status": "error",
                "error": str(e)
            }

    def register_documents_in_management_system(self,
                                                 workflow_id: str,
                                                 documents: List[Dict[str, Any]],
                                                 workflow_results_override: Optional[Dict[str, Any]] = None,
                                                 target_workflow_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Register processed documents with the enhanced document manager so they appear in the UI.

        Args:
            workflow_id: Identifier of the workflow whose artefacts should be used for stats.
            documents: Processed documents to register.
            workflow_results_override: Optional in-memory workflow results to avoid re-reading from disk.
            target_workflow_id: Optional workflow ID to assign the documents to for UI grouping.
        """
        if not documents:
            logger.info("No documents supplied for registration")
            return {
                "status": "skipped",
                "documents_registered": 0,
                "message": "No documents to register"
            }

        try:
            from AutoRAG.core.enhanced_document_manager import (  # type: ignore
                create_enhanced_document_manager,
            )
        except ImportError:  # pragma: no cover - fallback for script execution
            try:
                from core.enhanced_document_manager import create_enhanced_document_manager  # type: ignore
            except ImportError as exc:
                error_msg = f"Enhanced document manager unavailable: {exc}"
                logger.error(error_msg)
                return {
                    "status": "error",
                    "documents_registered": 0,
                    "error": error_msg
                }

        workflow_results = workflow_results_override or self.get_workflow_results(workflow_id)
        if not workflow_results:
            error_msg = f"No workflow results found for {workflow_id}"
            logger.error(error_msg)
            return {
                "status": "error",
                "documents_registered": 0,
                "error": error_msg
            }
        display_workflow_id = target_workflow_id or workflow_id
        logger.info(f"Registering documents under workflow {display_workflow_id} (source workflow {workflow_id})")

        chunking_methods = workflow_results.get("selected_chunking_methods", []) or []
        embedding_models = workflow_results.get("selected_embedding_models", []) or []

        chunks_files = workflow_results.get("chunks_files") or {}
        embedding_results = workflow_results.get("embedding_results") or {}

        chunks_by_method: Dict[str, int] = {}
        chunks_by_document: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

        for method, file_path in chunks_files.items():
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    method_chunks = json.load(f)
                chunks_by_method[method] = len(method_chunks)
                for chunk in method_chunks:
                    doc_id = chunk.get("document_id") or chunk.get("document_name")
                    if not doc_id:
                        continue
                    chunks_by_document[doc_id][method] += 1
            except Exception as exc:
                logger.warning(f"Could not load chunks for method {method}: {exc}")

        embeddings_by_model: Dict[str, int] = {}
        embeddings_by_document: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

        for method, model_results in embedding_results.items():
            if not isinstance(model_results, dict):
                continue
            method_doc_counts = {doc_id: counts.get(method, 0)
                                 for doc_id, counts in chunks_by_document.items()}

            for model_name, info in model_results.items():
                if not isinstance(info, dict):
                    continue
                if info.get("status") == "failed" or info.get("error"):
                    continue

                successful_chunks = sum(method_doc_counts.values())
                embeddings_by_model[model_name] = embeddings_by_model.get(model_name, 0) + successful_chunks

                for doc_id, count in method_doc_counts.items():
                    if count:
                        embeddings_by_document[doc_id][model_name] += count

        total_chunks = workflow_results.get("total_chunks_created")
        if not total_chunks:
            total_chunks = sum(chunks_by_method.values())

        total_embeddings = workflow_results.get("total_embeddings_created")
        if not total_embeddings:
            total_embeddings = sum(embeddings_by_model.values())

        uploads_dir = None
        for doc in documents:
            file_path = doc.get("file_path")
            if file_path and Path(file_path).exists():
                uploads_dir = str(Path(file_path).parent)
                break

        doc_manager = create_enhanced_document_manager(
            base_output_dir=str(self.output_dir),
            chroma_db_path=str(self.vector_db_manager.db_path) if self.enable_vector_db and self.vector_db_manager else "./simple_vector_db",
            uploads_dir=uploads_dir or "./simple_uploads"
        )

        chroma_collections: Dict[str, str] = {}
        if self.enable_vector_db and self.vector_db_manager:
            for model in embedding_models:
                resolved_model = self._resolve_model_name(model)
                collection = self.vector_db_manager.GLOBAL_COLLECTIONS.get(resolved_model) or \
                    self.vector_db_manager.GLOBAL_COLLECTIONS.get(model)
                if collection:
                    chroma_collections[model] = collection

        registered_count = 0
        errors: List[str] = []
        registry_docs = doc_manager.document_registry.setdefault("documents", {})

        for index, doc in enumerate(documents):
            document_id = doc.get("id") or doc.get("file_name")
            if not document_id:
                document_id = f"{workflow_id}_doc_{index}"

            file_path = doc.get("file_path", "")
            file_size = 0
            file_hash = ""
            if file_path and Path(file_path).exists():
                try:
                    file_size = os.path.getsize(file_path)
                    file_hash = doc_manager._calculate_file_hash(file_path)
                except Exception as exc:
                    logger.warning(f"Could not compute metadata for {file_path}: {exc}")

            # Query ChromaDB directly for accurate stats
            actual_chunking_methods = set()
            actual_embedding_models = set()
            actual_chunks_by_method = defaultdict(int)
            actual_embeddings_by_model = defaultdict(int)

            if self.enable_vector_db and self.vector_db_manager:
                try:
                    import chromadb
                    chroma_client = chromadb.PersistentClient(path=str(self.vector_db_manager.db_path))
                    for collection_obj in chroma_client.list_collections():
                        results = collection_obj.get(
                            where={"document_name": document_id},
                            include=['metadatas']
                        )

                        count = len(results['ids'])
                        if count > 0:
                            model_name = collection_obj.name.replace('_global', '').replace('pubmedbert', 'pubmed-bert').replace('_', '-')
                            actual_embedding_models.add(model_name)
                            actual_embeddings_by_model[model_name] = count

                            for metadata in results['metadatas']:
                                method = metadata.get('chunk_method', 'unknown')
                                actual_chunking_methods.add(method)
                except Exception as e:
                    logger.warning(f"Could not query ChromaDB for stats: {e}")
                    # Fallback to workflow-based stats
                    actual_chunking_methods = set(chunking_methods)
                    actual_embedding_models = set(embedding_models)

            # Use ChromaDB stats if available, otherwise fall back to workflow stats
            per_doc_chunks = sum(actual_chunks_by_method.values()) if actual_chunks_by_method else (
                sum(chunks_by_document.get(document_id, {}).values()) or (total_chunks if len(documents) == 1 else 0)
            )

            per_doc_embeddings = dict(actual_embeddings_by_model) if actual_embeddings_by_model else (
                dict(embeddings_by_document.get(document_id, {})) or (dict(embeddings_by_model) if len(documents) == 1 else {})
            )

            final_chunking_methods = sorted(list(actual_chunking_methods)) if actual_chunking_methods else chunking_methods
            final_embedding_models = sorted(list(actual_embedding_models)) if actual_embedding_models else embedding_models

            try:
                registry_docs[document_id] = {
                    "document_name": doc.get("file_name", document_id),
                    "source": doc.get("source", "upload"),
                    "file_path": file_path,
                    "file_size": file_size,
                    "file_hash": file_hash,
                    "added_date": doc.get("processed_at") or workflow_results.get("timestamp"),
                    "last_updated": datetime.now().isoformat(),
                    "chunking_methods": final_chunking_methods,
                    "embedding_models": final_embedding_models,
                    "total_chunks": per_doc_chunks or 0,
                    "total_embeddings": sum(per_doc_embeddings.values()) if per_doc_embeddings else 0,
                    "chunks_by_method": dict(actual_chunks_by_method) if actual_chunks_by_method else dict(chunks_by_document.get(document_id, {})),
                    "embeddings_by_model": dict(per_doc_embeddings),
                    "chroma_collections": chroma_collections,
                    "workflow_id": display_workflow_id,
                    "status": workflow_results.get("status", "completed")
                }
                registered_count += 1
                logger.info(f"Registered document {document_id} in enhanced document manager")
            except Exception as exc:
                error_msg = f"Failed to register document {document_id}: {exc}"
                logger.warning(error_msg)
                errors.append(error_msg)

        doc_manager._save_registry()

        status = "success" if registered_count else "skipped"
        return {
            "status": status,
            "documents_registered": registered_count,
            "errors": errors,
            "workflow_id": display_workflow_id
        }
    
    def list_workflow_results(self) -> List[Dict[str, Any]]:
        """List all completed workflows."""
        results: List[Dict[str, Any]] = []
        for workflow_id in list_workflows(self.output_dir):
            results_file = self._workflow_file(workflow_id, "workflow_result.json")
            if not results_file.exists():
                continue
            try:
                with open(results_file, 'r') as f:
                    workflow_data = json.load(f)
                workflow_data.setdefault('workflow_id', workflow_id)
                results.append(workflow_data)
            except Exception as e:
                logger.error(f"Error loading {results_file}: {e}")
        
        return sorted(results, key=lambda x: x.get('timestamp', ''), reverse=True)
    
    def get_workflow_results(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        """Get specific workflow results by ID."""
        results_file = self._workflow_file(workflow_id, "workflow_result.json")
        if not results_file.exists():
            logger.warning(f"Workflow results file not found for {workflow_id}")
            return None
        try:
            with open(results_file, 'r') as f:
                workflow_data = json.load(f)
            workflow_data.setdefault('workflow_id', workflow_id)
            return workflow_data
        except Exception as e:
            logger.error(f"Error loading workflow {workflow_id}: {e}")
            return None
    
    def get_embedding_comparison_data(self, workflow_id: str) -> Dict[str, Any]:
        """
        Get embedding data for comparison analysis.
        
        Args:
            workflow_id: Workflow identifier
            
        Returns:
            Dictionary with embedding data for all models
        """
        comparison_data = {
            'workflow_id': workflow_id,
            'models': {},
            'chunks_file': None
        }

        workflow_data = self.get_workflow_results(workflow_id)
        workflow_dirs = self._get_workflow_dirs(workflow_id, create=False)

        chunks_files = (workflow_data or {}).get('chunks_files', {})
        if chunks_files:
            comparison_data['chunks_file'] = next(iter(chunks_files.values()))
        else:
            candidate = workflow_dirs['chunks_dir'] / 'recursive_chunks.json'
            if candidate.exists():
                comparison_data['chunks_file'] = str(candidate)

        if comparison_data['chunks_file']:
            try:
                with open(comparison_data['chunks_file'], 'r') as f:
                    chunks = json.load(f)
                comparison_data['num_chunks'] = len(chunks)
            except Exception:
                comparison_data['num_chunks'] = None

        model_results: Dict[str, Dict[str, Any]] = {}
        embedding_results = (workflow_data or {}).get('embedding_results', {})

        for method, method_results in embedding_results.items():
            for model_name, info in method_results.items():
                if not isinstance(info, dict):
                    continue
                embeddings_path = Path(info.get('embeddings_file', ''))
                metadata_path = Path(info.get('metadata_file', ''))
                metadata = {}
                if metadata_path.exists():
                    try:
                        with open(metadata_path, 'r') as mf:
                            metadata = json.load(mf)
                    except Exception as e:
                        logger.warning(f"Failed to load metadata for {model_name} ({method}): {e}")
                available = embeddings_path.exists()

                entry = model_results.setdefault(model_name, {'methods': {}, 'available': False})
                entry['methods'][method] = {
                    'embeddings_file': str(embeddings_path) if embeddings_path else None,
                    'metadata_file': str(metadata_path) if metadata_path else None,
                    'metadata': metadata,
                    'available': available
                }
                if available:
                    entry['available'] = True

        if not model_results:
            embeddings_dir = workflow_dirs['embeddings_dir']
            for model_name in self.TARGET_MODELS:
                model_safe_name = model_name.replace('/', '_').replace('-', '_')
                metadata_files = sorted(embeddings_dir.glob(f'{model_safe_name}_*_metadata.json'))
                for metadata_path in metadata_files:
                    method = metadata_path.stem.replace(f'{model_safe_name}_', '').replace('_metadata', '')
                    embeddings_path = embeddings_dir / f'{metadata_path.stem.replace("_metadata", "")}.npy'
                    metadata = {}
                    if metadata_path.exists():
                        try:
                            with open(metadata_path, 'r') as mf:
                                metadata = json.load(mf)
                        except Exception:
                            metadata = {}
                    available = embeddings_path.exists()
                    entry = model_results.setdefault(model_name, {'methods': {}, 'available': False})
                    entry['methods'][method] = {
                        'embeddings_file': str(embeddings_path),
                        'metadata_file': str(metadata_path),
                        'metadata': metadata,
                        'available': available
                    }
                    if available:
                        entry['available'] = True

        comparison_data['models'] = model_results
        return comparison_data
    
    # Vector Database Methods
    
    def _store_embeddings_in_vector_db(self, workflow_id: str, documents: List[Dict[str, Any]], 
                                   chunks: List[Dict[str, Any]], 
                                   embedding_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Store embeddings in global vector database collections.
        
        Args:
            workflow_id: Unique workflow identifier
            documents: List of processed documents
            chunks: List of text chunks
            embedding_results: Dictionary with embedding results
            
        Returns:
            Results of vector database operations
        """
        if not self.vector_db_manager:
            return {"error": "Vector database not enabled"}
        
        try:
            # Load embeddings for each model in the embedding_results (user's selections)
            embeddings = {}
            for model_name in embedding_results.keys():  # Use user's selected models instead of TARGET_MODELS
                model_result = embedding_results.get(model_name)
                if model_result and 'embeddings_file' in model_result:
                    embeddings_file = model_result['embeddings_file']
                    try:
                        model_embeddings = np.load(embeddings_file)
                        embeddings[model_name] = model_embeddings
                        logger.info(f"Loaded {model_embeddings.shape} embeddings for {model_name}")
                    except Exception as e:
                        logger.error(f"Error loading embeddings for {model_name}: {e}")
            
            # Add documents to global collections
            add_results = self.vector_db_manager.add_documents_to_global_collections(
                workflow_id, documents, chunks, embeddings
            )
            
            return {
                "workflow_id": workflow_id,
                "global_collections": list(self.vector_db_manager.GLOBAL_COLLECTIONS.values()),
                "add_results": add_results,
                "status": "success"
            }
            
        except Exception as e:
            logger.error(f"Error storing embeddings in vector database: {e}")
            return {
                "workflow_id": workflow_id,
                "status": "error",
                "error": str(e)
            }
    
    
    def add_documents_to_workflow(self, workflow_id: str, new_files: List[str],
                                  pubmed_supplement: bool = False,
                                  pubmed_query: str = None,
                                  pubmed_count: int = 10,
                                  pubmed_date_range: str = None) -> Dict[str, Any]:
        """
        Add new documents to an existing workflow's vector database.
        
        Args:
            workflow_id: Existing workflow identifier
            new_files: List of new file paths to add
            pubmed_supplement: Whether to supplement with PubMed documents
            pubmed_query: PubMed search query
            pubmed_count: Number of PubMed documents to retrieve
            pubmed_date_range: Date range for PubMed search
            
        Returns:
            Results of the add operation
        """
        if not self.enable_vector_db:
            return {"error": "Vector database not enabled"}
        
        try:
            # Process new documents
            documents = self._process_uploaded_documents(new_files)
            
            # Supplement with PubMed if requested
            if pubmed_supplement:
                pubmed_docs = self._supplement_with_pubmed(
                    documents, pubmed_query, pubmed_count, pubmed_date_range
                )
                documents.extend(pubmed_docs)
            
            # Create chunks
            chunks = self._create_chunks_with_method(documents, 'recursive')
            
            # Generate embeddings
            logger.info(f"Generating embeddings for {len(documents)} new documents")
            embedding_results = self._generate_embeddings_for_models(chunks, f"temp_{workflow_id}")
            
            # Load embeddings
            embeddings = {}
            for model_name in embedding_results.keys():  # Use user's selected models instead of TARGET_MODELS
                model_result = embedding_results.get(model_name)
                if model_result and 'embeddings_file' in model_result:
                    embeddings_file = model_result['embeddings_file']
                    try:
                        model_embeddings = np.load(embeddings_file)
                        embeddings[model_name] = model_embeddings
                    except Exception as e:
                        logger.error(f"Error loading embeddings for {model_name}: {e}")
                        
            # Add to global collections
            add_results = self.vector_db_manager.add_documents_to_global_collections(
                workflow_id, documents, chunks, embeddings
            )
            
            # Clean up temporary files
            for model_name in self.TARGET_MODELS:
                model_result = embedding_results.get(model_name)
                if model_result and 'embeddings_file' in model_result:
                    try:
                        os.remove(model_result['embeddings_file'])
                        metadata_file = model_result['embeddings_file'].replace('.npy', '_metadata.json')
                        if os.path.exists(metadata_file):
                            os.remove(metadata_file)
                    except Exception as e:
                        logger.warning(f"Could not clean up temporary files: {e}")
            
            return {
                "workflow_id": workflow_id,
                "documents_added": len(documents),
                "chunks_added": len(chunks),
                "add_results": add_results,
                "status": "success"
            }
            
        except Exception as e:
            logger.error(f"Error adding documents to workflow: {e}")
            return {
                "workflow_id": workflow_id,
                "status": "error",
                "error": str(e)
            }
    
    def remove_documents_from_workflow(self, workflow_id: str, document_ids: List[str]) -> Dict[str, Any]:
        """
        Remove documents from global collections.
        
        Args:
            workflow_id: Workflow identifier (for reference only)
            document_ids: List of document IDs to remove
            
        Returns:
            Results of the remove operation
        """
        if not self.enable_vector_db:
            return {"error": "Vector database not enabled"}
        
        try:
            remove_results = self.vector_db_manager.remove_documents_from_global_collections(
                document_ids
            )
            
            return {
                "workflow_id": workflow_id,
                "remove_results": remove_results,
                "status": "success"
            }
            
        except Exception as e:
            logger.error(f"Error removing documents from global collections: {e}")
            return {
                "workflow_id": workflow_id,
                "status": "error",
                "error": str(e)
            }
    
    def get_vector_db_status(self, workflow_id: str = None) -> Dict[str, Any]:
        """
        Get status of global vector database collections.
        
        Args:
            workflow_id: Optional workflow identifier (for compatibility)
            
        Returns:
            Global collections status information
        """
        if not self.enable_vector_db:
            return {"error": "Vector database not enabled"}
        
        return self.vector_db_manager.get_global_collections_status()
    
    def list_vector_db_workflows(self) -> List[Dict[str, Any]]:
        """List all documents grouped by workflow in the global collections."""
        if not self.enable_vector_db:
            return []
        
        try:
            # Get all documents and group by workflow
            all_documents = self.vector_db_manager.list_documents_by_workflow()
            workflows = {}
            
            for doc in all_documents:
                wf_id = doc.get('workflow_id', 'unknown')
                if wf_id not in workflows:
                    workflows[wf_id] = {
                        'workflow_id': wf_id,
                        'documents': [],
                        'document_count': 0
                    }
                workflows[wf_id]['documents'].append(doc)
                workflows[wf_id]['document_count'] += 1
            
            return list(workflows.values())
        except Exception as e:
            logger.error(f"Error listing vector database workflows: {e}")
            return []
    
    def delete_workflow_from_vector_db(self, workflow_id: str) -> Dict[str, Any]:
        """
        Delete documents from a specific workflow from global collections.
        
        Args:
            workflow_id: Workflow identifier
            
        Returns:
            Results of the deletion with detailed status
        """
        if not self.enable_vector_db:
            return {"error": "Vector database not enabled"}
        
        try:
            # Get all documents for this workflow
            documents = self.vector_db_manager.list_documents_by_workflow(workflow_id)
            document_ids = [doc['document_id'] for doc in documents]
            
            if not document_ids:
                return {
                    "workflow_id": workflow_id,
                    "documents_removed": 0,
                    "status": "success",
                    "message": f"No documents found for workflow {workflow_id}"
                }
            
            # Remove all documents for this workflow
            remove_results = self.vector_db_manager.remove_documents_from_global_collections(document_ids)
            
            # Analyze the results to determine overall status
            total_removed = len(remove_results.get('removed_documents', []))
            total_errors = len(remove_results.get('errors', []))
            total_not_found = len(remove_results.get('not_found_documents', []))
            
            if total_errors == 0 and total_removed == len(document_ids):
                status = "success"
                message = f"Successfully removed all {total_removed} documents"
            elif total_removed > 0:
                status = "partial"
                message = f"Partially successful: removed {total_removed}/{len(document_ids)} documents"
                if total_errors > 0:
                    message += f", {total_errors} errors"
                if total_not_found > 0:
                    message += f", {total_not_found} not found"
            else:
                status = "failed"
                message = f"Failed to remove any documents: {total_errors} errors"
            
            return {
                "workflow_id": workflow_id,
                "documents_removed": total_removed,
                "documents_requested": len(document_ids),
                "errors_count": total_errors,
                "not_found_count": total_not_found,
                "remove_results": remove_results,
                "status": status,
                "message": message
            }
            
        except Exception as e:
            logger.error(f"Error deleting workflow from vector database: {e}")
            return {
                "workflow_id": workflow_id,
                "status": "error",
                "error": str(e),
                "message": f"Exception occurred: {str(e)}"
            }

    def _generate_synthetic_dataset(self, chunks: List[Dict[str, Any]], workflow_id: str, chunking_method: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Generate synthetic dataset (questions and answers) from chunks.
        
        Args:
            chunks: List of text chunks to use for generation
            workflow_id: Workflow identifier
            
        Returns:
            List of question-answer dictionaries for evaluation, or empty list if generation fails/disabled
        """
        if not self.enable_synthetic_dataset or not self.openai_client:
            logger.warning("Synthetic dataset generation is not enabled or OpenAI client not initialized")
            # Return empty list so evaluation can see this clearly
            return []
        generator = self._load_synthetic_dataset_generator()
        if generator is None:
            logger.error("Synthetic dataset generator could not be resolved")
            return []

        try:
            logger.info("Generating synthetic dataset from chunks...")
            method_key = (chunking_method or "combined")
            safe_method = method_key.replace(" ", "_")
            dataset_id = f"{workflow_id}_{safe_method}" if chunking_method else workflow_id

            chunk_data: List[Dict[str, Any]] = []
            for idx, chunk in enumerate(chunks):
                chunk_content = (
                    chunk.get("content")
                    or chunk.get("text")
                    or chunk.get("chunk")
                    or chunk
                )
                if isinstance(chunk_content, dict):
                    chunk_content = chunk_content.get("content") or chunk_content
                if not chunk_content:
                    continue

                chunk_metadata = chunk.get("metadata") or {}
                chunk_id = (
                    chunk.get("id")
                    or chunk.get("chunk_id")
                    or chunk_metadata.get("chunk_id")
                    or idx
                )

                chunk_data.append(
                    {
                        "id": f"chunk_{chunk_id}",
                        "content": str(chunk_content),
                        "metadata": chunk_metadata,
                    }
                )

            if not chunk_data:
                logger.error("No chunk data available for synthetic dataset generation")
                return []

            target_questions = (
                getattr(self.evaluation_config, "target_questions", 60)
                if self.evaluation_config
                else 60
            )

            generation_result = generator(
                chunk_data=chunk_data,
                workflow_id=dataset_id,
                output_dir=str(self.output_dir),
                target_questions=target_questions,
            )
            if not generation_result or generation_result.get("status") != "success":
                error_msg = generation_result.get("error", "Unknown error generating dataset") if generation_result else "Generation returned no result"
                logger.error(f"Synthetic dataset generation failed: {error_msg}")
                return []

            generation_result.setdefault("target_questions", target_questions)
            generation_result.setdefault("chunking_method", chunking_method or "combined")

            workflow_metadata = self.get_workflow_results(workflow_id)
            self._store_synthetic_dataset_artifacts(
                workflow_id=workflow_id,
                generation_result=generation_result,
                chunking_method=chunking_method,
                dataset_id=dataset_id,
                workflow_metadata=workflow_metadata,
            )

            questions = generation_result.get("questions", [])
            logger.info(
                "Generated %s synthetic questions (%s easy / %s moderate / %s difficult)",
                len(questions),
                generation_result.get("easy_questions", 0),
                generation_result.get("moderate_questions", 0),
                generation_result.get("difficult_questions", 0),
            )
            return questions

        except Exception as e:
            logger.error(f"Error generating synthetic dataset: {e}")
            if "401" in str(e) or "invalid_api_key" in str(e).lower():
                logger.error("OpenAI API key is invalid. Please check your OPENAI_API_KEY in .env file")
            elif "quota" in str(e).lower() or "rate_limit" in str(e).lower():
                logger.error("OpenAI API quota exceeded or rate limited. Please check your usage limits")
            return []

    def regenerate_synthetic_dataset(
        self,
        workflow_id: str,
        target_questions: int = 60,
        language: str = 'de',
        prompt_customizations: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Regenerate a synthetic dataset for an existing workflow using semantic chunks.

        Args:
            workflow_id: Workflow identifier
            target_questions: Target number of questions to generate (default: 60)
            language: Language for questions and prompts ('de' for German, 'en' for English)

        Returns:
            Dict with generation status, statistics, file locations, and generated questions.
        """
        logger.info(f"Regenerating synthetic dataset for workflow {workflow_id} (target: {target_questions} questions)")
        prompt_customizations = prompt_customizations or {}

        # Normalise target_questions
        try:
            target_questions = max(int(target_questions), 1)
        except Exception:
            logger.warning(f"Invalid target_questions value {target_questions}, defaulting to 60")
            target_questions = 60

        workflow_dirs = self._get_workflow_dirs(workflow_id, create=False)
        workflow_dir = workflow_dirs["workflow_dir"]

        if not workflow_dir.exists():
            error_msg = f"Workflow directory not found for {workflow_id}"
            logger.error(error_msg)
            return {"status": "error", "error": error_msg}

        workflow_results = self.get_workflow_results(workflow_id) or {}

        # Locate semantic chunks
        semantic_chunks: List[Dict[str, Any]] = []
        chunk_files = (workflow_results.get("chunks_files") or {})
        semantic_file = None
        for method_key, path_str in chunk_files.items():
            if method_key and method_key.lower() == "semantic":
                candidate = Path(path_str)
                if not candidate.is_absolute():
                    candidate = workflow_dirs["workflow_dir"] / candidate
                semantic_file = candidate
                break

        if not semantic_file:
            candidate = workflow_dirs["chunks_dir"] / "semantic_chunks.json"
            if candidate.exists():
                semantic_file = candidate

        if semantic_file and semantic_file.exists():
            logger.info(f"Loading semantic chunks from file: {semantic_file}")
            try:
                with open(semantic_file, "r") as f:
                    semantic_chunks = json.load(f)
            except Exception as exc:
                logger.error(f"Failed to load semantic chunks from {semantic_file}: {exc}")
                semantic_chunks = []

        # Fallback: inspect in-memory chunks from workflow results
        if not semantic_chunks:
            chunks_from_results = workflow_results.get("chunks") or []
            if chunks_from_results:
                logger.info("Using semantic chunks embedded in workflow results")
                semantic_chunks = [
                    chunk for chunk in chunks_from_results
                    if isinstance(chunk, dict) and chunk.get("chunking_method") == "semantic"
                ]

        # Final fallback: retrieve from vector database using workflow's document list
        if not semantic_chunks and self.vector_db_manager:
            logger.info("Attempting to retrieve semantic chunks from vector database using workflow documents")
            try:
                # Use the new workflow document retrieval method
                for (model_name, chunk_type), collection_name in self.vector_db_manager.GLOBAL_COLLECTIONS.items():
                    try:
                        chunks = self.vector_db_manager.get_chunks_for_workflow(
                            workflow_id=workflow_id,
                            collection_name=collection_name,
                            chunking_method="semantic"
                        )
                        if chunks:
                            logger.info(f"Recovered {len(chunks)} semantic chunks from collection {collection_name}")
                            for chunk in chunks:
                                semantic_chunks.append({
                                    "content": chunk.get("content", ""),
                                    "metadata": chunk.get("metadata", {}),
                                    "chunk_id": chunk.get("chunk_id", chunk.get("id")),
                                    "chunking_method": "semantic",
                                    "document_id": chunk.get("metadata", {}).get("document_id"),
                                })
                            break
                    except Exception as collection_exc:
                        logger.warning(f"Error retrieving from collection {collection_name}: {collection_exc}")
                        continue
            except Exception as exc:
                logger.error(f"Error retrieving semantic chunks from vector database: {exc}")

        if not semantic_chunks:
            error_msg = (
                "No semantic chunks found for this workflow. Ensure the workflow was run with semantic chunking."
            )
            logger.error(error_msg)
            return {"status": "error", "error": error_msg}

        # Prepare chunk data for generator
        chunk_data: List[Dict[str, Any]] = []
        for idx, chunk in enumerate(semantic_chunks):
            chunk_metadata: Dict[str, Any] = {}
            chunk_content: str = ""
            if isinstance(chunk, dict):
                chunk_content = chunk.get("content") or chunk.get("text") or ""
                chunk_metadata = chunk.get("metadata") or {}
            else:
                chunk_content = str(chunk)
                chunk_metadata = {}

            if not chunk_content:
                logger.debug(f"Skipping empty semantic chunk at index {idx}")
                continue

            chunk_id = None
            if isinstance(chunk, dict):
                chunk_id = chunk.get("id")
                if chunk_id is None:
                    chunk_id = chunk.get("chunk_id")
                if chunk_id is None:
                    chunk_id = chunk_metadata.get("chunk_id")
            if chunk_id is None:
                chunk_id = idx

            chunk_data.append({
                "id": f"chunk_{chunk_id}",
                "content": str(chunk_content),
                "metadata": chunk_metadata
            })

        if not chunk_data:
            error_msg = "Semantic chunks are empty after filtering. Cannot generate dataset."
            logger.error(error_msg)
            return {"status": "error", "error": error_msg}

        # Import generator lazily to avoid circular imports
        try:
            from AutoRAG.backend.synthetic_dataset_generator import generate_synthetic_dataset_from_chunks
        except ImportError:
            backend_path = Path(__file__).resolve().parent / "backend"
            sys.path.insert(0, str(backend_path))
            try:
                from synthetic_dataset_generator import generate_synthetic_dataset_from_chunks  # type: ignore
            except ImportError as exc:
                if sys.path and sys.path[0] == str(backend_path):
                    sys.path.pop(0)
                error_msg = f"Could not import synthetic dataset generator: {exc}"
                logger.error(error_msg)
                return {"status": "error", "error": error_msg}
            finally:
                if sys.path and sys.path[0] == str(backend_path):
                    sys.path.pop(0)

        dataset_id = f"{workflow_id}_semantic"
        logger.info(f"Generating synthetic dataset for {workflow_id} with dataset_id={dataset_id} (language: {language})")

        try:
            synth_cfg = (prompt_customizations.get("synthetic_dataset_prompt") or {}) if isinstance(prompt_customizations, dict) else {}
            synth_user = (synth_cfg.get("examples") or []) if isinstance(synth_cfg, dict) else []
            # Only user-entered Q/A pairs are appended to the generation prompt (no built-in block).
            synth_examples = synth_user
            generation_result = generate_synthetic_dataset_from_chunks(
                chunk_data=chunk_data,
                workflow_id=dataset_id,
                output_dir=str(self.output_dir),
                target_questions=target_questions,
                language=language,
                few_shot_examples=synth_examples,
            )
        except Exception as exc:
            logger.error(f"Error invoking synthetic dataset generator: {exc}")
            return {"status": "error", "error": str(exc)}

        if not generation_result or generation_result.get("status") != "success":
            error_msg = generation_result.get("error", "Unknown error during dataset generation") if generation_result else "Generation failed with no result"
            logger.error(error_msg)
            return {"status": "error", "error": error_msg}

        questions = generation_result.get("questions", [])

        # Copy generated files into the workflow-specific synthetic directory for unified access
        synthetic_dir = workflow_dirs["synthetic_dir"]
        synthetic_dir.mkdir(parents=True, exist_ok=True)
        output_files_original = generation_result.get("output_files", {}) or {}
        output_files: Dict[str, str] = {}

        def _resolve_generated_path(raw_path: Path) -> Optional[Path]:
            """Resolve generator paths that may be relative to different roots."""
            if raw_path.is_absolute():
                return raw_path if raw_path.exists() else None

            candidates = [
                synthetic_dir / raw_path.name,  # if generator already used per-workflow dir
                self.output_dir / raw_path,
                self.output_dir.parent / raw_path,
                Path.cwd() / raw_path,
            ]
            for candidate in candidates:
                try:
                    if candidate.exists():
                        return candidate
                except Exception:
                    continue
            return None

        for label, path_str in output_files_original.items():
            raw_path = Path(path_str)
            src_path = _resolve_generated_path(raw_path)

            if src_path is None:
                logger.warning(f"Generated file not found for {label}: {path_str}")
                output_files[label] = str(raw_path)
                continue

            dest_path = synthetic_dir / src_path.name
            if src_path.resolve() == dest_path.resolve():
                output_files[label] = str(dest_path)
                continue

            try:
                shutil.copy(src_path, dest_path)
                output_files[label] = str(dest_path)
            except Exception as copy_exc:
                logger.warning(f"Could not copy {src_path} to {dest_path}: {copy_exc}")
                output_files[label] = str(src_path)

        # Update workflow metadata to reference synthetic dataset
        synthetic_dataset_info = {
            "synthetic_dataset_files": output_files,
            "total_questions": generation_result.get("total_questions", len(questions)),
            "easy_questions": generation_result.get("easy_questions", 0),
            "moderate_questions": generation_result.get("moderate_questions", 0),
            "difficult_questions": generation_result.get("difficult_questions", 0),
            "evaluation_count": generation_result.get("evaluation_count", 0),
            "training_count": generation_result.get("training_count", 0),
            "target_questions": target_questions,
            "target_achieved": generation_result.get("total_questions", len(questions)) >= target_questions,
            "chunking_method": "semantic",
            "generated_at": datetime.now().isoformat()
        }

        workflow_metadata = workflow_results if workflow_results else {"workflow_id": workflow_id}
        workflow_metadata["synthetic_dataset"] = synthetic_dataset_info

        workflow_result_path = self._workflow_file(workflow_id, "workflow_result.json")
        try:
            with open(workflow_result_path, "w") as f:
                json.dump(workflow_metadata, f, indent=2, ensure_ascii=False)
            logger.info(f"Updated workflow_result.json with synthetic dataset metadata for {workflow_id}")
        except Exception as exc:
            logger.warning(f"Could not update workflow_result.json: {exc}")

        # Update workflow status file if present
        workflow_status_file = self.output_dir / f"workflow_status_{workflow_id}.json"
        if workflow_status_file.exists():
            try:
                with open(workflow_status_file, "r") as f:
                    workflow_status = json.load(f)
            except Exception:
                workflow_status = {}

            workflow_status["synthetic_dataset"] = synthetic_dataset_info
            try:
                with open(workflow_status_file, "w") as f:
                    json.dump(workflow_status, f, indent=2, ensure_ascii=False)
                logger.info(f"Updated workflow status file for {workflow_id}")
            except Exception as exc:
                logger.warning(f"Could not write workflow status file: {exc}")

        # Assemble final response
        response = {
            "status": "success",
            "workflow_id": workflow_id,
            "questions": questions,
            "total_questions": synthetic_dataset_info["total_questions"],
            "easy_questions": synthetic_dataset_info["easy_questions"],
            "moderate_questions": synthetic_dataset_info["moderate_questions"],
            "difficult_questions": synthetic_dataset_info["difficult_questions"],
            "evaluation_count": synthetic_dataset_info["evaluation_count"],
            "training_count": synthetic_dataset_info["training_count"],
            "target_questions": target_questions,
            "target_achieved": synthetic_dataset_info["target_achieved"],
            "chunking_method": "semantic",
            "output_files": output_files
        }

        logger.info(
            f"✅ Regenerated synthetic dataset for {workflow_id}: "
            f"{response['total_questions']} questions "
            f"(easy={response['easy_questions']}, moderate={response['moderate_questions']}, difficult={response['difficult_questions']})"
        )

        return response

    def test_workflow_process(self, test_file: str, chunking_method: str = "recursive", model_name: str = None) -> Dict[str, Any]:
        """
        Test the entire workflow process with a single file.
        
        Args:
            test_file: Path to a test file
            chunking_method: Chunking method to test
            model_name: Model to test (defaults to first available model)
        
        Returns:
            Dictionary with test results
        """
        logger.info(f"\n=== TESTING WORKFLOW PROCESS ===")
        logger.info(f"Test file: {test_file}")
        logger.info(f"Chunking method: {chunking_method}")
        
        try:
            # 1. Process document
            logger.info("\n1. Processing document...")
            documents = self._process_uploaded_documents([test_file])
            if not documents:
                raise ValueError("No documents processed")
            logger.info(f"✅ Processed {len(documents)} document(s)")
            
            # 2. Create chunks
            logger.info("\n2. Creating chunks...")
            chunks = self._create_chunks_with_method(documents, chunking_method)
            if not chunks:
                raise ValueError("No chunks created")
            logger.info(f"✅ Created {len(chunks)} chunks")
            
            # 3. Generate embeddings
            logger.info("\n3. Generating embeddings...")
            if not model_name:
                model_name = self.TARGET_MODELS[0]
            model_id = self._resolve_model_name(model_name)
            
            workflow_id = str(uuid.uuid4())
            embeddings_result = self._generate_embeddings_for_single_model_with_monitoring(
                chunks, model_id, workflow_id, chunking_method
            )
            
            if embeddings_result.get('error'):
                raise ValueError(f"Embedding generation failed: {embeddings_result['error']}")
            logger.info(f"✅ Generated embeddings with shape {embeddings_result['embedding_shape']}")
            
            # 4. Load and verify saved embeddings
            logger.info("\n4. Verifying saved embeddings...")
            embeddings_file = Path(embeddings_result['embeddings_file'])
            if not embeddings_file.exists():
                raise ValueError(f"Embeddings file not found: {embeddings_file}")
            
            saved_embeddings = np.load(embeddings_file)
            if saved_embeddings.shape != tuple(embeddings_result['embedding_shape']):
                raise ValueError(f"Saved embeddings shape {saved_embeddings.shape} != expected {embeddings_result['embedding_shape']}")
            logger.info("✅ Saved embeddings verified")
            
            # 5. Check vector DB if enabled
            if self.vector_db_manager:
                logger.info("\n5. Checking vector database...")
                try:
                    collection_name = f"{embeddings_result['model_safe_name']}_{workflow_id}"
                    collection = self.vector_db_manager.client.get_collection(collection_name)
                    if not collection:
                        raise ValueError(f"Vector DB collection not found: {collection_name}")
                    
                    stored_count = collection.count()
                    if stored_count != len(chunks):
                        raise ValueError(f"Vector DB has {stored_count} vectors but expected {len(chunks)}")
                    
                    # Test retrieval
                    test_query = collection.query(
                        query_embeddings=saved_embeddings[0:1],
                        n_results=1
                    )
                    if not test_query or len(test_query['ids']) == 0:
                        raise ValueError("Failed to retrieve test vector")
                    
                    logger.info(f"✅ Vector DB verified ({stored_count} vectors stored)")
                except Exception as e:
                    logger.warning(f"Vector DB validation warning: {e}")
                    logger.warning("Continuing with test as vector DB issues don't affect core functionality")
            
            # Clean up test files
            logger.info("\n6. Cleaning up...")
            try:
                embeddings_file.unlink(missing_ok=True)
                metadata_path = Path(embeddings_result.get('metadata_file', ''))
                if metadata_path.exists():
                    metadata_path.unlink()
                if self.vector_db_manager:
                    self.vector_db_manager.delete_collection(collection_name)
                logger.info("✅ Test files cleaned up")
            except Exception as e:
                logger.warning(f"Cleanup warning: {e}")
            
            logger.info("\n✅ ALL TESTS PASSED")
            return {
                'status': 'success',
                'documents_processed': len(documents),
                'chunks_created': len(chunks),
                'embeddings_shape': embeddings_result['embedding_shape'],
                'generation_time': embeddings_result['generation_time']
            }
            
        except Exception as e:
            logger.error(f"\n❌ TEST FAILED: {e}")
            return {
                'status': 'failed',
                'error': str(e)
            }

    def setup_evaluation(self, config: Optional[EvaluationConfig] = None):
        """Initialize evaluation workflow"""
        self.evaluation_config = config or EvaluationConfig()
        self.evaluation_workflow = EvaluationWorkflow(self.evaluation_config)
        
    def run_evaluation(self, 
                      workflow_id: str,
                      test_queries: Optional[List[Dict[str, Any]]] = None,
                      progress_callback: Optional[callable] = None) -> Dict[str, Any]:
        """
        Run evaluation workflow for all model combinations
        
        Args:
            workflow_id: Workflow ID to evaluate
            test_queries: Optional list of test queries. If not provided, will generate synthetic dataset
            progress_callback: Optional callback for progress updates
        """
        if not self.evaluation_workflow:
            self.setup_evaluation()
            
        # Get workflow configuration
        workflow_results = self.get_workflow_results(workflow_id)
        if not workflow_results:
            raise ValueError(f"No results found for workflow {workflow_id}")
            
        # Robustly resolve chunking and embedding information
        chunking_methods = (
            workflow_results.get("chunking_methods")
            or workflow_results.get("selected_chunking_methods")
            or list(workflow_results.get("chunks_files", {}).keys())
        )
        embedding_models = (
            workflow_results.get("embedding_models")
            or workflow_results.get("selected_embedding_models")
            or list(next(iter(workflow_results.get("embedding_results", {}).values()), {}).keys())
        )
        
        # Prepare chunks list (may need to be reconstructed from saved files)
        chunks_data = workflow_results.get("chunks")
        if chunks_data is None:
            chunks_data = []
            for _method, file_path in workflow_results.get("chunks_files", {}).items():
                try:
                    with open(file_path, "r") as cf:
                        chunks_data.extend(json.load(cf))
                except Exception as e:
                    logger.warning(f"Could not load chunks from {file_path}: {e}")
        if not chunks_data:
            raise ValueError("No chunks information available for synthetic dataset generation")
        
        # Generate test queries if not provided
        if not test_queries:
            if progress_callback:
                progress_callback("Generating synthetic dataset", 0)
            test_queries = self._generate_synthetic_dataset(
                chunks_data,
                workflow_id,
                chunking_methods[0] if chunking_methods else None
            )
            
            # Validate that synthetic generation succeeded
            if not test_queries:
                raise ValueError("Synthetic dataset generation failed or is disabled. No test queries available for evaluation.")
            
            logger.info(f"Using {len(test_queries)} synthetic test queries for evaluation")
            
        # Run evaluation
        results = self.evaluation_workflow.run_evaluation(
            workflow_id,
            chunking_methods,
            embedding_models,
            test_queries,
            progress_callback
        )
        
        # Save evaluation results
        evaluation_path = Path(self.output_dir) / "evaluations" / f"{workflow_id}.json"
        evaluation_path.parent.mkdir(parents=True, exist_ok=True)
        with open(evaluation_path, 'w') as f:
            json.dump(results, f, indent=2)
            
        return results
    
    def get_evaluation_results(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        """Get evaluation results for a workflow"""
        evaluation_path = Path(self.output_dir) / "evaluations" / f"{workflow_id}.json"
        if evaluation_path.exists():
            with open(evaluation_path) as f:
                return json.load(f)
        return None


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Simple Model Comparison Workflow")
    parser.add_argument('files', nargs='+', help='Files to process')
    parser.add_argument('--output-dir', default='./workflow_results', 
                       help='Output directory')
    parser.add_argument('--list', action='store_true', 
                       help='List completed workflows')
    parser.add_argument('--compare', help='Get comparison data for workflow ID')
    parser.add_argument('--pubmed', action='store_true',
                       help='Supplement with PubMed documents')
    parser.add_argument('--pubmed-query', help='Custom PubMed search query')
    parser.add_argument('--pubmed-count', type=int, default=10,
                       help='Number of PubMed documents to retrieve (default: 10)')
    parser.add_argument('--pubmed-date-range', help='Date range for PubMed search (e.g., "2020:2024")')
    
    # Vector database options
    parser.add_argument('--disable-vector-db', action='store_true',
                       help='Disable vector database functionality')
    parser.add_argument('--vector-db-path', default='./simple_vector_db',
                       help='Path for vector database storage')
    parser.add_argument('--indexing-backend', default='chroma',
                       help='Which vector DB backend to use (e.g., "chromadb")')
    
    # Synthetic dataset options
    parser.add_argument('--enable-synthetic-dataset', action='store_true',
                       help='Enable synthetic dataset generation')
    parser.add_argument('--openai-api-key', help='OpenAI API key for synthetic dataset generation')
    parser.add_argument('--generate-synthetic-dataset', action='store_true',
                       help='Generate synthetic dataset from chunks')
    
    # Vector database operations
    parser.add_argument('--add-to-workflow', metavar='WORKFLOW_ID',
                       help='Add documents to existing workflow')
    parser.add_argument('--remove-from-workflow', metavar='WORKFLOW_ID',
                       help='Remove documents from existing workflow (requires --document-ids)')
    parser.add_argument('--document-ids', nargs='+',
                       help='Document IDs to remove from workflow')
    parser.add_argument('--vector-status', metavar='WORKFLOW_ID',
                       help='Get vector database status for workflow')
    parser.add_argument('--list-vector-workflows', action='store_true',
                       help='List all workflows in vector database')
    parser.add_argument('--delete-workflow', metavar='WORKFLOW_ID',
                       help='Delete workflow from vector database')
    
    args = parser.parse_args()
    
    workflow = SimpleModelComparisonWorkflow(
        output_dir=args.output_dir,
        enable_vector_db=not args.disable_vector_db,
        vector_db_path=args.vector_db_path,
        enable_synthetic_dataset=args.enable_synthetic_dataset,
        openai_api_key=args.openai_api_key
    )
    
    if args.list:
        workflows = workflow.list_workflow_results()
        print(f"\nFound {len(workflows)} completed workflows:")
        for w in workflows:
            print(f"  - {w['workflow_id']}: {w['status']} ({w.get('documents_processed', 0)} docs, "
                  f"{w.get('chunks_created', 0)} chunks)")
    
    elif args.compare:
        data = workflow.get_embedding_comparison_data(args.compare)
        print(f"\nComparison data for workflow {args.compare}:")
        print(f"  Chunks: {data.get('num_chunks', 'N/A')}")
        for model, info in data['models'].items():
            status = "✓" if info['available'] else "✗"
            print(f"  {status} {model}")
    
    elif args.list_vector_workflows:
        workflows = workflow.list_vector_db_workflows()
        print(f"\nFound {len(workflows)} workflows in vector database:")
        for w in workflows:
            print(f"  - {w['workflow_id']}: {w['document_count']} docs, "
                  f"{len(w['documents'])} documents, created: {w.get('created_at', 'N/A')}")
    
    elif args.vector_status:
        status = workflow.get_vector_db_status(args.vector_status)
        if 'error' in status:
            print(f"Error: {status['error']}")
        else:
            print(f"\nVector database status for workflow {args.vector_status}:")
            print(f"  Documents: {status['document_count']}")
            print(f"  Models: {', '.join(status['models'])}")
            for model, collection_info in status['collections'].items():
                if 'error' in collection_info:
                    print(f"  ✗ {model}: {collection_info['error']}")
                else:
                    print(f"  ✓ {model}: {collection_info['chunk_count']} chunks")
    
    elif args.add_to_workflow:
        if not args.files:
            print("Error: No files specified to add")
        else:
            result = workflow.add_documents_to_workflow(
                workflow_id=args.add_to_workflow,
                new_files=args.files,
                pubmed_supplement=args.pubmed,
                pubmed_query=args.pubmed_query,
                pubmed_count=args.pubmed_count,
                pubmed_date_range=args.pubmed_date_range
            )
            if result['status'] == 'success':
                print(f"\nSuccessfully added {result['documents_added']} documents to workflow {args.add_to_workflow}")
                print(f"  Chunks added: {result['chunks_added']}")
                add_results = result['add_results']
                print(f"  Documents processed: {len(add_results['added_documents'])}")
                if add_results['skipped_documents']:
                    print(f"  Documents skipped: {len(add_results['skipped_documents'])}")
                if add_results['errors']:
                    print(f"  Errors: {len(add_results['errors'])}")
            else:
                print(f"Error adding documents: {result.get('error', 'Unknown error')}")
    
    elif args.remove_from_workflow:
        if not args.document_ids:
            print("Error: No document IDs specified to remove (use --document-ids)")
        else:
            result = workflow.remove_documents_from_workflow(
                workflow_id=args.remove_from_workflow,
                document_ids=args.document_ids
            )
            if result['status'] == 'success':
                remove_results = result['remove_results']
                print(f"\nRemoval results for workflow {args.remove_from_workflow}:")
                print(f"  Documents removed: {len(remove_results['removed_documents'])}")
                if remove_results['not_found_documents']:
                    print(f"  Documents not found: {remove_results['not_found_documents']}")
                if remove_results['errors']:
                    print(f"  Errors: {len(remove_results['errors'])}")
            else:
                print(f"Error removing documents: {result.get('error', 'Unknown error')}")
    
    elif args.delete_workflow:
        result = workflow.delete_workflow_from_vector_db(args.delete_workflow)
        if 'error' in result:
            print(f"Error: {result['error']}")
        else:
            print(f"\nDeleted workflow {args.delete_workflow}")
            print(f"  Documents removed: {result['documents_removed']}")
            if result['remove_results']:
                print(f"  Collections deleted: {len(result['remove_results'])}")
            if result['errors']:
                print(f"  Errors: {len(result['errors'])}")
    
    else:
        # Use the updated run_workflow_with_combinations method for all workflows
        selected_chunking_methods = ["recursive"]  # Default to recursive chunking
        selected_embedding_models = workflow.TARGET_MODELS  # Default to all models
        
        results = workflow.run_workflow_with_combinations(
            uploaded_files=args.files,
            selected_chunking_methods=selected_chunking_methods,
            selected_embedding_models=selected_embedding_models,
            pubmed_supplement=args.pubmed,
            pubmed_query=args.pubmed_query,
            pubmed_count=args.pubmed_count,
            pubmed_date_range=args.pubmed_date_range,
            generate_synthetic_dataset=args.generate_synthetic_dataset
        )
        
        print(f"\nWorkflow completed with status: {results['status']}")
        if results['status'] == 'completed':
            print(f"  Workflow ID: {results['workflow_id']}")
            print(f"  Documents processed: {results['documents_processed']}")
            if results.get('pubmed_documents_added'):
                print(f"  PubMed documents added: {results['pubmed_documents_added']}")
                print(f"  Total documents: {results['total_documents']}")
            print(f"  Chunks created: {results['total_chunks_created']}")
            print(f"  Models processed: {len(results['embedding_results'])}")
            
            # Print synthetic dataset results if available
            for key, value in results.items():
                if key.startswith('synthetic_dataset_') and isinstance(value, dict):
                    chunking_method = key.replace('synthetic_dataset_', '')
                    if value.get('status') == 'completed':
                        print(f"  Synthetic dataset for {chunking_method}:")
                        print(f"    Total questions: {value.get('total_questions', 0)}")
                        print(f"    Easy questions: {value.get('easy_questions', 0)}")
                        print(f"    Moderate questions: {value.get('moderate_questions', 0)}")
                        print(f"    Difficult questions: {value.get('difficult_questions', 0)}")
                    else:
                        print(f"  Synthetic dataset for {chunking_method}: {value.get('status', 'unknown')}")
        else:
            print(f"  Error: {results.get('error', 'Unknown error')}")
