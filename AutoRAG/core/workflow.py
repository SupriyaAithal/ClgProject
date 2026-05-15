"""
Workflow manager component for coordinating document processing and embedding generation.
"""

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict, field
from datetime import datetime
import uuid
from pathlib import Path
import json
import time
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from . import RESULTS_DIR
from .document_processor import DocumentProcessor, Document
from .chunking import ChunkingEngine, Chunk
from .embedding import EmbeddingEngine, Embedding
from .vector_store import VectorStore
from .pubmed import PubMedRetriever, PubMedDocument, PubMedConfig
from .utils import safe_file_write, safe_file_read

logger = logging.getLogger(__name__)

@dataclass
class ModelComparison:
    """Model comparison results."""
    model1_id: str
    model2_id: str
    average_similarity: float
    chunk_similarities: List[float]
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'model1_id': self.model1_id,
            'model2_id': self.model2_id,
            'average_similarity': self.average_similarity,
            'chunk_similarities': self.chunk_similarities,
            'metadata': self.metadata
        }

@dataclass
class WorkflowConfig:
    """Workflow configuration."""
    chunking_methods: List[str]
    embedding_models: List[str]
    enable_vector_store: bool = True
    compare_models: bool = True
    pubmed: PubMedConfig = field(default_factory=PubMedConfig)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'chunking_methods': self.chunking_methods,
            'embedding_models': self.embedding_models,
            'enable_vector_store': self.enable_vector_store,
            'compare_models': self.compare_models,
            'pubmed': self.pubmed.to_dict()
        }

@dataclass
class WorkflowStatus:
    """Workflow status."""
    id: str
    status: str  # queued, running, completed, failed
    progress: str
    config: WorkflowConfig
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    error: Optional[str] = None
    results: Optional[Dict[str, Any]] = None
    model_comparisons: Optional[List[ModelComparison]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'id': self.id,
            'status': self.status,
            'progress': self.progress,
            'config': self.config.to_dict(),
            'created_at': self.created_at,
            'started_at': self.started_at,
            'completed_at': self.completed_at,
            'error': self.error,
            'results': self.results,
            'model_comparisons': [mc.to_dict() for mc in self.model_comparisons] if self.model_comparisons else None
        }

class WorkflowManager:
    """Manages document processing workflows."""
    
    def __init__(self):
        """Initialize workflow manager."""
        # Components
        self.doc_processor = DocumentProcessor()
        self.chunking_engine = ChunkingEngine()
        self.embedding_engine = EmbeddingEngine()
        self.vector_store = VectorStore()
        
        # Status tracking
        self.status_dir = RESULTS_DIR / 'workflow_status'
        self.status_dir.mkdir(exist_ok=True)
    
    def create_workflow(self, file_paths: List[str], config: WorkflowConfig) -> Dict[str, Any]:
        """Create and run a new workflow synchronously."""
        try:
            # Generate workflow ID
            workflow_id = str(uuid.uuid4())
            
            # Create initial status
            status = WorkflowStatus(
                id=workflow_id,
                status='running',
                progress='Starting workflow...',
                config=config,
                created_at=datetime.now().isoformat(),
                started_at=datetime.now().isoformat()
            )
            self._save_status(status)
            
            # Run workflow synchronously
            results = self._run_workflow(workflow_id, file_paths, config)
            
            logger.info(f"Completed workflow {workflow_id}")
            return results
            
        except Exception as e:
            logger.error(f"Error creating workflow: {e}")
            raise
    
    def get_status(self, workflow_id: str) -> Optional[WorkflowStatus]:
        """Get workflow status."""
        try:
            return self._load_status(workflow_id)
        except Exception as e:
            logger.error(f"Error getting status for {workflow_id}: {e}")
            return None
    
    def list_workflows(self) -> List[WorkflowStatus]:
        """List all workflows."""
        try:
            workflows = []
            for status_file in self.status_dir.glob('*.json'):
                try:
                    workflow_id = status_file.stem
                    status = self._load_status(workflow_id)
                    if status:
                        workflows.append(status)
                except Exception as e:
                    logger.error(f"Error loading {status_file}: {e}")
            return sorted(workflows, key=lambda x: x.created_at, reverse=True)
        except Exception as e:
            logger.error(f"Error listing workflows: {e}")
            return []
    
    def cancel_workflow(self, workflow_id: str) -> bool:
        """Cancel a running workflow (not applicable for synchronous processing)."""
        logger.warning(f"Cannot cancel workflow {workflow_id} - synchronous processing")
        return False
    
    def _run_workflow(self, workflow_id: str, file_paths: List[str], 
                     config: WorkflowConfig) -> Dict[str, Any]:
        """Run workflow synchronously."""
        try:
            # Update status to running
            self._update_status(workflow_id, 'running', 'Processing documents...',
                              started_at=datetime.now().isoformat())
            
            # Process uploaded documents
            documents = self.doc_processor.process_documents(file_paths)
            if not documents:
                raise ValueError("No documents processed successfully")
            
            # Add PubMed documents if enabled
            if config.pubmed.enable and config.pubmed.selected_pmids:
                self._update_status(workflow_id, 'running', 'Fetching PubMed documents...')
                pubmed_retriever = PubMedRetriever()
                pubmed_docs = pubmed_retriever.fetch_documents(config.pubmed.selected_pmids)
                documents.extend(pubmed_docs)
            
            # Process each chunking method
            all_results = {
                'documents': len(documents),
                'combinations': []
            }
            
            # Store embeddings for comparison
            method_embeddings: Dict[str, Dict[str, List[Embedding]]] = {}
            
            for chunking_method in config.chunking_methods:
                self._update_status(workflow_id, 'running', 
                                  f'Creating chunks using {chunking_method}...')
                
                # Create chunks
                chunks = []
                for doc in documents:
                    doc_chunks = self.chunking_engine.create_chunks(doc, chunking_method)
                    chunks.extend(doc_chunks)
                
                # Store embeddings for this method
                method_embeddings[chunking_method] = {}
                
                # Process each embedding model
                for model_id in config.embedding_models:
                    self._update_status(workflow_id, 'running',
                                      f'Generating embeddings with {model_id}...')
                    
                    # Generate embeddings
                    embeddings = self.embedding_engine.generate_embeddings(chunks, model_id)
                    
                    # Store for comparison
                    method_embeddings[chunking_method][model_id] = embeddings
                    
                    # Store in vector database if enabled
                    if config.enable_vector_store:
                        self._update_status(workflow_id, 'running',
                                          f'Storing embeddings in vector database...')
                        self.vector_store.store_embeddings(embeddings, chunks)
                    
                    # Record results
                    combination_result = {
                        'chunking_method': chunking_method,
                        'embedding_model': model_id,
                        'chunks': len(chunks),
                        'embeddings': len(embeddings)
                    }
                    all_results['combinations'].append(combination_result)
            
            # Compare models if enabled and multiple models selected
            model_comparisons = []
            if config.compare_models and len(config.embedding_models) > 1:
                self._update_status(workflow_id, 'running', 'Comparing embedding models...')
                
                for chunking_method in config.chunking_methods:
                    embeddings_by_model = method_embeddings[chunking_method]
                    
                    # Compare each pair of models
                    for i, model1_id in enumerate(config.embedding_models):
                        for model2_id in config.embedding_models[i+1:]:
                            # Get embeddings
                            embeddings1 = embeddings_by_model[model1_id]
                            embeddings2 = embeddings_by_model[model2_id]
                            
                            # Convert to numpy arrays
                            vectors1 = np.array([e.vector for e in embeddings1])
                            vectors2 = np.array([e.vector for e in embeddings2])
                            
                            # Calculate similarities
                            similarities = []
                            for v1, v2 in zip(vectors1, vectors2):
                                sim = cosine_similarity(v1.reshape(1, -1), v2.reshape(1, -1))[0][0]
                                similarities.append(float(sim))
                            
                            # Create comparison result
                            comparison = ModelComparison(
                                model1_id=model1_id,
                                model2_id=model2_id,
                                average_similarity=float(np.mean(similarities)),
                                chunk_similarities=similarities,
                                metadata={
                                    'chunking_method': chunking_method,
                                    'num_chunks': len(similarities),
                                    'min_similarity': float(np.min(similarities)),
                                    'max_similarity': float(np.max(similarities)),
                                    'std_similarity': float(np.std(similarities))
                                }
                            )
                            model_comparisons.append(comparison)
            
            # Update status to completed
            self._update_status(workflow_id, 'completed', 'Workflow completed successfully!',
                              completed_at=datetime.now().isoformat(),
                              results=all_results,
                              model_comparisons=model_comparisons)
            
        except Exception as e:
            logger.error(f"Error in workflow {workflow_id}: {e}")
            self._update_status(workflow_id, 'failed', f'Workflow failed: {str(e)}',
                              error=str(e))
        
        # Return results
        return all_results
    
    def _get_status_path(self, workflow_id: str) -> Path:
        """Get path to status file."""
        return self.status_dir / f"{workflow_id}.json"
    
    def _save_status(self, status: WorkflowStatus) -> None:
        """Save workflow status to disk."""
        status_path = self._get_status_path(status.id)
        safe_file_write(status_path, json.dumps(status.to_dict(), indent=2))
    
    def _load_status(self, workflow_id: str) -> Optional[WorkflowStatus]:
        """Load workflow status from disk."""
        status_path = self._get_status_path(workflow_id)
        if status_path.exists():
            data = safe_file_read(status_path)
            if data:
                data_dict = json.loads(data)
                # Convert config dict back to WorkflowConfig
                config_dict = data_dict.pop('config')
                pubmed_dict = config_dict.pop('pubmed', {})
                pubmed_config = PubMedConfig(**pubmed_dict)
                config = WorkflowConfig(**config_dict, pubmed=pubmed_config)
                
                # Convert model comparisons dict back to ModelComparison objects
                model_comparisons_data = data_dict.pop('model_comparisons', None)
                model_comparisons = None
                if model_comparisons_data:
                    model_comparisons = [
                        ModelComparison(**mc_dict)
                        for mc_dict in model_comparisons_data
                    ]
                
                # Create WorkflowStatus with reconstructed objects
                return WorkflowStatus(
                    config=config,
                    **data_dict,
                    model_comparisons=model_comparisons
                )
        return None
    
    def _update_status(self, workflow_id: str, status: str, progress: str, **kwargs) -> None:
        """Update workflow status."""
        current_status = self._load_status(workflow_id)
        if current_status:
            # Update fields
            current_status.status = status
            current_status.progress = progress
            for key, value in kwargs.items():
                setattr(current_status, key, value)
            # Save updated status
            self._save_status(current_status)
    
    def __del__(self):
        """Cleanup on deletion."""
        # No cleanup needed for synchronous processing
        pass 