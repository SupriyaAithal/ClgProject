"""
Unified System for Model Comparison and Dynamic Database Management.
Integrates model selection workflow with incremental document management.
"""

import os
import json
import logging
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
from pathlib import Path
import hashlib
import shutil
from dataclasses import dataclass, asdict
import pickle

from .model_comparison.workflow_orchestrator import ModelComparisonWorkflow
from .model_comparison.base_evaluator import ModelInfo, EvaluationResult
from .document_manager import DocumentManager
from .llm_rag_pipeline import LLMRAGPipeline

@dataclass
class SystemConfig:
    """Configuration for the unified system."""
    # Database configuration
    chroma_persist_directory: str = "app/chroma"
    collection_name: str = "documents"
    
    # Model comparison configuration
    workflow_dir: str = "model_comparison_workflow"
    pubmed_email: Optional[str] = None
    pubmed_api_key: Optional[str] = None
    
    # Document management configuration
    metadata_file: str = "document_metadata.json"
    chunk_size: int = 512
    chunk_overlap: int = 100
    
    # System configuration
    log_level: str = "INFO"
    enable_reproducibility: bool = True
    enable_interpretability: bool = True
    backup_enabled: bool = True
    backup_interval: int = 24  # hours
    
    # RAG features configuration
    enable_rag_features: bool = True
    rag_features_available: List[str] = None
    
    def __post_init__(self):
        if self.rag_features_available is None:
            self.rag_features_available = ['query_expansion', 'hyde', 'reranker', 'baseline']

@dataclass
class SystemState:
    """Current state of the unified system."""
    current_best_model: Optional[str] = None
    last_evaluation_date: Optional[str] = None
    total_documents: int = 0
    total_chunks: int = 0
    system_version: str = "1.0.0"
    last_backup: Optional[str] = None
    evaluation_history: List[Dict[str, Any]] = None
    
    def __post_init__(self):
        if self.evaluation_history is None:
            self.evaluation_history = []

class UnifiedSystem:
    """
    Unified system integrating model comparison and dynamic database management.
    Provides reproducibility, robustness, and interpretability.
    """
    
    def __init__(self, config: SystemConfig = None):
        """
        Initialize the unified system.
        
        Args:
            config: System configuration
        """
        self.config = config or SystemConfig()
        self.logger = self._setup_logging()
        
        # Initialize components
        self.document_manager = DocumentManager(
            persist_directory=self.config.chroma_persist_directory,
            collection_name=self.config.collection_name
        )
        
        self.model_workflow = ModelComparisonWorkflow({
            'workflow_dir': self.config.workflow_dir,
            'pubmed_email': self.config.pubmed_email,
            'pubmed_api_key': self.config.pubmed_api_key
        })
        
        self.rag_pipeline = LLMRAGPipeline()
        
        # Initialize RAG features if enabled
        self.rag_orchestrator = None
        if self.config.enable_rag_features:
            self._initialize_rag_features()
        
        # Load or initialize system state
        self.state = self._load_system_state()
        
        # Setup reproducibility
        if self.config.enable_reproducibility:
            self._setup_reproducibility()
        
        self.logger.info("Unified system initialized successfully")
    
    def _setup_logging(self) -> logging.Logger:
        """Setup logging configuration."""
        logger = logging.getLogger('UnifiedSystem')
        logger.setLevel(getattr(logging, self.config.log_level))
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger
    
    def _setup_reproducibility(self):
        """Setup reproducibility features."""
        # Set random seeds
        import random
        import numpy as np
        import torch
        
        seed = 42
        random.seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
        
        # Create reproducibility directory
        self.reproducibility_dir = Path(self.config.workflow_dir) / "reproducibility"
        self.reproducibility_dir.mkdir(parents=True, exist_ok=True)
        
        # Save environment info
        self._save_environment_info()
    
    def _save_environment_info(self):
        """Save environment information for reproducibility."""
        import sys
        import platform
        
        env_info = {
            'python_version': sys.version,
            'platform': platform.platform(),
            'system_config': asdict(self.config),
            'timestamp': datetime.now().isoformat()
        }
        
        # Save package versions
        try:
            import pkg_resources
            installed_packages = [f"{d.project_name}=={d.version}" 
                                for d in pkg_resources.working_set]
            env_info['installed_packages'] = installed_packages
        except Exception as e:
            self.logger.warning(f"Could not get package versions: {e}")
        
        env_file = self.reproducibility_dir / "environment.json"
        with open(env_file, 'w') as f:
            json.dump(env_info, f, indent=2)
    
    def _load_system_state(self) -> SystemState:
        """Load system state from file."""
        state_file = Path(self.config.workflow_dir) / "system_state.json"
        
        if state_file.exists():
            try:
                with open(state_file, 'r') as f:
                    state_data = json.load(f)
                return SystemState(**state_data)
            except Exception as e:
                self.logger.warning(f"Could not load system state: {e}")
        
        return SystemState()
    
    def _save_system_state(self):
        """Save current system state to file."""
        state_file = Path(self.config.workflow_dir) / "system_state.json"
        
        try:
            with open(state_file, 'w') as f:
                json.dump(asdict(self.state), f, indent=2)
        except Exception as e:
            self.logger.error(f"Could not save system state: {e}")
    
    def add_documents(self, documents: List[Dict[str, Any]], 
                     chunking_strategy: str = "recursive") -> Dict[str, Any]:
        """
        Add documents to the system with automatic model evaluation.
        
        Args:
            documents: List of documents to add
            chunking_strategy: Chunking strategy to use
            
        Returns:
            Results of document addition and model evaluation
        """
        self.logger.info(f"Adding {len(documents)} documents to unified system")
        
        results = {
            'documents_added': 0,
            'chunks_created': 0,
            'model_evaluation_triggered': False,
            'best_model_updated': False,
            'errors': []
        }
        
        try:
            # Add documents using document manager
            doc_results = self.document_manager.add_documents(
                documents, chunking_strategy
            )
            
            results['documents_added'] = doc_results['documents_added']
            results['chunks_created'] = doc_results['chunks_created']
            
            # Update system state
            self.state.total_documents += results['documents_added']
            self.state.total_chunks += results['chunks_created']
            
            # Check if model evaluation should be triggered
            if self._should_evaluate_models():
                self.logger.info("Triggering model evaluation due to new documents")
                results['model_evaluation_triggered'] = True
                
                eval_results = self._evaluate_models_with_current_corpus()
                results['evaluation_results'] = eval_results
                
                if eval_results['best_model_changed']:
                    results['best_model_updated'] = True
                    self._update_best_model(eval_results['best_model'])
            
            # Save system state
            self._save_system_state()
            
            # Create backup if needed
            if self.config.backup_enabled:
                self._create_backup()
            
        except Exception as e:
            self.logger.error(f"Error adding documents: {e}")
            results['errors'].append(str(e))
        
        return results
    
    def remove_documents(self, document_ids: List[str]) -> Dict[str, Any]:
        """
        Remove documents from the system.
        
        Args:
            document_ids: List of document IDs to remove
            
        Returns:
            Results of document removal
        """
        self.logger.info(f"Removing {len(document_ids)} documents from unified system")
        
        results = {
            'documents_removed': 0,
            'chunks_removed': 0,
            'errors': []
        }
        
        try:
            # Remove documents using document manager
            doc_results = self.document_manager.remove_documents(document_ids)
            
            results['documents_removed'] = doc_results['documents_removed']
            results['chunks_removed'] = doc_results['chunks_removed']
            
            # Update system state
            self.state.total_documents -= results['documents_removed']
            self.state.total_chunks -= results['chunks_removed']
            
            # Save system state
            self._save_system_state()
            
        except Exception as e:
            self.logger.error(f"Error removing documents: {e}")
            results['errors'].append(str(e))
        
        return results
    
    def update_documents(self, documents: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Update existing documents in the system.
        
        Args:
            documents: List of documents to update
            
        Returns:
            Results of document update
        """
        self.logger.info(f"Updating {len(documents)} documents in unified system")
        
        results = {
            'documents_updated': 0,
            'chunks_updated': 0,
            'model_evaluation_triggered': False,
            'errors': []
        }
        
        try:
            # Update documents using document manager
            doc_results = self.document_manager.update_documents(documents)
            
            results['documents_updated'] = doc_results['documents_updated']
            results['chunks_updated'] = doc_results['chunks_updated']
            
            # Check if model evaluation should be triggered
            if self._should_evaluate_models():
                self.logger.info("Triggering model evaluation due to document updates")
                results['model_evaluation_triggered'] = True
                
                eval_results = self._evaluate_models_with_current_corpus()
                results['evaluation_results'] = eval_results
                
                if eval_results['best_model_changed']:
                    self._update_best_model(eval_results['best_model'])
            
            # Save system state
            self._save_system_state()
            
        except Exception as e:
            self.logger.error(f"Error updating documents: {e}")
            results['errors'].append(str(e))
        
        return results
    
    def _should_evaluate_models(self) -> bool:
        """
        Determine if model evaluation should be triggered.
        
        Returns:
            True if models should be evaluated
        """
        # Evaluate if:
        # 1. No best model exists
        # 2. Last evaluation was more than 7 days ago
        # 3. Significant changes in corpus (e.g., >20% new documents)
        
        if not self.state.current_best_model:
            return True
        
        if self.state.last_evaluation_date:
            last_eval = datetime.fromisoformat(self.state.last_evaluation_date)
            days_since_eval = (datetime.now() - last_eval).days
            if days_since_eval >= 7:
                return True
        
        return False
    
    def _evaluate_models_with_current_corpus(self) -> Dict[str, Any]:
        """
        Evaluate models using the current corpus.
        
        Returns:
            Evaluation results
        """
        self.logger.info("Evaluating models with current corpus")
        
        # Get current corpus
        corpus = self._get_current_corpus()
        
        if not corpus:
            self.logger.warning("No documents in corpus for evaluation")
            return {
                'best_model_changed': False,
                'best_model': self.state.current_best_model,
                'error': 'No documents in corpus'
            }
        
        # Define models to evaluate
        models_to_evaluate = [
            "sentence-transformers/all-MiniLM-L6-v2",
            "BAAI/bge-large-en-v1.5",
            "Alibaba-NLP/gte-large-en-v1.5"
        ]
        
        # Run model comparison workflow
        try:
            workflow_results = self.model_workflow.run_complete_workflow(
                topic="current_corpus",
                base_models=models_to_evaluate,
                uploaded_documents=corpus,
                pubmed_supplement=False,  # Use only current corpus
                fine_tune_models=True,
                max_documents=len(corpus)
            )
            
            # Check if best model changed
            new_best_model = workflow_results.get('best_model', {}).get('name')
            best_model_changed = new_best_model != self.state.current_best_model
            
            # Update evaluation history
            self.state.evaluation_history.append({
                'date': datetime.now().isoformat(),
                'corpus_size': len(corpus),
                'best_model': new_best_model,
                'overall_score': workflow_results.get('best_model', {}).get('overall_score'),
                'workflow_results': workflow_results
            })
            
            # Update last evaluation date
            self.state.last_evaluation_date = datetime.now().isoformat()
            
            return {
                'best_model_changed': best_model_changed,
                'best_model': new_best_model,
                'workflow_results': workflow_results,
                'corpus_size': len(corpus)
            }
            
        except Exception as e:
            self.logger.error(f"Model evaluation failed: {e}")
            return {
                'best_model_changed': False,
                'best_model': self.state.current_best_model,
                'error': str(e)
            }
    
    def _get_current_corpus(self) -> List[Dict[str, Any]]:
        """
        Get current corpus from the document manager.
        
        Returns:
            List of documents in current corpus
        """
        try:
            # Get all documents from the collection
            collection = self.document_manager.client.get_collection(
                self.config.collection_name
            )
            
            # Get all documents (this is a simplified approach)
            # In practice, you might want to implement pagination
            results = collection.get()
            
            documents = []
            if results and 'documents' in results:
                for i, doc in enumerate(results['documents']):
                    documents.append({
                        'id': results['ids'][i] if 'ids' in results else f"doc_{i}",
                        'content': doc,
                        'metadata': results['metadatas'][i] if 'metadatas' in results else {}
                    })
            
            return documents
            
        except Exception as e:
            self.logger.error(f"Error getting current corpus: {e}")
            return []
    
    def _update_best_model(self, new_best_model: str):
        """
        Update the best model and migrate the database if needed.
        
        Args:
            new_best_model: Name of the new best model
        """
        if new_best_model == self.state.current_best_model:
            return
        
        self.logger.info(f"Updating best model from {self.state.current_best_model} to {new_best_model}")
        
        # Update state
        self.state.current_best_model = new_best_model
        
        # Migrate database to new model if needed
        self._migrate_database_to_new_model(new_best_model)
    
    def _migrate_database_to_new_model(self, new_model: str):
        """
        Migrate database embeddings to new model.
        
        Args:
            new_model: New model to migrate to
        """
        self.logger.info(f"Migrating database to new model: {new_model}")
        
        try:
            # Get current corpus
            corpus = self._get_current_corpus()
            
            if not corpus:
                self.logger.warning("No documents to migrate")
                return
            
            # Create new collection with new model
            new_collection_name = f"{self.config.collection_name}_{new_model.replace('/', '_')}"
            
            # Initialize new document manager with new model
            new_doc_manager = DocumentManager(
                persist_directory=self.config.chroma_persist_directory,
                collection_name=new_collection_name
            )
            
            # Re-embed all documents with new model
            for doc in corpus:
                new_doc_manager.add_documents([doc])
            
            # Update configuration to use new collection
            self.config.collection_name = new_collection_name
            self.document_manager = new_doc_manager
            
            self.logger.info(f"Successfully migrated to new model: {new_model}")
            
        except Exception as e:
            self.logger.error(f"Database migration failed: {e}")
            # Revert to previous model
            self.state.current_best_model = self.state.current_best_model
    
    def _create_backup(self):
        """Create system backup."""
        if not self.config.backup_enabled:
            return
        
        try:
            backup_dir = Path(self.config.workflow_dir) / "backups"
            backup_dir.mkdir(exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = backup_dir / f"backup_{timestamp}"
            backup_path.mkdir(exist_ok=True)
            
            # Backup ChromaDB
            chroma_backup = backup_path / "chroma"
            if Path(self.config.chroma_persist_directory).exists():
                shutil.copytree(
                    self.config.chroma_persist_directory,
                    chroma_backup
                )
            
            # Backup system state
            state_backup = backup_path / "system_state.json"
            with open(state_backup, 'w') as f:
                json.dump(asdict(self.state), f, indent=2)
            
            # Backup configuration
            config_backup = backup_path / "config.json"
            with open(config_backup, 'w') as f:
                json.dump(asdict(self.config), f, indent=2)
            
            self.state.last_backup = datetime.now().isoformat()
            self.logger.info(f"Backup created: {backup_path}")
            
        except Exception as e:
            self.logger.error(f"Backup creation failed: {e}")
    
    def get_system_status(self) -> Dict[str, Any]:
        """
        Get current system status.
        
        Returns:
            System status information
        """
        return {
            'system_version': self.state.system_version,
            'current_best_model': self.state.current_best_model,
            'last_evaluation_date': self.state.last_evaluation_date,
            'total_documents': self.state.total_documents,
            'total_chunks': self.state.total_chunks,
            'last_backup': self.state.last_backup,
            'evaluation_history_count': len(self.state.evaluation_history),
            'config': asdict(self.config)
        }
    
    def get_evaluation_history(self) -> List[Dict[str, Any]]:
        """
        Get model evaluation history.
        
        Returns:
            List of evaluation records
        """
        return self.state.evaluation_history
    
    def force_model_evaluation(self, topic: str = None, 
                             base_models: List[str] = None) -> Dict[str, Any]:
        """
        Force model evaluation regardless of triggers.
        
        Args:
            topic: Optional topic for evaluation
            base_models: Optional list of models to evaluate
            
        Returns:
            Evaluation results
        """
        self.logger.info("Forcing model evaluation")
        
        # Get current corpus
        corpus = self._get_current_corpus()
        
        if not corpus:
            return {
                'error': 'No documents in corpus for evaluation'
            }
        
        # Use provided models or defaults
        if not base_models:
            base_models = [
                "sentence-transformers/all-MiniLM-L6-v2",
                "BAAI/bge-large-en-v1.5",
                "Alibaba-NLP/gte-large-en-v1.5"
            ]
        
        # Use provided topic or generate from corpus
        if not topic:
            topic = "corpus_evaluation"
        
        # Run evaluation
        workflow_results = self.model_workflow.run_complete_workflow(
            topic=topic,
            base_models=base_models,
            uploaded_documents=corpus,
            pubmed_supplement=False,
            fine_tune_models=True,
            max_documents=len(corpus)
        )
        
        # Update state
        new_best_model = workflow_results.get('best_model', {}).get('name')
        best_model_changed = new_best_model != self.state.current_best_model
        
        if best_model_changed:
            self._update_best_model(new_best_model)
        
        # Update evaluation history
        self.state.evaluation_history.append({
            'date': datetime.now().isoformat(),
            'corpus_size': len(corpus),
            'best_model': new_best_model,
            'overall_score': workflow_results.get('best_model', {}).get('overall_score'),
            'workflow_results': workflow_results,
            'forced_evaluation': True
        })
        
        self.state.last_evaluation_date = datetime.now().isoformat()
        self._save_system_state()
        
        return {
            'best_model_changed': best_model_changed,
            'best_model': new_best_model,
            'workflow_results': workflow_results,
            'corpus_size': len(corpus)
        }
    
    def query_system(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Query the system using the current best model.
        
        Args:
            query: Query string
            top_k: Number of results to return
            
        Returns:
            Query results
        """
        if not self.state.current_best_model:
            return {
                'error': 'No best model available. Please run model evaluation first.'
            }
        
        try:
            # Use RAG pipeline with current best model
            results = self.rag_pipeline.query(
                query=query,
                top_k=top_k,
                collection_name=self.config.collection_name
            )
            
            return {
                'query': query,
                'model_used': self.state.current_best_model,
                'results': results,
                'total_documents': self.state.total_documents
            }
            
        except Exception as e:
            self.logger.error(f"Query failed: {e}")
            return {
                'error': str(e),
                'query': query,
                'model_used': self.state.current_best_model
            }
    
    def get_interpretability_report(self) -> Dict[str, Any]:
        """
        Generate interpretability report for the system.
        
        Returns:
            Interpretability report
        """
        if not self.config.enable_interpretability:
            return {
                'error': 'Interpretability is disabled in configuration'
            }
        
        report = {
            'system_overview': {
                'version': self.state.system_version,
                'current_best_model': self.state.current_best_model,
                'total_documents': self.state.total_documents,
                'total_chunks': self.state.total_chunks
            },
            'model_evaluation_history': {
                'total_evaluations': len(self.state.evaluation_history),
                'last_evaluation': self.state.last_evaluation_date,
                'evaluation_frequency': self._calculate_evaluation_frequency()
            },
            'corpus_analysis': self._analyze_corpus(),
            'model_performance_trends': self._analyze_performance_trends(),
            'system_health': self._assess_system_health()
        }
        
        return report
    
    def _calculate_evaluation_frequency(self) -> Dict[str, Any]:
        """Calculate evaluation frequency statistics."""
        if len(self.state.evaluation_history) < 2:
            return {'average_days_between_evaluations': None}
        
        dates = [datetime.fromisoformat(eval_record['date']) 
                for eval_record in self.state.evaluation_history]
        dates.sort()
        
        intervals = []
        for i in range(1, len(dates)):
            interval = (dates[i] - dates[i-1]).days
            intervals.append(interval)
        
        return {
            'average_days_between_evaluations': sum(intervals) / len(intervals),
            'min_interval': min(intervals),
            'max_interval': max(intervals)
        }
    
    def _analyze_corpus(self) -> Dict[str, Any]:
        """Analyze current corpus characteristics."""
        corpus = self._get_current_corpus()
        
        if not corpus:
            return {'error': 'No corpus available'}
        
        # Basic statistics
        total_chars = sum(len(doc.get('content', '')) for doc in corpus)
        avg_doc_length = total_chars / len(corpus) if corpus else 0
        
        # Document types (based on metadata)
        doc_types = {}
        for doc in corpus:
            doc_type = doc.get('metadata', {}).get('source', 'unknown')
            doc_types[doc_type] = doc_types.get(doc_type, 0) + 1
        
        return {
            'total_documents': len(corpus),
            'average_document_length': avg_doc_length,
            'document_types': doc_types,
            'total_characters': total_chars
        }
    
    def _analyze_performance_trends(self) -> Dict[str, Any]:
        """Analyze model performance trends over time."""
        if len(self.state.evaluation_history) < 2:
            return {'error': 'Insufficient evaluation history'}
        
        scores = [eval_record.get('overall_score', 0) 
                 for eval_record in self.state.evaluation_history]
        
        return {
            'performance_trend': 'improving' if scores[-1] > scores[0] else 'declining',
            'best_score': max(scores),
            'worst_score': min(scores),
            'average_score': sum(scores) / len(scores),
            'score_variance': self._calculate_variance(scores)
        }
    
    def _calculate_variance(self, values: List[float]) -> float:
        """Calculate variance of a list of values."""
        if len(values) < 2:
            return 0.0
        
        mean = sum(values) / len(values)
        squared_diff_sum = sum((x - mean) ** 2 for x in values)
        return squared_diff_sum / (len(values) - 1)
    
    def _assess_system_health(self) -> Dict[str, Any]:
        """Assess overall system health."""
        health_issues = []
        
        # Check if backup is recent
        if self.state.last_backup:
            last_backup = datetime.fromisoformat(self.state.last_backup)
            days_since_backup = (datetime.now() - last_backup).days
            if days_since_backup > 7:
                health_issues.append(f"Backup is {days_since_backup} days old")
        
        # Check if evaluation is recent
        if self.state.last_evaluation_date:
            last_eval = datetime.fromisoformat(self.state.last_evaluation_date)
            days_since_eval = (datetime.now() - last_eval).days
            if days_since_eval > 14:
                health_issues.append(f"Model evaluation is {days_since_eval} days old")
        
        # Check corpus size
        if self.state.total_documents == 0:
            health_issues.append("No documents in corpus")
        
        return {
            'status': 'healthy' if not health_issues else 'needs_attention',
            'issues': health_issues,
            'recommendations': self._generate_recommendations(health_issues)
        }
    
    def _generate_recommendations(self, issues: List[str]) -> List[str]:
        """Generate recommendations based on health issues."""
        recommendations = []
        
        for issue in issues:
            if 'backup' in issue.lower():
                recommendations.append("Run system backup")
            elif 'evaluation' in issue.lower():
                recommendations.append("Run model evaluation")
            elif 'no documents' in issue.lower():
                recommendations.append("Add documents to the system")
        
        return recommendations
    
    # RAG Features Integration Methods
    
    def _initialize_rag_features(self):
        """Initialize RAG features orchestrator."""
        try:
            import sys
            from pathlib import Path
            
            # Add AutoRAG to path   
            AutoRAG_path = Path(__file__).parent.parent.parent / "AutoRAG"
            if AutoRAG_path.exists():
                sys.path.insert(0, str(AutoRAG_path))
            
            from evaluation.feature_orchestrator import create_feature_orchestrator
            from evaluation.config import EvaluationConfig
            
            # Create evaluation config based on system config
            eval_config = EvaluationConfig(
                top_k_retrieval=10,
                llm_temperature=0.0,
                llm_max_retries=2
            )
            
            self.rag_orchestrator = create_feature_orchestrator(eval_config)
            self.logger.info("RAG features orchestrator initialized successfully")
            
        except ImportError as e:
            self.logger.warning(f"RAG features not available: {e}")
            self.config.enable_rag_features = False
            self.rag_orchestrator = None
        except Exception as e:
            self.logger.error(f"Failed to initialize RAG features: {e}")
            self.config.enable_rag_features = False
            self.rag_orchestrator = None
    
    def get_available_rag_features(self) -> Dict[str, Any]:
        """Get available RAG features."""
        if not self.config.enable_rag_features or not self.rag_orchestrator:
            return {
                'enabled': False,
                'features': [],
                'error': 'RAG features not available'
            }
        
        return {
            'enabled': True,
            'features': self.config.rag_features_available,
            'orchestrator_available': self.rag_orchestrator is not None
        }
    
    def test_rag_features(self, 
                         features: List[str],
                         models: List[str] = None,
                         chunks: List[str] = None,
                         test_queries: List[str] = None) -> Dict[str, Any]:
        """
        Test RAG feature combinations using the orchestrator.
        
        Args:
            features: List of features to test
            models: List of models to use (defaults to current best model)
            chunks: List of chunk methods to use
            test_queries: List of test queries
            
        Returns:
            Results of RAG feature testing
        """
        if not self.config.enable_rag_features or not self.rag_orchestrator:
            return {
                'success': False,
                'error': 'RAG features not available'
            }
        
        try:
            # Use defaults if not provided
            if models is None:
                models = [self.state.current_best_model] if self.state.current_best_model else ['BAAI/bge-large-en-v1.5']
            
            if chunks is None:
                chunks = ['semantic', 'recursive']
            
            if test_queries is None:
                test_queries = [
                    "What is the main topic of the documents?",
                    "How does the treatment work?",
                    "What are the side effects?"
                ]
            
            # Generate workflow ID
            workflow_id = f"unified_rag_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            # Test the feature combination
            results = self.rag_orchestrator.test_feature_combination(
                features=features,
                models=models,
                chunks=chunks,
                test_queries=test_queries,
                workflow_id=workflow_id
            )
            
            # Convert results to serializable format
            serializable_results = {}
            for combo_key, combo_results in results.items():
                serializable_results[combo_key] = []
                for result in combo_results:
                    serializable_results[combo_key].append({
                        'combination': {
                            'features': result.combination.features,
                            'name': result.combination.name,
                            'description': result.combination.description
                        },
                        'model_name': result.model_name,
                        'chunk_method': result.chunk_method,
                        'metrics': result.metrics,
                        'execution_time': result.execution_time,
                        'error': result.error,
                        'timestamp': result.timestamp
                    })
            
            # Log the test results
            self.logger.info(f"RAG feature test completed: {workflow_id}")
            
            # Add to evaluation history
            self.state.evaluation_history.append({
                'timestamp': datetime.now().isoformat(),
                'type': 'rag_features',
                'workflow_id': workflow_id,
                'features_tested': features,
                'models_tested': models,
                'chunks_tested': chunks,
                'results_count': len(serializable_results)
            })
            
            # Save system state
            self._save_system_state()
            
            return {
                'success': True,
                'workflow_id': workflow_id,
                'features_tested': features,
                'results': serializable_results,
                'summary': {
                    'total_combinations': len(results),
                    'successful_tests': sum(1 for combo_results in results.values() 
                                           for result in combo_results if result.error is None),
                    'failed_tests': sum(1 for combo_results in results.values() 
                                       for result in combo_results if result.error is not None)
                }
            }
            
        except Exception as e:
            self.logger.error(f"RAG feature test failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def run_comprehensive_rag_evaluation(self,
                                        max_features: int = 3,
                                        include_baseline: bool = True) -> Dict[str, Any]:
        """
        Run comprehensive RAG feature evaluation.
        
        Args:
            max_features: Maximum number of features per combination
            include_baseline: Whether to include baseline (no features)
            
        Returns:
            Results of comprehensive evaluation
        """
        if not self.config.enable_rag_features or not self.rag_orchestrator:
            return {
                'success': False,
                'error': 'RAG features not available'
            }
        
        try:
            # Get all valid feature combinations
            combinations = self.rag_orchestrator.generate_feature_combinations(
                include_baseline=include_baseline,
                max_features=max_features
            )
            
            self.logger.info(f"Running comprehensive RAG evaluation with {len(combinations)} combinations")
            
            # Use current best model if available
            models = [self.state.current_best_model] if self.state.current_best_model else ['BAAI/bge-large-en-v1.5']
            chunks = ['semantic', 'recursive']
            
            workflow_id = f"unified_comprehensive_rag_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            # Test all valid combinations
            all_results = {}
            successful_combinations = 0
            failed_combinations = 0
            
            for combo in combinations:
                if not combo.is_valid:
                    self.logger.warning(f"Skipping invalid combination: {combo.name}")
                    continue
                
                try:
                    combo_results = self.rag_orchestrator.test_feature_combination(
                        features=combo.features,
                        models=models,
                        chunks=chunks,
                        workflow_id=f"{workflow_id}_{combo.name.replace(' ', '_')}"
                    )
                    
                    # Merge results
                    for key, value in combo_results.items():
                        if key not in all_results:
                            all_results[key] = []
                        all_results[key].extend(value)
                    
                    successful_combinations += 1
                    
                except Exception as e:
                    self.logger.error(f"Failed to test combination {combo.name}: {e}")
                    failed_combinations += 1
            
            # Convert results to serializable format
            serializable_results = {}
            for combo_key, combo_results in all_results.items():
                serializable_results[combo_key] = []
                for result in combo_results:
                    serializable_results[combo_key].append({
                        'combination': {
                            'features': result.combination.features,
                            'name': result.combination.name,
                            'description': result.combination.description
                        },
                        'model_name': result.model_name,
                        'chunk_method': result.chunk_method,
                        'metrics': result.metrics,
                        'execution_time': result.execution_time,
                        'error': result.error,
                        'timestamp': result.timestamp
                    })
            
            # Add to evaluation history
            self.state.evaluation_history.append({
                'timestamp': datetime.now().isoformat(),
                'type': 'comprehensive_rag_evaluation',
                'workflow_id': workflow_id,
                'combinations_tested': successful_combinations,
                'combinations_failed': failed_combinations,
                'max_features': max_features,
                'include_baseline': include_baseline,
                'results_count': len(serializable_results)
            })
            
            # Save system state
            self._save_system_state()
            
            return {
                'success': True,
                'workflow_id': workflow_id,
                'results': serializable_results,
                'summary': {
                    'total_combinations_tested': successful_combinations,
                    'failed_combinations': failed_combinations,
                    'total_test_results': sum(len(results) for results in all_results.values()),
                    'models_tested': models,
                    'chunks_tested': chunks,
                    'max_features': max_features,
                    'include_baseline': include_baseline
                }
            }
            
        except Exception as e:
            self.logger.error(f"Comprehensive RAG evaluation failed: {e}")
            return {
                'success': False,
                'error': str(e)
            } 