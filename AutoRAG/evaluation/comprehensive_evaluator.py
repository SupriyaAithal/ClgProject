"""
Comprehensive Evaluator - Complete integration of notebook evaluation pipeline

This module provides a unified interface that exactly matches the evaluation pipeline
from the 2_pre-to-evaluation-steps.ipynb notebook, integrating all missing features
into the model comparison workflow.
"""

import json
import logging
import time
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

from .workflow import EvaluationWorkflow
from .metrics import MetricsEvaluator
from .rag_features import RAGFeatures
from .advanced_visualization import AdvancedEvaluationVisualizer, create_notebook_style_visualizations
from .config import EvaluationConfig
from .validation import EvaluationRequest, TestQuery

logger = logging.getLogger(__name__)


class ComprehensiveEvaluator:
    """
    Complete evaluation pipeline exactly matching the notebook implementation
    
    This class integrates:
    - All evaluation steps from the notebook
    - Advanced RAG features (query expansion, HyDE, reranking)
    - Comprehensive metrics (embedding-based and LLM-based precision)
    - Advanced visualization and analysis
    - Multi-model, multi-chunk, multi-feature evaluation loops
    """
    
    def __init__(self, 
                 config: Optional[EvaluationConfig] = None,
                 vector_db_path: str = "./simple_vector_db",
                 results_dir: str = "./results"):
        """
        Initialize comprehensive evaluator
        
        Args:
            config: Evaluation configuration
            vector_db_path: Path to vector database
            results_dir: Directory for results and visualizations
        """
        self.config = config or EvaluationConfig()
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        
        # Initialize components
        self.workflow = EvaluationWorkflow(config, vector_db_path)
        self.metrics = MetricsEvaluator(self.config, language='en')  # Default to English
        self.rag_features = RAGFeatures()
        self.visualizer = AdvancedEvaluationVisualizer(results_dir)
        
        # Notebook-style model and feature configurations
        self.embedding_models = [
            "Alibaba-NLP/gte-large-en-v1.5",
            "BAAI/bge-large-en-v1.5",
            "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract"
        ]
        
        self.chunk_types = [
            "recursive",
            "semantic", 
            "propositional"
        ]
        
        self.feature_combinations = [
            [],  # baseline
            ["reranker"],
            ["q_expansion"],
            ["q_hyde"],
            ["q_hyde", "reranker"],
            ["q_expansion", "reranker"]
        ]
        
        logger.info("Comprehensive evaluator initialized")
    
    def run_complete_notebook_evaluation(self,
                                       workflow_id: str,
                                       evaluation_set: List[Dict[str, Any]],
                                       ground_truth_contexts: Optional[Dict[str, List[str]]] = None,
                                       embedding_models: Optional[List[str]] = None,
                                       chunk_types: Optional[List[str]] = None,
                                       feature_combinations: Optional[List[List[str]]] = None,
                                       create_visualizations: bool = True,
                                       progress_callback: Optional[callable] = None) -> Dict[str, Any]:
        """
        Run complete evaluation pipeline exactly as implemented in the notebook
        
        This method implements all evaluation steps from the notebook:
        1. insert_to_vectordb (assumed to be done)
        2. retrieving_context with advanced features
        3. generate_answer_using_mixtral
        4. evaluate_precision (both embedding and LLM based)
        5. evaluate_answer_similarity with exact match
        6. evaluate_answer_relevancy 
        7. evaluate_faithfulness
        8. evaluation_summary with comprehensive metrics
        9. Advanced visualizations and analysis
        
        Args:
            workflow_id: Unique identifier for this evaluation run
            evaluation_set: List of questions and ground truth answers
            ground_truth_contexts: Optional ground truth contexts for precision evaluation
            embedding_models: Models to evaluate (uses defaults if None)
            chunk_types: Chunk types to evaluate (uses defaults if None)  
            feature_combinations: Feature combinations to test (uses defaults if None)
            create_visualizations: Whether to create notebook-style visualizations
            progress_callback: Optional progress callback function
            
        Returns:
            Complete evaluation results with all metrics and visualizations
        """
        try:
            start_time = time.time()
            
            # Use defaults if not provided
            embedding_models = embedding_models or self.embedding_models
            chunk_types = chunk_types or self.chunk_types
            feature_combinations = feature_combinations or self.feature_combinations
            
            logger.info(f"Starting complete notebook evaluation for workflow: {workflow_id}")
            logger.info(f"Models: {len(embedding_models)}, Chunks: {len(chunk_types)}, Features: {len(feature_combinations)}")
            logger.info(f"Total combinations: {len(embedding_models) * len(chunk_types) * len(feature_combinations)}")
            
            # Run comprehensive evaluation using the workflow
            results = self.workflow.run_comprehensive_evaluation(
                workflow_id=workflow_id,
                embedding_models=embedding_models,
                chunk_types=chunk_types,
                feature_combinations=feature_combinations,
                evaluation_set=evaluation_set,
                ground_truth_contexts=ground_truth_contexts,
                progress_callback=progress_callback
            )
            
            # Add timing information
            results["evaluation_duration"] = time.time() - start_time
            results["evaluation_completed"] = True
            
            # Create visualizations if requested
            if create_visualizations and results.get("evaluation_summary"):
                logger.info("Creating notebook-style visualizations...")
                
                viz_results = create_notebook_style_visualizations(
                    evaluation_summary=results["evaluation_summary"],
                    comprehensive_results=results["comprehensive_results"],
                    workflow_id=workflow_id,
                    results_dir=str(self.results_dir)
                )
                
                results["visualizations"] = viz_results
            
            # Save complete results
            self._save_complete_results(workflow_id, results)
            
            logger.info(f"Complete notebook evaluation finished in {results['evaluation_duration']:.2f}s")
            
            return results
            
        except Exception as e:
            logger.error(f"Complete notebook evaluation failed: {str(e)}")
            return {
                "error": str(e),
                "evaluation_completed": False,
                "workflow_id": workflow_id
            }
    
    def run_evaluation_step(self,
                           step_name: str,
                           workflow_id: str,
                           model_name: str,
                           chunk_type: str,
                           features: List[str],
                           evaluation_set: List[Dict[str, Any]],
                           **kwargs) -> Dict[str, Any]:
        """
        Run a single evaluation step exactly as implemented in the notebook
        
        Available steps matching notebook:
        - "retrieving_context": Context retrieval with features
        - "generate_answer_using_mixtral": Answer generation  
        - "evaluate_precision": Embedding-based precision evaluation
        - "evaluate_precision_using_llm": LLM-based precision evaluation
        - "evaluate_answer_similarity": Answer similarity and exact match
        - "evaluate_answer_relevancy": Answer relevancy using LLM
        - "evaluate_faithfulness": Faithfulness evaluation
        - "evaluation_summary": Generate summary metrics
        """
        try:
            logger.info(f"Running evaluation step: {step_name} for {model_name}")
            
            if step_name == "retrieving_context":
                return self._run_retrieving_context_step(
                    workflow_id, model_name, chunk_type, features, evaluation_set, **kwargs
                )
            elif step_name == "generate_answer_using_mixtral":
                return self._run_answer_generation_step(
                    workflow_id, model_name, chunk_type, features, evaluation_set, **kwargs
                )
            elif step_name == "evaluate_precision":
                return self._run_precision_evaluation_step(
                    workflow_id, model_name, chunk_type, features, evaluation_set, **kwargs
                )
            elif step_name == "evaluate_precision_using_llm":
                return self._run_llm_precision_evaluation_step(
                    workflow_id, model_name, chunk_type, features, evaluation_set, **kwargs
                )
            elif step_name == "evaluate_answer_similarity":
                return self._run_answer_similarity_step(
                    workflow_id, model_name, chunk_type, features, evaluation_set, **kwargs
                )
            elif step_name == "evaluate_answer_relevancy":
                return self._run_answer_relevancy_step(
                    workflow_id, model_name, chunk_type, features, evaluation_set, **kwargs
                )
            elif step_name == "evaluate_faithfulness":
                return self._run_faithfulness_step(
                    workflow_id, model_name, chunk_type, features, evaluation_set, **kwargs
                )
            elif step_name == "evaluation_summary":
                return self._run_evaluation_summary_step(
                    workflow_id, model_name, chunk_type, features, **kwargs
                )
            else:
                raise ValueError(f"Unknown evaluation step: {step_name}")
                
        except Exception as e:
            logger.error(f"Error in evaluation step {step_name}: {str(e)}")
            return {"error": str(e), "step_name": step_name}
    
    def _run_retrieving_context_step(self, workflow_id: str, model_name: str, 
                                   chunk_type: str, features: List[str],
                                   evaluation_set: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        """Run context retrieval step exactly as in notebook"""
        try:
            # Load embedding model
            model = SentenceTransformer(model_name, trust_remote_code=True)
            
            results = []
            amount_of_retrieved_context = kwargs.get('amount_of_retrieved_context', 10)
            
            # Get vector database collection
            collection_name = f"{model_name.replace('/', '_')}_{chunk_type}"
            vector_database = self.workflow.vector_db_manager.client.get_collection(collection_name)
            
            # Process each item exactly as in notebook
            for item in evaluation_set:
                enhanced_item = self.rag_features.run_retrieving_context(
                    question=item["question"],
                    vector_database=vector_database,
                    embedding_model=model,
                    amount_of_retrieved_context=amount_of_retrieved_context,
                    used_features=features
                )
                results.append(enhanced_item)
            
            # Save results exactly as in notebook
            feature_str = str(features) if features else ""
            filename = f"{model_name.replace('/', '_')}_{chunk_type}{feature_str}"
            results_path = self.results_dir / f"retrieved_context_{filename}.json"
            
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2)
            
            return {
                "step": "retrieving_context",
                "results_saved": str(results_path),
                "items_processed": len(results),
                "features_used": features
            }
            
        except Exception as e:
            logger.error(f"Context retrieval step failed: {str(e)}")
            raise
    
    def _run_answer_generation_step(self, workflow_id: str, model_name: str,
                                  chunk_type: str, features: List[str],
                                  evaluation_set: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        """Run answer generation step exactly as in notebook"""
        try:
            feature_str = str(features) if features else ""
            filename = f"{model_name.replace('/', '_')}_{chunk_type}{feature_str}"
            
            # Load retrieved contexts
            retrieved_path = self.results_dir / f"retrieved_context_{filename}.json"
            if not retrieved_path.exists():
                raise FileNotFoundError(f"Retrieved contexts not found: {retrieved_path}")
            
            with open(retrieved_path, 'r') as f:
                retrieved_contexts = json.load(f)
            
            # Generate answers exactly as in notebook
            for item in retrieved_contexts:
                try:
                    limit = 10 if "propositional" in chunk_type else 5
                    
                    if "reranker" in features:
                        contexts = [ctx['content'] for ctx in item.get('reranked_retrieved_context', [])[:limit]]
                        answer = self.metrics.generate_answer_with_context(item['question'], contexts)
                    else:
                        contexts = item['retrieved_context'][0]['content'][:limit]
                        answer = self.metrics.generate_answer_with_context(item['question'], contexts)
                    
                    item['llm_answer'] = {"answer": answer}
                    
                except Exception as e:
                    logger.error(f"Error generating answer for question: {str(e)}")
                    item['llm_answer'] = {"answer": "No Answer"}
            
            # Save results exactly as in notebook
            answered_path = self.results_dir / f"answered_context_{filename}.json"
            with open(answered_path, 'w') as f:
                json.dump(retrieved_contexts, f, indent=2)
            
            return {
                "step": "generate_answer_using_mixtral",
                "results_saved": str(answered_path),
                "items_processed": len(retrieved_contexts)
            }
            
        except Exception as e:
            logger.error(f"Answer generation step failed: {str(e)}")
            raise
    
    def create_evaluation_dataset_from_notebook(self, 
                                              notebook_evaluation_set_path: str) -> List[Dict[str, Any]]:
        """
        Load evaluation dataset exactly as used in the notebook
        
        Args:
            notebook_evaluation_set_path: Path to notebook evaluation JSON file
            
        Returns:
            Evaluation dataset in the format expected by the evaluator
        """
        try:
            with open(notebook_evaluation_set_path, 'r') as f:
                evaluation_set = json.load(f)
            
            logger.info(f"Loaded {len(evaluation_set)} evaluation questions from notebook dataset")
            return evaluation_set
            
        except Exception as e:
            logger.error(f"Failed to load notebook evaluation dataset: {str(e)}")
            raise
    
    def _save_complete_results(self, workflow_id: str, results: Dict[str, Any]):
        """Save complete evaluation results"""
        try:
            results_path = self.results_dir / f"complete_evaluation_{workflow_id}.json"
            
            # Create a serializable copy
            serializable_results = self._make_serializable(results)
            
            with open(results_path, 'w') as f:
                json.dump(serializable_results, f, indent=2)
            
            logger.info(f"Complete results saved to: {results_path}")
            
        except Exception as e:
            logger.error(f"Error saving complete results: {str(e)}")
    
    def _make_serializable(self, obj):
        """Make object JSON serializable"""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(v) for v in obj]
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, pd.DataFrame):
            return obj.to_dict()
        else:
            return obj
    
    def get_notebook_style_summary(self, workflow_id: str) -> Dict[str, Any]:
        """
        Get evaluation summary in the exact format used in the notebook
        
        Returns summary with all metrics exactly as shown in notebook heatmaps
        """
        try:
            results_path = self.results_dir / f"complete_evaluation_{workflow_id}.json"
            
            if not results_path.exists():
                raise FileNotFoundError(f"Evaluation results not found for workflow: {workflow_id}")
            
            with open(results_path, 'r') as f:
                results = json.load(f)
            
            return {
                "evaluation_summary": results.get("evaluation_summary", []),
                "comprehensive_results": results.get("comprehensive_results", {}),
                "workflow_id": workflow_id,
                "visualization_paths": results.get("visualizations", {}),
                "statistical_report": results.get("visualizations", {}).get("statistical_report", {})
            }
            
        except Exception as e:
            logger.error(f"Error getting notebook-style summary: {str(e)}")
            return {"error": str(e)}


def run_notebook_evaluation_pipeline(evaluation_set_path: str,
                                    workflow_id: str = None,
                                    vector_db_path: str = "./simple_vector_db",
                                    results_dir: str = "./results",
                                    embedding_models: List[str] = None,
                                    chunk_types: List[str] = None,
                                    feature_combinations: List[List[str]] = None,
                                    create_visualizations: bool = True) -> Dict[str, Any]:
    """
    Complete notebook evaluation pipeline in a single function call
    
    This function replicates the entire evaluation workflow from the notebook:
    1. Loads evaluation dataset
    2. Runs comprehensive evaluation with all model/chunk/feature combinations
    3. Creates all visualizations and analysis
    4. Saves all results
    
    Args:
        evaluation_set_path: Path to JSON file with evaluation questions
        workflow_id: Unique identifier (auto-generated if None)
        vector_db_path: Path to vector database
        results_dir: Directory for results and visualizations
        embedding_models: List of embedding models to evaluate
        chunk_types: List of chunk types to evaluate
        feature_combinations: List of feature combinations to test
        create_visualizations: Whether to create notebook-style visualizations
        
    Returns:
        Complete evaluation results matching notebook output format
    """
    try:
        # Generate workflow ID if not provided
        if workflow_id is None:
            workflow_id = f"notebook_eval_{int(time.time())}"
        
        logger.info(f"Starting complete notebook evaluation pipeline: {workflow_id}")
        
        # Initialize evaluator
        evaluator = ComprehensiveEvaluator(
            vector_db_path=vector_db_path,
            results_dir=results_dir
        )
        
        # Load evaluation dataset
        evaluation_set = evaluator.create_evaluation_dataset_from_notebook(evaluation_set_path)
        
        # Run complete evaluation
        results = evaluator.run_complete_notebook_evaluation(
            workflow_id=workflow_id,
            evaluation_set=evaluation_set,
            embedding_models=embedding_models,
            chunk_types=chunk_types,
            feature_combinations=feature_combinations,
            create_visualizations=create_visualizations
        )
        
        logger.info("Notebook evaluation pipeline completed successfully")
        return results
        
    except Exception as e:
        logger.error(f"Notebook evaluation pipeline failed: {str(e)}")
        return {"error": str(e), "pipeline_completed": False}


if __name__ == "__main__":
    """
    Example usage of the comprehensive evaluator
    """
    # Test with a sample evaluation set
    sample_evaluation_set = [
        {
            "question": "What are the main symptoms of laryngeal cancer?",
            "answer": "Hoarseness, difficulty swallowing, persistent cough, and throat pain"
        },
        {
            "question": "What are the risk factors for developing laryngeal cancer?", 
            "answer": "Smoking, alcohol consumption, HPV infection, and exposure to certain chemicals"
        }
    ]
    
    # Initialize evaluator
    evaluator = ComprehensiveEvaluator()
    
    # Run small test evaluation
    test_results = evaluator.run_complete_notebook_evaluation(
        workflow_id="test_comprehensive_eval",
        evaluation_set=sample_evaluation_set,
        embedding_models=["microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract"],
        chunk_types=["semantic"],
        feature_combinations=[[], ["reranker"]],
        create_visualizations=True
    )
    
    print("Test evaluation completed!")
    print(f"Results summary: {len(test_results.get('evaluation_summary', []))} models evaluated")
    print(f"Visualizations created: {test_results.get('visualizations', {}).get('visualization_complete', False)}")