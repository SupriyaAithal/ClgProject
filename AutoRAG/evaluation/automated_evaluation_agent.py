"""
Automated Evaluation Agent for RAG Pipeline Assessment

This module provides an intelligent agent that can:
1. Split synthetic datasets into training and evaluation sets
2. Evaluate RAG pipelines across multiple configurations
3. Provide comprehensive metrics analysis
4. Generate detailed evaluation reports
"""

import json
import logging
import time
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from datetime import datetime

from .base import BaseEvaluator
from .metrics import MetricsEvaluator
from .workflow import EvaluationWorkflow
from .config import EvaluationConfig
from .prompts import (
    ANSWER_RELEVANCY_PROMPT,
    FAITHFULNESS_PROMPT,
    PRECISION_SCORE_PROMPT
)

logger = logging.getLogger(__name__)

class AutomatedEvaluationAgent(BaseEvaluator):
    """
    Intelligent agent for automated RAG pipeline evaluation
    
    This agent provides:
    - Stratified train/test splitting
    - Multi-configuration evaluation
    - Comprehensive metrics analysis
    - Detailed reporting and recommendations
    """
    
    def __init__(self, 
                 config: Optional[EvaluationConfig] = None,
                 vector_db_path: str = "./simple_vector_db",
                 results_dir: str = "./evaluation_results"):
        """
        Initialize the evaluation agent
        
        Args:
            config: Evaluation configuration
            vector_db_path: Path to vector database
            results_dir: Directory for results and reports
        """
        super().__init__(config or EvaluationConfig())
        self.vector_db_path = vector_db_path
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.metrics = MetricsEvaluator(self.config)
        self.workflow = EvaluationWorkflow(self.config, vector_db_path)
        
        # Evaluation configurations to test
        self.embedding_models = [
            "Alibaba-NLP/gte-large-en-v1.5",
            "BAAI/bge-large-en-v1.5", 
            "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract"
        ]
        
        self.chunking_methods = ["recursive", "semantic", "propositional"]
        
        self.feature_combinations = [
            [],  # baseline
            ["reranker"],
            ["q_expansion"],
            ["q_hyde"],
            ["q_hyde", "reranker"],
            ["q_expansion", "reranker"]
        ]
        
        logger.info("Automated evaluation agent initialized")
    
    def create_stratified_train_test_split(self,
                                         synthetic_questions: List[Dict[str, Any]],
                                         test_size: float = 0.3,
                                         random_state: int = 42) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Create stratified train/test split maintaining difficulty distribution
        
        Args:
            synthetic_questions: List of synthetic questions
            test_size: Proportion of questions for testing (default: 0.3)
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (train_questions, test_questions)
        """
        logger.info(f"Creating stratified train/test split (test_size={test_size})")
        
        # Group by difficulty level
        easy_questions = [q for q in synthetic_questions if q.get('type') in ['easy', 'einfach']]
        moderate_questions = [q for q in synthetic_questions if q.get('type') in ['moderate', 'mittel']]
        difficult_questions = [q for q in synthetic_questions if q.get('type') in ['difficult', 'schwer', 'schwierig']]
        
        logger.info(f"Difficulty distribution: Easy={len(easy_questions)}, Moderate={len(moderate_questions)}, Difficult={len(difficult_questions)}")
        
        # Split each difficulty level
        train_easy, test_easy = train_test_split(easy_questions, test_size=test_size, random_state=random_state)
        train_moderate, test_moderate = train_test_split(moderate_questions, test_size=test_size, random_state=random_state)
        train_difficult, test_difficult = train_test_split(difficult_questions, test_size=test_size, random_state=random_state)
        
        # Combine splits
        train_set = train_easy + train_moderate + train_difficult
        test_set = test_easy + test_moderate + test_difficult
        
        logger.info(f"Split complete: Train={len(train_set)}, Test={len(test_set)}")
        
        return train_set, test_set
    
    def evaluate_configuration(self,
                             embedding_model: str,
                             chunking_method: str,
                             features: List[str],
                             test_questions: List[Dict[str, Any]],
                             progress_callback: Optional[callable] = None) -> Dict[str, Any]:
        """
        Evaluate a specific RAG configuration
        
        Args:
            embedding_model: Name of embedding model
            chunking_method: Chunking method used
            features: List of RAG features enabled
            test_questions: Questions to evaluate on
            progress_callback: Optional progress callback
            
        Returns:
            Dictionary with evaluation results
        """
        config_id = f"{embedding_model}_{chunking_method}_{'_'.join(features) if features else 'baseline'}"
        logger.info(f"Evaluating configuration: {config_id}")
        
        if progress_callback:
            progress_callback(f"Evaluating {config_id}", 0)
        
        try:
            # Run evaluation using existing workflow
            results = self.workflow.run_evaluation(
                workflow_id="automated_eval",
                chunking_methods=[chunking_method],
                embedding_models=[embedding_model],
                test_queries=test_questions,
                progress_callback=progress_callback
            )
            
            # Extract key metrics
            metrics_summary = {
                'config_id': config_id,
                'embedding_model': embedding_model,
                'chunking_method': chunking_method,
                'features': features,
                'total_questions': len(test_questions),
                'answer_relevancy_avg': np.mean([r.get('answer_relevancy_score', 0) for r in results.get('results', [])]),
                'faithfulness_avg': np.mean([r.get('faithfulness_score', 0) for r in results.get('results', [])]),
                'precision_avg': np.mean([r.get('precision_score', 0) for r in results.get('results', [])]),
                'answer_similarity_avg': np.mean([r.get('answer_similarity_score', 0) for r in results.get('results', [])]),
                'evaluation_time': results.get('evaluation_time', 0)
            }
            
            logger.info(f"Configuration {config_id} evaluation complete")
            return metrics_summary
            
        except Exception as e:
            logger.error(f"Error evaluating configuration {config_id}: {e}")
            return {
                'config_id': config_id,
                'embedding_model': embedding_model,
                'chunking_method': chunking_method,
                'features': features,
                'error': str(e)
            }
    
    def run_comprehensive_evaluation(self,
                                   workflow_id: str,
                                   synthetic_questions: List[Dict[str, Any]],
                                   test_size: float = 0.3,
                                   embedding_models: Optional[List[str]] = None,
                                   chunking_methods: Optional[List[str]] = None,
                                   feature_combinations: Optional[List[List[str]]] = None,
                                   progress_callback: Optional[callable] = None) -> Dict[str, Any]:
        """
        Run comprehensive evaluation across all configurations
        
        Args:
            workflow_id: Workflow identifier
            synthetic_questions: All synthetic questions
            test_size: Proportion for testing
            embedding_models: Models to evaluate (default: all)
            chunking_methods: Methods to evaluate (default: all)
            feature_combinations: Feature combinations to evaluate (default: all)
            progress_callback: Optional progress callback
            
        Returns:
            Comprehensive evaluation results
        """
        logger.info(f"Starting comprehensive evaluation for workflow {workflow_id}")
        
        # Use defaults if not specified
        embedding_models = embedding_models or self.embedding_models
        chunking_methods = chunking_methods or self.chunking_methods
        feature_combinations = feature_combinations or self.feature_combinations
        
        # Create train/test split
        train_questions, test_questions = self.create_stratified_train_test_split(
            synthetic_questions, test_size=test_size
        )
        
        # Save splits for reference
        splits_dir = self.results_dir / "splits" / workflow_id
        splits_dir.mkdir(parents=True, exist_ok=True)
        
        with open(splits_dir / "train_questions.json", 'w') as f:
            json.dump(train_questions, f, indent=2)
        with open(splits_dir / "test_questions.json", 'w') as f:
            json.dump(test_questions, f, indent=2)
        
        # Calculate total configurations
        total_configs = len(embedding_models) * len(chunking_methods) * len(feature_combinations)
        logger.info(f"Evaluating {total_configs} configurations")
        
        # Run evaluations
        all_results = []
        config_count = 0
        
        for embedding_model in embedding_models:
            for chunking_method in chunking_methods:
                for features in feature_combinations:
                    config_count += 1
                    
                    if progress_callback:
                        progress_callback(f"Configuration {config_count}/{total_configs}", config_count / total_configs)
                    
                    result = self.evaluate_configuration(
                        embedding_model=embedding_model,
                        chunking_method=chunking_method,
                        features=features,
                        test_questions=test_questions,
                        progress_callback=progress_callback
                    )
                    
                    all_results.append(result)
        
        # Generate comprehensive analysis
        analysis = self._generate_comprehensive_analysis(all_results, test_questions)
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = self.results_dir / f"comprehensive_evaluation_{workflow_id}_{timestamp}.json"
        
        final_results = {
            'workflow_id': workflow_id,
            'evaluation_timestamp': timestamp,
            'test_size': test_size,
            'total_configurations': total_configs,
            'train_questions_count': len(train_questions),
            'test_questions_count': len(test_questions),
            'configuration_results': all_results,
            'analysis': analysis,
            'splits_location': str(splits_dir)
        }
        
        with open(results_file, 'w') as f:
            json.dump(final_results, f, indent=2)
        
        logger.info(f"Comprehensive evaluation complete. Results saved to {results_file}")
        return final_results
    
    def _generate_comprehensive_analysis(self,
                                       results: List[Dict[str, Any]],
                                       test_questions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generate comprehensive analysis of evaluation results
        
        Args:
            results: List of configuration results
            test_questions: Test questions used
            
        Returns:
            Analysis dictionary
        """
        # Filter out failed configurations
        successful_results = [r for r in results if 'error' not in r]
        failed_results = [r for r in results if 'error' in r]
        
        if not successful_results:
            return {
                'error': 'No successful evaluations',
                'failed_configurations': failed_results
            }
        
        # Create DataFrame for analysis
        df = pd.DataFrame(successful_results)
        
        # Best configurations by metric
        best_configs = {}
        for metric in ['answer_relevancy_avg', 'faithfulness_avg', 'precision_avg', 'answer_similarity_avg']:
            if metric in df.columns:
                best_idx = df[metric].idxmax()
                best_configs[metric] = {
                    'config_id': df.loc[best_idx, 'config_id'],
                    'score': df.loc[best_idx, metric],
                    'embedding_model': df.loc[best_idx, 'embedding_model'],
                    'chunking_method': df.loc[best_idx, 'chunking_method'],
                    'features': df.loc[best_idx, 'features']
                }
        
        # Performance by component
        embedding_performance = df.groupby('embedding_model')[['answer_relevancy_avg', 'faithfulness_avg', 'precision_avg', 'answer_similarity_avg']].mean()
        chunking_performance = df.groupby('chunking_method')[['answer_relevancy_avg', 'faithfulness_avg', 'precision_avg', 'answer_similarity_avg']].mean()
        
        # Feature impact analysis
        feature_impact = {}
        for features in df['features'].unique():
            feature_df = df[df['features'] == features]
            if len(feature_df) > 0:
                feature_impact[str(features)] = {
                    'count': len(feature_df),
                    'avg_relevancy': feature_df['answer_relevancy_avg'].mean(),
                    'avg_faithfulness': feature_df['faithfulness_avg'].mean(),
                    'avg_precision': feature_df['precision_avg'].mean(),
                    'avg_similarity': feature_df['answer_similarity_avg'].mean()
                }
        
        # Difficulty analysis
        difficulty_distribution = {}
        for question in test_questions:
            difficulty = question.get('type', 'unknown')
            difficulty_distribution[difficulty] = difficulty_distribution.get(difficulty, 0) + 1
        
        return {
            'summary': {
                'total_configurations': len(results),
                'successful_configurations': len(successful_results),
                'failed_configurations': len(failed_results),
                'success_rate': len(successful_results) / len(results)
            },
            'best_configurations': best_configs,
            'embedding_performance': embedding_performance.to_dict(),
            'chunking_performance': chunking_performance.to_dict(),
            'feature_impact': feature_impact,
            'difficulty_distribution': difficulty_distribution,
            'failed_configurations': failed_results
        }
    
    def generate_evaluation_report(self,
                                 evaluation_results: Dict[str, Any],
                                 output_path: Optional[str] = None) -> str:
        """
        Generate a comprehensive evaluation report
        
        Args:
            evaluation_results: Results from comprehensive evaluation
            output_path: Optional path to save report
            
        Returns:
            Path to generated report
        """
        analysis = evaluation_results.get('analysis', {})
        
        report = f"""
# RAG Pipeline Evaluation Report

## Executive Summary
- **Workflow ID**: {evaluation_results.get('workflow_id', 'Unknown')}
- **Evaluation Date**: {evaluation_results.get('evaluation_timestamp', 'Unknown')}
- **Total Configurations**: {evaluation_results.get('total_configurations', 0)}
- **Success Rate**: {analysis.get('summary', {}).get('success_rate', 0):.1%}

## Dataset Information
- **Training Questions**: {evaluation_results.get('train_questions_count', 0)}
- **Test Questions**: {evaluation_results.get('test_questions_count', 0)}
- **Test Size**: {evaluation_results.get('test_size', 0):.1%}

## Best Performing Configurations

### Answer Relevancy
- **Best**: {analysis.get('best_configurations', {}).get('answer_relevancy_avg', {}).get('config_id', 'N/A')}
- **Score**: {analysis.get('best_configurations', {}).get('answer_relevancy_avg', {}).get('score', 0):.2f}

### Faithfulness
- **Best**: {analysis.get('best_configurations', {}).get('faithfulness_avg', {}).get('config_id', 'N/A')}
- **Score**: {analysis.get('best_configurations', {}).get('faithfulness_avg', {}).get('score', 0):.2f}

### Precision
- **Best**: {analysis.get('best_configurations', {}).get('precision_avg', {}).get('config_id', 'N/A')}
- **Score**: {analysis.get('best_configurations', {}).get('precision_avg', {}).get('score', 0):.2f}

### Answer Similarity
- **Best**: {analysis.get('best_configurations', {}).get('answer_similarity_avg', {}).get('config_id', 'N/A')}
- **Score**: {analysis.get('best_configurations', {}).get('answer_similarity_avg', {}).get('score', 0):.2f}

## Recommendations

### Top Configuration
Based on overall performance, the recommended configuration is:
- **Embedding Model**: {analysis.get('best_configurations', {}).get('answer_relevancy_avg', {}).get('embedding_model', 'N/A')}
- **Chunking Method**: {analysis.get('best_configurations', {}).get('answer_relevancy_avg', {}).get('chunking_method', 'N/A')}
- **Features**: {analysis.get('best_configurations', {}).get('answer_relevancy_avg', {}).get('features', 'N/A')}

### Feature Impact Analysis
"""
        
        # Add feature impact analysis
        for features, impact in analysis.get('feature_impact', {}).items():
            report += f"""
**Features: {features}**
- Configurations: {impact.get('count', 0)}
- Avg Relevancy: {impact.get('avg_relevancy', 0):.2f}
- Avg Faithfulness: {impact.get('avg_faithfulness', 0):.2f}
- Avg Precision: {impact.get('avg_precision', 0):.2f}
"""
        
        # Save report
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = self.results_dir / f"evaluation_report_{timestamp}.md"
        
        with open(output_path, 'w') as f:
            f.write(report)
        
        logger.info(f"Evaluation report generated: {output_path}")
        return str(output_path)
