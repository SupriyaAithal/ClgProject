"""
Vector Indexing Evaluation Module

This module provides a separate evaluation system specifically for comparing 
vector indexing technologies. It operates independently from the main 
evaluation pipeline while allowing users to leverage both systems.
"""

from .config import VectorIndexingConfig, VectorIndexingEvaluationConfig, VectorIndexingTechnology
from .evaluator import VectorIndexingEvaluator, VectorIndexingBenchmark, run_vector_indexing_evaluation
from .manager import VectorIndexingManager, get_vector_indexing_manager
from .utils import create_test_documents, run_quick_evaluation

__all__ = [
    'VectorIndexingConfig',
    'VectorIndexingEvaluationConfig',
    'VectorIndexingTechnology',
    'VectorIndexingEvaluator',
    'VectorIndexingBenchmark',
    'VectorIndexingManager',
    'get_vector_indexing_manager',
    'create_test_documents',
    'run_quick_evaluation',
    'run_vector_indexing_evaluation'
]