"""
Fine-Tuning Module for Embedding Models

This module provides fine-tuning capabilities for embedding models using
synthetic datasets generated from document chunks. It implements the methodology
from the Jupyter notebook 4_finetuning_embedding_model.ipynb.

Key Components:
- training_data_processor: Convert synthetic datasets to training formats
- embedding_fine_tuner: Core fine-tuning logic with Matryoshka loss
- fine_tuning_config: Configuration management for training
- fine_tuning_evaluator: Pre/post fine-tuning evaluation

Supported Models:
- Alibaba-NLP/gte-large-en-v1.5
- BAAI/bge-large-en-v1.5
- neuml/pubmedbert-base-embeddings (PubMedBERT fine-tuned for embeddings)

Training Approach:
- Matryoshka Representation Learning for efficient embedding compression
- MultipleNegativesRankingLoss for contrastive learning
- Positive pairs format: (question, answer + content)
- Evaluation using Information Retrieval metrics (NDCG@10, MRR, Recall@K)
"""

from .training_data_processor import (
    TrainingDataProcessor,
    create_positive_pairs,
    create_triplets,
    load_synthetic_dataset
)

from .fine_tuning_config import (
    FineTuningConfig,
    MatryoshkaConfig,
    TrainingArguments,
    create_default_config,
    get_supported_models,
    adjust_config_for_hardware
)

from .embedding_fine_tuner import (
    EmbeddingFineTuner,
    FineTuningJob,
    FineTuningStatus,
    fine_tune_model
)

from .fine_tuning_evaluator import (
    FineTuningEvaluator,
    EvaluationMetrics,
    compare_models,
    evaluate_fine_tuned_model
)

__all__ = [
    # Data processing
    'TrainingDataProcessor',
    'create_positive_pairs',
    'create_triplets',
    'load_synthetic_dataset',

    # Configuration
    'FineTuningConfig',
    'MatryoshkaConfig',
    'TrainingArguments',
    'create_default_config',
    'get_supported_models',
    'adjust_config_for_hardware',

    # Fine-tuning
    'EmbeddingFineTuner',
    'FineTuningJob',
    'FineTuningStatus',
    'fine_tune_model',

    # Evaluation
    'FineTuningEvaluator',
    'EvaluationMetrics',
    'compare_models',
    'evaluate_fine_tuned_model'
]

__version__ = '1.0.0'
