"""
Fine-Tuning Evaluator

Evaluates embedding models before and after fine-tuning using Information Retrieval metrics.
Based on the evaluation methodology from 4_finetuning_embedding_model.ipynb
"""

import json
import logging
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime

import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.evaluation import (
    InformationRetrievalEvaluator,
    SequentialEvaluator
)
from sentence_transformers.util import cos_sim
from datasets import load_dataset, concatenate_datasets

logger = logging.getLogger(__name__)


@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics"""
    model_name: str
    dimension: int

    # Information Retrieval metrics
    ndcg_at_10: float = 0.0
    mrr_at_10: float = 0.0
    map_at_100: float = 0.0

    # Accuracy metrics
    accuracy_at_1: float = 0.0
    accuracy_at_3: float = 0.0
    accuracy_at_5: float = 0.0
    accuracy_at_10: float = 0.0

    # Precision metrics
    precision_at_1: float = 0.0
    precision_at_3: float = 0.0
    precision_at_5: float = 0.0
    precision_at_10: float = 0.0

    # Recall metrics
    recall_at_1: float = 0.0
    recall_at_3: float = 0.0
    recall_at_5: float = 0.0
    recall_at_10: float = 0.0

    # Metadata
    evaluation_time: Optional[str] = None
    num_queries: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return asdict(self)

    @classmethod
    def from_results(cls, model_name: str, dimension: int, results: Dict[str, Any]) -> 'EvaluationMetrics':
        """Create from evaluation results dictionary"""
        prefix = f"dim_{dimension}_cosine_"

        return cls(
            model_name=model_name,
            dimension=dimension,
            ndcg_at_10=results.get(f"{prefix}ndcg@10", 0.0),
            mrr_at_10=results.get(f"{prefix}mrr@10", 0.0),
            map_at_100=results.get(f"{prefix}map@100", 0.0),
            accuracy_at_1=results.get(f"{prefix}accuracy@1", 0.0),
            accuracy_at_3=results.get(f"{prefix}accuracy@3", 0.0),
            accuracy_at_5=results.get(f"{prefix}accuracy@5", 0.0),
            accuracy_at_10=results.get(f"{prefix}accuracy@10", 0.0),
            precision_at_1=results.get(f"{prefix}precision@1", 0.0),
            precision_at_3=results.get(f"{prefix}precision@3", 0.0),
            precision_at_5=results.get(f"{prefix}precision@5", 0.0),
            precision_at_10=results.get(f"{prefix}precision@10", 0.0),
            recall_at_1=results.get(f"{prefix}recall@1", 0.0),
            recall_at_3=results.get(f"{prefix}recall@3", 0.0),
            recall_at_5=results.get(f"{prefix}recall@5", 0.0),
            recall_at_10=results.get(f"{prefix}recall@10", 0.0),
            evaluation_time=datetime.now().isoformat()
        )


@dataclass
class ComparisonResults:
    """Comparison between base and fine-tuned models"""
    base_metrics: Dict[int, EvaluationMetrics]
    finetuned_metrics: Dict[int, EvaluationMetrics]
    improvements: Dict[int, Dict[str, float]]
    overall_improvement: float
    meets_threshold: bool
    threshold: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'base_metrics': {dim: m.to_dict() for dim, m in self.base_metrics.items()},
            'finetuned_metrics': {dim: m.to_dict() for dim, m in self.finetuned_metrics.items()},
            'improvements': self.improvements,
            'overall_improvement': self.overall_improvement,
            'meets_threshold': self.meets_threshold,
            'threshold': self.threshold
        }


class FineTuningEvaluator:
    """
    Evaluates embedding models using Information Retrieval metrics.

    Supports evaluation across multiple Matryoshka dimensions and
    comparison between base and fine-tuned models.
    """

    def __init__(
        self,
        validation_data_path: str,
        matryoshka_dimensions: List[int] = None,
        device: str = "auto"
    ):
        """
        Initialize evaluator.

        Args:
            validation_data_path: Path to validation data JSON
            matryoshka_dimensions: List of dimensions to evaluate
            device: Device to use for evaluation
        """
        self.validation_data_path = validation_data_path
        self.matryoshka_dimensions = matryoshka_dimensions or [768, 512, 256, 128]

        # Auto-detect device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        logger.info(f"Initialized FineTuningEvaluator on {self.device}")
        logger.info(f"Matryoshka dimensions: {self.matryoshka_dimensions}")

        # Load and prepare evaluation data
        self.queries, self.corpus, self.relevant_docs = self._prepare_evaluation_data()

    def _prepare_evaluation_data(self) -> Tuple[Dict, Dict, Dict]:
        """
        Prepare evaluation data in Information Retrieval format.

        Returns:
            Tuple of (queries, corpus, relevant_docs)
        """
        logger.info(f"Loading validation data from {self.validation_data_path}")

        try:
            # Load validation dataset
            val_dataset = load_dataset(
                "json",
                data_files=self.validation_data_path,
                split="train"
            )

            logger.info(f"Loaded {len(val_dataset)} validation examples")

            # Create queries dictionary (id -> question)
            queries = dict(
                zip(val_dataset["id"], val_dataset["anchor"])
            )

            # Create corpus dictionary (id -> answer + context)
            corpus = dict(
                zip(val_dataset["id"], val_dataset["positive"])
            )

            # Create relevant docs mapping (query_id -> [relevant_doc_ids])
            # In our case, each query has exactly one relevant document (itself)
            relevant_docs = {
                query_id: [query_id] for query_id in queries.keys()
            }

            logger.info(f"Prepared {len(queries)} queries and {len(corpus)} corpus documents")

            return queries, corpus, relevant_docs

        except Exception as e:
            logger.error(f"Error preparing evaluation data: {e}")
            raise

    def evaluate_model(
        self,
        model: SentenceTransformer,
        model_name: str = "model"
    ) -> Dict[int, EvaluationMetrics]:
        """
        Evaluate model across all Matryoshka dimensions.

        Args:
            model: SentenceTransformer model to evaluate
            model_name: Name for logging and results

        Returns:
            Dictionary mapping dimension to evaluation metrics
        """
        logger.info(f"Evaluating model: {model_name}")

        # Create evaluators for each dimension
        evaluators = []
        for dim in self.matryoshka_dimensions:
            ir_evaluator = InformationRetrievalEvaluator(
                queries=self.queries,
                corpus=self.corpus,
                relevant_docs=self.relevant_docs,
                name=f"dim_{dim}",
                truncate_dim=dim,  # Truncate embeddings to this dimension
                score_functions={"cosine": cos_sim}
            )
            evaluators.append(ir_evaluator)

        # Create sequential evaluator
        evaluator = SequentialEvaluator(evaluators)

        # Run evaluation
        results = evaluator(model)

        # Parse results for each dimension
        metrics_by_dim = {}
        for dim in self.matryoshka_dimensions:
            metrics = EvaluationMetrics.from_results(model_name, dim, results)
            metrics.num_queries = len(self.queries)
            metrics_by_dim[dim] = metrics

            logger.info(
                f"Dimension {dim}: NDCG@10={metrics.ndcg_at_10:.4f}, "
                f"MRR@10={metrics.mrr_at_10:.4f}, "
                f"Accuracy@10={metrics.accuracy_at_10:.4f}"
            )

        return metrics_by_dim

    def evaluate_model_from_path(
        self,
        model_path: str,
        model_name: str = None
    ) -> Dict[int, EvaluationMetrics]:
        """
        Load and evaluate a model from path.

        Args:
            model_path: Path to model
            model_name: Name for logging

        Returns:
            Dictionary mapping dimension to evaluation metrics
        """
        if model_name is None:
            model_name = Path(model_path).name

        logger.info(f"Loading model from {model_path}")

        model = SentenceTransformer(
            model_path,
            device=self.device,
            trust_remote_code=True
        )

        return self.evaluate_model(model, model_name)

    def compare_models(
        self,
        base_model_path: str,
        finetuned_model_path: str,
        improvement_threshold: float = 0.05
    ) -> ComparisonResults:
        """
        Compare base and fine-tuned models.

        Args:
            base_model_path: Path to base model
            finetuned_model_path: Path to fine-tuned model
            improvement_threshold: Minimum required improvement (e.g., 0.05 = 5%)

        Returns:
            ComparisonResults with detailed comparison
        """
        logger.info("Comparing base and fine-tuned models")

        # Evaluate both models
        base_metrics = self.evaluate_model_from_path(base_model_path, "base_model")
        finetuned_metrics = self.evaluate_model_from_path(finetuned_model_path, "finetuned_model")

        # Calculate improvements for each dimension
        improvements = {}
        total_improvement = 0.0

        for dim in self.matryoshka_dimensions:
            base_ndcg = base_metrics[dim].ndcg_at_10
            ft_ndcg = finetuned_metrics[dim].ndcg_at_10

            improvement = ft_ndcg - base_ndcg
            improvement_pct = (improvement / base_ndcg * 100) if base_ndcg > 0 else 0.0

            improvements[dim] = {
                'absolute': improvement,
                'percentage': improvement_pct,
                'base_ndcg': base_ndcg,
                'finetuned_ndcg': ft_ndcg
            }

            total_improvement += improvement

            logger.info(
                f"Dimension {dim}: Improvement = {improvement:+.4f} ({improvement_pct:+.2f}%)"
            )

        # Calculate overall improvement (average across dimensions)
        overall_improvement = total_improvement / len(self.matryoshka_dimensions)
        meets_threshold = overall_improvement >= improvement_threshold

        logger.info(f"Overall improvement: {overall_improvement:+.4f}")
        logger.info(f"Meets threshold ({improvement_threshold}): {meets_threshold}")

        return ComparisonResults(
            base_metrics=base_metrics,
            finetuned_metrics=finetuned_metrics,
            improvements=improvements,
            overall_improvement=overall_improvement,
            meets_threshold=meets_threshold,
            threshold=improvement_threshold
        )

    def save_results(
        self,
        results: Dict[int, EvaluationMetrics],
        output_path: Path
    ) -> None:
        """Save evaluation results to JSON"""
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)

            results_dict = {
                str(dim): metrics.to_dict()
                for dim, metrics in results.items()
            }

            with open(output_path, 'w') as f:
                json.dump(results_dict, f, indent=2)

            logger.info(f"Results saved to {output_path}")

        except Exception as e:
            logger.error(f"Error saving results: {e}")
            raise


def create_training_evaluator(
    validation_data_path: str,
    matryoshka_dimensions: List[int]
) -> SequentialEvaluator:
    """
    Create evaluator for use during training.

    Args:
        validation_data_path: Path to validation data
        matryoshka_dimensions: Dimensions to evaluate

    Returns:
        SequentialEvaluator for training
    """
    evaluator = FineTuningEvaluator(validation_data_path, matryoshka_dimensions)

    # Create evaluators for each dimension
    evaluators = []
    for dim in matryoshka_dimensions:
        ir_evaluator = InformationRetrievalEvaluator(
            queries=evaluator.queries,
            corpus=evaluator.corpus,
            relevant_docs=evaluator.relevant_docs,
            name=f"dim_{dim}",
            truncate_dim=dim,
            score_functions={"cosine": cos_sim}
        )
        evaluators.append(ir_evaluator)

    return SequentialEvaluator(evaluators)


def compare_models(
    base_model_path: str,
    finetuned_model_path: str,
    validation_data_path: str,
    matryoshka_dimensions: List[int] = None,
    improvement_threshold: float = 0.05,
    output_dir: Optional[Path] = None
) -> ComparisonResults:
    """
    Convenience function to compare base and fine-tuned models.

    Args:
        base_model_path: Path to base model
        finetuned_model_path: Path to fine-tuned model
        validation_data_path: Path to validation data
        matryoshka_dimensions: Dimensions to evaluate
        improvement_threshold: Minimum required improvement
        output_dir: Optional directory to save results

    Returns:
        ComparisonResults with detailed comparison
    """
    evaluator = FineTuningEvaluator(
        validation_data_path,
        matryoshka_dimensions
    )

    results = evaluator.compare_models(
        base_model_path,
        finetuned_model_path,
        improvement_threshold
    )

    # Save results if output directory provided
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save detailed results
        results_path = output_dir / "comparison_results.json"
        with open(results_path, 'w') as f:
            json.dump(results.to_dict(), f, indent=2)

        logger.info(f"Comparison results saved to {results_path}")

    return results


def evaluate_fine_tuned_model(
    model_path: str,
    validation_data_path: str,
    matryoshka_dimensions: List[int] = None,
    output_dir: Optional[Path] = None
) -> Dict[int, EvaluationMetrics]:
    """
    Convenience function to evaluate a fine-tuned model.

    Args:
        model_path: Path to model
        validation_data_path: Path to validation data
        matryoshka_dimensions: Dimensions to evaluate
        output_dir: Optional directory to save results

    Returns:
        Dictionary mapping dimension to metrics
    """
    evaluator = FineTuningEvaluator(
        validation_data_path,
        matryoshka_dimensions
    )

    model_name = Path(model_path).name
    results = evaluator.evaluate_model_from_path(model_path, model_name)

    # Save results if output directory provided
    if output_dir:
        evaluator.save_results(results, Path(output_dir) / "evaluation_results.json")

    return results
