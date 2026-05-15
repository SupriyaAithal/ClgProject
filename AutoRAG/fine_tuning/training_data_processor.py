"""
Training Data Processor

Converts synthetic datasets (questions, answers, context) into training formats
for fine-tuning embedding models. Supports both positive pairs and triplets.

Based on the methodology from 4_finetuning_embedding_model.ipynb
"""

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from AutoRAG.utils.workflow_paths import get_workflow_dirs

logger = logging.getLogger(__name__)


@dataclass
class TrainingExample:
    """Represents a single training example"""
    id: int
    anchor: str
    positive: str
    negative: Optional[str] = None
    difficulty: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class TrainingDataProcessor:
    """
    Processes synthetic datasets into training formats for embedding fine-tuning.

    Supports two formats:
    1. Positive Pairs: (question, answer + content) - primary format
    2. Triplets: (question, correct answer + content, random answer + content) - alternative
    """

    def __init__(self, random_seed: int = 42):
        """
        Initialize training data processor.

        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed
        random.seed(random_seed)

    def create_positive_pairs(
        self,
        synthetic_dataset: List[Dict[str, Any]],
        include_context: bool = True
    ) -> List[TrainingExample]:
        """
        Create positive pairs from synthetic dataset.

        Format: anchor=question, positive=answer (+ optional context content)

        Args:
            synthetic_dataset: List of questions with answers and context
            include_context: Whether to include context content in positive

        Returns:
            List of training examples in positive pair format
        """
        pairs = []

        for idx, item in enumerate(synthetic_dataset):
            try:
                question = item.get('question', '')
                answer = item.get('answer', '')
                content = item.get('content', [])
                difficulty = item.get('type', 'unknown')

                if not question or not answer:
                    logger.warning(f"Skipping item {idx}: missing question or answer")
                    continue

                # Construct positive text
                if include_context and content:
                    # Concatenate all context chunks
                    context_text = " ".join(content) if isinstance(content, list) else str(content)
                    positive_text = f"{answer}; {context_text}"
                else:
                    positive_text = answer

                pairs.append(TrainingExample(
                    id=idx,
                    anchor=question,
                    positive=positive_text,
                    difficulty=difficulty,
                    metadata={
                        'original_id': item.get('id'),
                        'context_ids': item.get('context', []),
                        'has_context': bool(content)
                    }
                ))

            except Exception as e:
                logger.error(f"Error processing item {idx}: {e}")
                continue

        logger.info(f"Created {len(pairs)} positive pairs from {len(synthetic_dataset)} items")
        return pairs

    def create_triplets(
        self,
        synthetic_dataset: List[Dict[str, Any]],
        include_context: bool = True
    ) -> List[TrainingExample]:
        """
        Create triplets from synthetic dataset for contrastive learning.

        Format: (anchor, positive, negative)
        - anchor: question
        - positive: correct answer + content
        - negative: random different answer + content

        Args:
            synthetic_dataset: List of questions with answers and context
            include_context: Whether to include context content

        Returns:
            List of training examples in triplet format
        """
        triplets = []

        for idx, anchor_item in enumerate(synthetic_dataset):
            try:
                question = anchor_item.get('question', '')
                answer = anchor_item.get('answer', '')
                content = anchor_item.get('content', [])
                difficulty = anchor_item.get('type', 'unknown')

                if not question or not answer:
                    logger.warning(f"Skipping item {idx}: missing question or answer")
                    continue

                # Construct positive text
                if include_context and content:
                    context_text = " ".join(content) if isinstance(content, list) else str(content)
                    positive_text = f"{answer}; {context_text}"
                else:
                    positive_text = answer

                # Select random negative example (different from anchor)
                negative_candidates = [
                    item for item in synthetic_dataset
                    if item.get('id') != anchor_item.get('id')
                ]

                if not negative_candidates:
                    logger.warning(f"No negative candidates for item {idx}")
                    continue

                negative_item = random.choice(negative_candidates)
                negative_answer = negative_item.get('answer', '')
                negative_content = negative_item.get('content', [])

                # Construct negative text
                if include_context and negative_content:
                    negative_context_text = " ".join(negative_content) if isinstance(negative_content, list) else str(negative_content)
                    negative_text = f"{negative_answer}; {negative_context_text}"
                else:
                    negative_text = negative_answer

                triplets.append(TrainingExample(
                    id=idx,
                    anchor=question,
                    positive=positive_text,
                    negative=negative_text,
                    difficulty=difficulty,
                    metadata={
                        'original_id': anchor_item.get('id'),
                        'negative_id': negative_item.get('id'),
                        'context_ids': anchor_item.get('context', [])
                    }
                ))

            except Exception as e:
                logger.error(f"Error processing triplet {idx}: {e}")
                continue

        logger.info(f"Created {len(triplets)} triplets from {len(synthetic_dataset)} items")
        return triplets

    def save_training_data(
        self,
        training_examples: List[TrainingExample],
        output_path: Path,
        format: str = 'positive_pairs'
    ) -> None:
        """
        Save training data to JSON file in format compatible with sentence-transformers.

        Args:
            training_examples: List of training examples
            output_path: Path to save the training data
            format: 'positive_pairs' or 'triplets'
        """
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Convert to dict format
            if format == 'positive_pairs':
                data = [
                    {
                        'id': ex.id,
                        'anchor': ex.anchor,
                        'positive': ex.positive,
                        'difficulty': ex.difficulty
                    }
                    for ex in training_examples
                ]
            elif format == 'triplets':
                data = [
                    {
                        'id': ex.id,
                        'anchor': ex.anchor,
                        'positive': ex.positive,
                        'negative': ex.negative,
                        'difficulty': ex.difficulty
                    }
                    for ex in training_examples
                ]
            else:
                raise ValueError(f"Unknown format: {format}")

            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            logger.info(f"Saved {len(data)} training examples to {output_path}")

        except Exception as e:
            logger.error(f"Error saving training data: {e}")
            raise

    def split_by_difficulty(
        self,
        training_examples: List[TrainingExample]
    ) -> Dict[str, List[TrainingExample]]:
        """
        Split training examples by difficulty level.

        Args:
            training_examples: List of training examples

        Returns:
            Dictionary mapping difficulty level to examples
        """
        split_data = {
            'einfach': [],
            'mittel': [],
            'schwierig': [],
            'unknown': []
        }

        for example in training_examples:
            difficulty = example.difficulty.lower() if example.difficulty else 'unknown'

            # Map English to German if needed
            difficulty_map = {
                'easy': 'einfach',
                'moderate': 'mittel',
                'difficult': 'schwierig',
                'schwer': 'schwierig'
            }
            difficulty = difficulty_map.get(difficulty, difficulty)

            if difficulty in split_data:
                split_data[difficulty].append(example)
            else:
                split_data['unknown'].append(example)

        logger.info(f"Split data by difficulty: {[(k, len(v)) for k, v in split_data.items()]}")
        return split_data

    def get_statistics(
        self,
        training_examples: List[TrainingExample]
    ) -> Dict[str, Any]:
        """
        Get statistics about the training data.

        Args:
            training_examples: List of training examples

        Returns:
            Dictionary with statistics
        """
        stats = {
            'total_examples': len(training_examples),
            'by_difficulty': {},
            'avg_anchor_length': 0,
            'avg_positive_length': 0,
            'avg_negative_length': 0
        }

        # Count by difficulty
        difficulty_counts = {}
        anchor_lengths = []
        positive_lengths = []
        negative_lengths = []

        for ex in training_examples:
            difficulty = ex.difficulty or 'unknown'
            difficulty_counts[difficulty] = difficulty_counts.get(difficulty, 0) + 1

            anchor_lengths.append(len(ex.anchor.split()))
            positive_lengths.append(len(ex.positive.split()))
            if ex.negative:
                negative_lengths.append(len(ex.negative.split()))

        stats['by_difficulty'] = difficulty_counts
        stats['avg_anchor_length'] = sum(anchor_lengths) / len(anchor_lengths) if anchor_lengths else 0
        stats['avg_positive_length'] = sum(positive_lengths) / len(positive_lengths) if positive_lengths else 0
        stats['avg_negative_length'] = sum(negative_lengths) / len(negative_lengths) if negative_lengths else 0

        return stats


def load_synthetic_dataset(
    workflow_id: str,
    dataset_type: str = 'training',
    chunking_method: Optional[str] = None,
    base_dir: Optional[Path] = None
) -> List[Dict[str, Any]]:
    """
    Load synthetic dataset from workflow results.

    Args:
        workflow_id: Workflow identifier
        dataset_type: 'training' or 'evaluation'
        chunking_method: Optional chunking method (semantic, recursive, propositional)
        base_dir: Optional override for workflow results root directory

    Returns:
        List of questions with answers and context
    """
    base_root = Path(base_dir) if base_dir is not None else None
    workflow_dirs = get_workflow_dirs(
        workflow_id,
        base_dir=base_root,
        create=False,
    )
    synthetic_dir = workflow_dirs["synthetic_dir"]

    if not synthetic_dir.exists():
        raise FileNotFoundError(
            f"Synthetic dataset directory not found for workflow {workflow_id}: {synthetic_dir}"
        )

    # Strategy 1: Check workflow metadata for synthetic dataset paths (NEW)
    try:
        workflow_result_path = workflow_dirs["workflow_dir"] / "workflow_result.json"
        if workflow_result_path.exists():
            with open(workflow_result_path, 'r', encoding='utf-8') as f:
                workflow_result = json.load(f)

            # Check for new unified synthetic_dataset field
            if 'synthetic_dataset' in workflow_result:
                dataset_info = workflow_result['synthetic_dataset']
                output_files = dataset_info.get('synthetic_dataset_files', {})

                # Map dataset_type to file key
                file_key = f"{dataset_type}_set" if dataset_type in ['training', 'evaluation'] else dataset_type

                if file_key in output_files:
                    file_path = Path(output_files[file_key])
                    if file_path.exists():
                        logger.info(f"Loading {dataset_type} dataset from workflow metadata: {file_path}")
                        with open(file_path, 'r', encoding='utf-8') as f:
                            return json.load(f)
                    else:
                        logger.warning(f"File path from metadata doesn't exist: {file_path}")
    except Exception as e:
        logger.debug(f"Could not load from workflow metadata: {e}")

    # Strategy 2: Try multiple file naming patterns (legacy support)
    patterns = []
    if chunking_method:
        patterns.append(f"{dataset_type}-set_{workflow_id}_{chunking_method}.json")
    patterns.extend([
        f"{dataset_type}-set_{workflow_id}.json",
        f"{dataset_type}_{workflow_id}.json"
    ])

    for pattern in patterns:
        file_path = synthetic_dir / pattern
        if file_path.exists():
            logger.info(f"Loading synthetic dataset from {file_path}")
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)

    raise FileNotFoundError(f"Could not find synthetic dataset for workflow {workflow_id}, type {dataset_type}")


def create_positive_pairs(
    synthetic_dataset: List[Dict[str, Any]],
    include_context: bool = True
) -> List[Dict[str, Any]]:
    """
    Convenience function to create positive pairs.

    Args:
        synthetic_dataset: Synthetic dataset
        include_context: Whether to include context

    Returns:
        List of positive pairs as dictionaries
    """
    processor = TrainingDataProcessor()
    examples = processor.create_positive_pairs(synthetic_dataset, include_context)

    return [
        {
            'id': ex.id,
            'anchor': ex.anchor,
            'positive': ex.positive,
            'difficulty': ex.difficulty
        }
        for ex in examples
    ]


def create_triplets(
    synthetic_dataset: List[Dict[str, Any]],
    include_context: bool = True
) -> List[Dict[str, Any]]:
    """
    Convenience function to create triplets.

    Args:
        synthetic_dataset: Synthetic dataset
        include_context: Whether to include context

    Returns:
        List of triplets as dictionaries
    """
    processor = TrainingDataProcessor()
    examples = processor.create_triplets(synthetic_dataset, include_context)

    return [
        {
            'id': ex.id,
            'anchor': ex.anchor,
            'positive': ex.positive,
            'negative': ex.negative,
            'difficulty': ex.difficulty
        }
        for ex in examples
    ]
