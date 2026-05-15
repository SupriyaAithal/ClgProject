"""
Embedding Fine-Tuner

Core fine-tuning implementation using Matryoshka Representation Learning
and MultipleNegativesRankingLoss for embedding models.

Based on the methodology from 4_finetuning_embedding_model.ipynb
"""

import os
import json
import logging
import time
import uuid
import shutil
from enum import Enum
from typing import Dict, List, Any, Optional
from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime

import torch
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer
from sentence_transformers.losses import MatryoshkaLoss, MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers, SentenceTransformerTrainingArguments
from sentence_transformers import SentenceTransformerModelCardData
from datasets import load_dataset
from torch.utils.data import ConcatDataset, DataLoader
from datasets import Dataset, DatasetDict, IterableDataset, IterableDatasetDict
from typing import Optional

from .fine_tuning_config import FineTuningConfig, adjust_config_for_hardware
from .training_data_processor import load_synthetic_dataset, TrainingDataProcessor

logger = logging.getLogger(__name__)


class FineTuningStatus(Enum):
    """Status of fine-tuning job"""
    PENDING = "pending"
    PREPARING_DATA = "preparing_data"
    LOADING_MODEL = "loading_model"
    TRAINING = "training"
    EVALUATING = "evaluating"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class FineTuningJob:
    """Represents a fine-tuning job"""
    job_id: str
    config: FineTuningConfig
    status: FineTuningStatus
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    current_epoch: int = 0
    total_epochs: int = 0
    training_loss: float = 0.0
    eval_metrics: Optional[Dict[str, float]] = None
    evaluation_metrics: Optional[Dict[int, Dict[str, Any]]] = None  # Post-training evaluation results by dimension
    error_message: Optional[str] = None
    output_dir: Optional[str] = None
    best_model_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        result = asdict(self)
        result['status'] = self.status.value
        result['config'] = self.config.to_dict() if self.config else None
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'FineTuningJob':
        """Create from dictionary"""
        data['status'] = FineTuningStatus(data['status'])
        if data.get('config'):
            data['config'] = FineTuningConfig.from_dict(data['config'])
        return cls(**data)


class _CUDAGeneratorTrainer(SentenceTransformerTrainer):
    """
    SentenceTransformerTrainer subclass that creates DataLoader generators with an
    explicit device. The HuggingFace Accelerator expects the DataLoader's generator
    to be on CPU (shuffling/sampling happens on CPU; batches are moved to device later).
    Using CPU avoids: "Expected a 'cpu' device type for generator but found 'cuda'".
    """

    def _generator_device(self) -> torch.device:
        """Return CPU so the DataLoader generator matches Accelerator expectation."""
        return torch.device("cpu")

    def get_train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_dataset = self.train_dataset
        data_collator = self.data_collator

        device = self._generator_device()
        generator = torch.Generator(device=device)
        if self.args.seed:
            generator.manual_seed(self.args.seed)

        dataloader_params = {
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
            "prefetch_factor": self.args.dataloader_prefetch_factor,
        }

        if isinstance(train_dataset, IterableDataset):
            dataloader_params.update(
                {
                    "batch_size": self.args.train_batch_size,
                    "drop_last": self.args.dataloader_drop_last,
                }
            )
        elif isinstance(train_dataset, IterableDatasetDict):
            raise ValueError(
                "Sentence Transformers is not compatible with IterableDatasetDict. Please use a DatasetDict instead."
            )
        elif isinstance(train_dataset, DatasetDict):
            for dataset_name, dataset in train_dataset.items():
                self.validate_column_names(dataset, dataset_name=dataset_name)
                if isinstance(dataset, IterableDataset):
                    raise ValueError(
                        "Sentence Transformers is not compatible with a DatasetDict containing an IterableDataset."
                    )
            if isinstance(self.loss, dict):
                train_dataset = self.add_dataset_name_column(train_dataset)
            batch_samplers = [
                self.get_batch_sampler(
                    dataset,
                    batch_size=self.args.train_batch_size,
                    drop_last=self.args.dataloader_drop_last,
                    valid_label_columns=data_collator.valid_label_columns,
                    generator=generator,
                )
                for dataset in train_dataset.values()
            ]
            train_dataset = ConcatDataset(train_dataset.values())
            batch_sampler = self.get_multi_dataset_batch_sampler(
                dataset=train_dataset,
                batch_samplers=batch_samplers,
                generator=generator,
                seed=self.args.seed,
            )
            dataloader_params["batch_sampler"] = batch_sampler
        elif isinstance(train_dataset, Dataset):
            self.validate_column_names(train_dataset)
            batch_sampler = self.get_batch_sampler(
                train_dataset,
                batch_size=self.args.train_batch_size,
                drop_last=self.args.dataloader_drop_last,
                valid_label_columns=data_collator.valid_label_columns,
                generator=generator,
            )
            dataloader_params["batch_sampler"] = batch_sampler
        else:
            raise ValueError(
                "Unsupported `train_dataset` type. Use a Dataset, DatasetDict, or IterableDataset for training."
            )

        self.accelerator.even_batches = False
        self._train_dataloader = self.accelerator.prepare(DataLoader(train_dataset, **dataloader_params))
        return self._train_dataloader

    def get_eval_dataloader(self, eval_dataset: Optional[Dataset] = None) -> DataLoader:
        if eval_dataset is None and self.eval_dataset is None:
            if self.evaluator is not None:
                return DataLoader([])
            raise ValueError("Trainer: evaluation requires an eval_dataset.")
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        data_collator = self.data_collator

        device = self._generator_device()
        generator = torch.Generator(device=device)
        if self.args.seed:
            generator.manual_seed(self.args.seed)

        dataloader_params = {
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
            "prefetch_factor": self.args.dataloader_prefetch_factor,
        }
        if isinstance(eval_dataset, IterableDataset):
            dataloader_params.update(
                {
                    "batch_size": self.args.eval_batch_size,
                    "drop_last": self.args.dataloader_drop_last,
                }
            )
        elif isinstance(eval_dataset, IterableDatasetDict):
            raise ValueError(
                "Sentence Transformers is not compatible with IterableDatasetDict. Please use a DatasetDict instead."
            )
        elif isinstance(eval_dataset, DatasetDict):
            for dataset in eval_dataset.values():
                if isinstance(dataset, IterableDataset):
                    raise ValueError(
                        "Sentence Transformers is not compatible with a DatasetDict containing an IterableDataset."
                    )
            if isinstance(self.loss, dict):
                eval_dataset = self.add_dataset_name_column(eval_dataset)
            batch_samplers = [
                self.get_batch_sampler(
                    dataset,
                    batch_size=self.args.eval_batch_size,
                    drop_last=self.args.dataloader_drop_last,
                    valid_label_columns=data_collator.valid_label_columns,
                    generator=generator,
                )
                for dataset in eval_dataset.values()
            ]
            eval_dataset = ConcatDataset(eval_dataset.values())
            batch_sampler = self.get_multi_dataset_batch_sampler(
                dataset=eval_dataset,
                batch_samplers=batch_samplers,
                generator=generator,
                seed=self.args.seed,
            )
            dataloader_params["batch_sampler"] = batch_sampler
        elif isinstance(eval_dataset, Dataset):
            batch_sampler = self.get_batch_sampler(
                eval_dataset,
                batch_size=self.args.eval_batch_size,
                drop_last=self.args.dataloader_drop_last,
                valid_label_columns=data_collator.valid_label_columns,
                generator=generator,
            )
            dataloader_params["batch_sampler"] = batch_sampler
        else:
            raise ValueError(
                "Unsupported `eval_dataset` type. Use a Dataset, DatasetDict, or IterableDataset for evaluation."
            )

        self.accelerator.even_batches = True
        return self.accelerator.prepare(DataLoader(eval_dataset, **dataloader_params))


class EmbeddingFineTuner:
    """
    Fine-tunes embedding models using Matryoshka Representation Learning.

    This class implements the complete fine-tuning pipeline:
    1. Load and prepare training data (positive pairs or triplets)
    2. Initialize base model with appropriate settings
    3. Configure Matryoshka loss with MultipleNegativesRankingLoss
    4. Train model with validation
    5. Save best checkpoint and training metrics
    """

    def __init__(self, config: FineTuningConfig):
        """
        Initialize fine-tuner with configuration.

        Args:
            config: Fine-tuning configuration
        """
        self.config = adjust_config_for_hardware(config)
        self.job_id = str(uuid.uuid4())[:8]
        self.jobs_dir = Path("./fine_tuning_jobs")
        self.jobs_dir.mkdir(exist_ok=True)

        # Current job state
        self.current_job: Optional[FineTuningJob] = None
        self.model: Optional[SentenceTransformer] = None
        self.trainer: Optional[SentenceTransformerTrainer] = None

        logger.info(f"Initialized EmbeddingFineTuner with job_id={self.job_id}")

        # Validate disk space before starting
        self._validate_disk_space()

    def _validate_disk_space(self, min_required_gb: float = 5.0):
        """
        Validate available disk space before starting fine-tuning.

        Args:
            min_required_gb: Minimum required disk space in GB

        Raises:
            RuntimeError: If insufficient disk space available
        """
        try:
            output_dir = Path(self.config.output_dir) if self.config.output_dir else Path('.')
            # Create parent directory if it doesn't exist to allow disk_usage check
            output_dir.parent.mkdir(parents=True, exist_ok=True)
            # Check disk space on parent directory (which definitely exists)
            check_dir = output_dir.parent if not output_dir.exists() else output_dir
            disk_usage = shutil.disk_usage(check_dir)
            available_gb = disk_usage.free / (1024**3)

            logger.info(f"Available disk space: {available_gb:.2f} GB")

            if available_gb < min_required_gb:
                error_msg = (
                    f"Insufficient disk space: {available_gb:.2f} GB available, "
                    f"{min_required_gb:.2f} GB required minimum. "
                    f"Please free up disk space before fine-tuning."
                )
                logger.error(error_msg)
                raise RuntimeError(error_msg)

            # Warn if disk space is limited
            if available_gb < 10:
                logger.warning(
                    f"Limited disk space ({available_gb:.2f} GB). "
                    f"Fine-tuning may fail if space runs out. "
                    f"Recommend having at least 10 GB free."
                )

        except Exception as e:
            logger.warning(f"Could not validate disk space: {e}")

    def _cleanup_checkpoints(self, keep_best: bool = True):
        """
        Clean up intermediate checkpoints to free disk space.

        Args:
            keep_best: Whether to keep the best model checkpoint
        """
        try:
            output_dir = self.config.get_output_dir()
            logger.info(f"Cleaning up checkpoints in {output_dir}")

            # Find all checkpoint directories
            checkpoint_dirs = [
                d for d in output_dir.iterdir()
                if d.is_dir() and d.name.startswith('checkpoint-')
            ]

            # Remove all intermediate checkpoints
            for checkpoint_dir in checkpoint_dirs:
                try:
                    shutil.rmtree(checkpoint_dir)
                    logger.info(f"Removed checkpoint: {checkpoint_dir.name}")
                except Exception as e:
                    logger.warning(f"Could not remove {checkpoint_dir}: {e}")

            # Report freed space
            disk_usage = shutil.disk_usage(output_dir)
            available_gb = disk_usage.free / (1024**3)
            logger.info(f"Checkpoint cleanup complete. Available disk space: {available_gb:.2f} GB")

        except Exception as e:
            logger.error(f"Error during checkpoint cleanup: {e}")

    def start_fine_tuning(
        self,
        training_data_path: Optional[str] = None,
        validation_data_path: Optional[str] = None
    ) -> FineTuningJob:
        """
        Start fine-tuning process.

        Args:
            training_data_path: Path to training data JSON
            validation_data_path: Path to validation data JSON

        Returns:
            FineTuningJob object with status and metadata
        """
        # Create job
        self.current_job = FineTuningJob(
            job_id=self.job_id,
            config=self.config,
            status=FineTuningStatus.PENDING,
            created_at=datetime.now().isoformat(),
            total_epochs=self.config.training_args.num_train_epochs
        )

        try:
            # Update paths if provided
            if training_data_path:
                self.config.training_data_path = training_data_path
            if validation_data_path:
                self.config.validation_data_path = validation_data_path

            # Create output directory before any operations
            output_dir = Path(self.config.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created output directory: {output_dir}")

            # Free GPU memory by unloading Ollama models before training
            if self.config.device == "cuda":
                self._unload_ollama_models()

            # Save initial job state
            self._save_job_state()

            # Execute pipeline
            self._prepare_training_data()
            self._load_model()
            self._setup_trainer()
            self._train()
            self._save_results()

            # Run post-training evaluation if validation data available
            if self.config.validation_data_path and self.config.evaluation_enabled:
                logger.info("Starting post-training evaluation...")
                self._evaluate_model()
            else:
                logger.info("Skipping post-training evaluation (validation data not available or evaluation disabled)")

            # Mark as completed
            self.current_job.status = FineTuningStatus.COMPLETED
            self.current_job.completed_at = datetime.now().isoformat()
            self._save_job_state()

            logger.info(f"Fine-tuning completed successfully for job {self.job_id}")
            return self.current_job

        except Exception as e:
            logger.error(f"Fine-tuning failed for job {self.job_id}: {e}")
            self.current_job.status = FineTuningStatus.FAILED
            self.current_job.error_message = str(e)
            self.current_job.completed_at = datetime.now().isoformat()
            self._save_job_state()
            raise

    def _unload_ollama_models(self) -> None:
        """Unload all Ollama models from GPU to free VRAM for fine-tuning."""
        try:
            import subprocess
            result = subprocess.run(
                ["ollama", "ps"],
                capture_output=True, text=True, timeout=10
            )
            if result.returncode != 0:
                logger.debug("Ollama not running or not available, skipping unload")
                return

            # Parse loaded models from 'ollama ps' output (skip header line)
            lines = result.stdout.strip().split('\n')
            if len(lines) <= 1:
                logger.info("No Ollama models loaded in GPU memory")
                return

            for line in lines[1:]:
                model_name = line.split()[0] if line.strip() else None
                if model_name:
                    logger.info(f"Unloading Ollama model '{model_name}' to free GPU memory")
                    subprocess.run(
                        ["ollama", "stop", model_name],
                        capture_output=True, text=True, timeout=30
                    )

            logger.info("Ollama models unloaded, GPU memory freed for fine-tuning")
        except FileNotFoundError:
            logger.debug("Ollama CLI not found, skipping unload")
        except Exception as e:
            logger.warning(f"Could not unload Ollama models: {e}")

    def _prepare_training_data(self) -> None:
        """Prepare training data from synthetic dataset"""
        self.current_job.status = FineTuningStatus.PREPARING_DATA
        self._save_job_state()
        logger.info("Preparing training data...")

        try:
            # Check if training data paths are already set AND in correct format
            training_data_needs_conversion = True
            raw_training_dataset = None
            
            if self.config.training_data_path and Path(self.config.training_data_path).exists():
                # Verify the file has the correct format (anchor/positive columns)
                try:
                    import json
                    with open(self.config.training_data_path, 'r', encoding='utf-8') as f:
                        sample = json.load(f)
                        if isinstance(sample, list) and len(sample) > 0:
                            first_item = sample[0]
                            # Check if it has anchor/positive columns (processed format)
                            if 'anchor' in first_item and 'positive' in first_item:
                                logger.info(f"Using existing training data in correct format: {self.config.training_data_path}")
                                training_data_needs_conversion = False
                            else:
                                # File exists but is in wrong format - load it for conversion
                                logger.info(f"Training data file exists but is in wrong format (has {list(first_item.keys())}), will convert...")
                                with open(self.config.training_data_path, 'r', encoding='utf-8') as f:
                                    raw_training_dataset = json.load(f)
                        else:
                            logger.info(f"Training data file exists but is empty or invalid format, will regenerate...")
                except Exception as e:
                    logger.warning(f"Could not verify training data format: {e}, will load from workflow...")

            # Convert training data if needed
            if training_data_needs_conversion:
                # Load synthetic dataset if not already loaded
                if raw_training_dataset is None:
                    if not self.config.workflow_id:
                        raise ValueError("workflow_id is required to load synthetic dataset")

                    # Load training set from workflow
                    logger.info(f"Loading training dataset from workflow {self.config.workflow_id}")
                    raw_training_dataset = load_synthetic_dataset(
                        workflow_id=self.config.workflow_id,
                        dataset_type='training',
                        chunking_method=self.config.chunking_method
                    )
                
                training_dataset = raw_training_dataset

                # Convert to training format
                processor = TrainingDataProcessor()

                if self.config.use_triplets:
                    training_examples = processor.create_triplets(training_dataset, include_context=True)
                    format_name = 'triplets'
                else:
                    training_examples = processor.create_positive_pairs(training_dataset, include_context=True)
                    format_name = 'positive_pairs'

                # Save training data
                output_dir = self.config.get_output_dir() / "training_data"
                output_dir.mkdir(parents=True, exist_ok=True)

                training_path = output_dir / f"{format_name}_training.json"
                processor.save_training_data(training_examples, training_path, format_name)
                self.config.training_data_path = str(training_path)
                
                logger.info(f"Prepared {len(training_examples)} training examples")

                # Get and log statistics
                stats = processor.get_statistics(training_examples)
                logger.info(f"Training data statistics: {stats}")
            else:
                # Training data already in correct format, but we still need processor for validation
                processor = TrainingDataProcessor()
                # Determine format name from existing file
                format_name = 'triplets' if self.config.use_triplets else 'positive_pairs'

            # Load and prepare validation data if available
            # Check if validation data path exists but needs conversion
            raw_validation_dataset = None
            validation_needs_conversion = False
            if self.config.validation_data_path and Path(self.config.validation_data_path).exists():
                try:
                    import json
                    with open(self.config.validation_data_path, 'r', encoding='utf-8') as f:
                        sample = json.load(f)
                        if isinstance(sample, list) and len(sample) > 0:
                            first_item = sample[0]
                            if 'anchor' in first_item and 'positive' in first_item:
                                # Already in correct format
                                logger.info(f"Using existing validation data in correct format: {self.config.validation_data_path}")
                            else:
                                # File exists but is in wrong format - load it for conversion
                                validation_needs_conversion = True
                                logger.info(f"Validation data file exists but is in wrong format (has {list(first_item.keys())}), will convert...")
                                with open(self.config.validation_data_path, 'r', encoding='utf-8') as f:
                                    raw_validation_dataset = json.load(f)
                        else:
                            validation_needs_conversion = True
                except Exception as e:
                    logger.warning(f"Could not verify validation data format: {e}, will load from workflow...")
                    validation_needs_conversion = True
            
            if validation_needs_conversion or (not self.config.validation_data_path or not Path(self.config.validation_data_path).exists()):
                try:
                    if raw_validation_dataset is None:
                        # Load from workflow if not already loaded from file
                        if not self.config.workflow_id:
                            raise ValueError("workflow_id is required to load validation dataset")
                        logger.info(f"Loading validation dataset from workflow {self.config.workflow_id}")
                        raw_validation_dataset = load_synthetic_dataset(
                            workflow_id=self.config.workflow_id,
                            dataset_type='evaluation',
                            chunking_method=self.config.chunking_method
                        )
                    
                    validation_dataset = raw_validation_dataset

                    if self.config.use_triplets:
                        validation_examples = processor.create_triplets(validation_dataset, include_context=True)
                    else:
                        validation_examples = processor.create_positive_pairs(validation_dataset, include_context=True)

                    validation_path = output_dir / f"{format_name}_validation.json"
                    processor.save_training_data(validation_examples, validation_path, format_name)
                    self.config.validation_data_path = str(validation_path)

                    logger.info(f"Prepared {len(validation_examples)} validation examples")

                except FileNotFoundError:
                    logger.warning("Validation dataset not found, training without validation")
            else:
                logger.info(f"Using existing validation data in correct format: {self.config.validation_data_path}")

        except Exception as e:
            logger.error(f"Error preparing training data: {e}")
            raise

    def _load_model(self) -> None:
        """Load base embedding model"""
        self.current_job.status = FineTuningStatus.LOADING_MODEL
        self._save_job_state()
        logger.info(f"Loading model: {self.config.base_model_name}")

        try:
            # Determine model path
            model_path = self.config.model_name_or_path or self.config.base_model_name
            
            # AGGRESSIVE CPU-ONLY MODE: Disable MPS completely
            if self.config.device == "cpu":
                # Disable MPS at environment level
                os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
                os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'
                
                # Set default device to CPU
                torch.set_default_device('cpu')
                
                # Clear any MPS cache that might exist
                if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                    try:
                        torch.mps.empty_cache()
                    except:
                        pass
                
                logger.info("PyTorch configured for CPU-only mode (MPS disabled)")

            # Load model with appropriate settings
            model_kwargs = {}

            # Use Flash Attention 2 (SDPA) if available on GPU
            if self.config.device == "cuda":
                model_kwargs["attn_implementation"] = "sdpa"

            # Create model card data
            model_card_data = SentenceTransformerModelCardData(
                language="de",  # German language
                license="apache-2.0",
                model_name=f"{self.config.base_model_name.split('/')[-1]}-matryoshka-finetuned"
            )

            # Load model
            self.model = SentenceTransformer(
                model_path,
                model_kwargs=model_kwargs,
                model_card_data=model_card_data,
                trust_remote_code=self.config.trust_remote_code,
                device=self.config.device
            )

            logger.info(f"Model loaded successfully on {self.config.device}")
            logger.info(f"Model max sequence length: {self.model.max_seq_length}")
            
            # Enable gradient checkpointing to reduce memory usage
            # This trades computation time for memory (recomputes activations during backward pass)
            try:
                if hasattr(self.model[0].auto_model, 'gradient_checkpointing_enable'):
                    self.model[0].auto_model.gradient_checkpointing_enable()
                    logger.info("Gradient checkpointing enabled - memory usage reduced by ~20-30%")
                elif hasattr(self.model, 'gradient_checkpointing_enable'):
                    self.model.gradient_checkpointing_enable()
                    logger.info("Gradient checkpointing enabled - memory usage reduced by ~20-30%")
            except Exception as e:
                logger.warning(f"Could not enable gradient checkpointing: {e}")

        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise

    def _setup_trainer(self) -> None:
        """Setup trainer with Matryoshka loss and training arguments"""
        logger.info("Setting up trainer...")

        try:
            # Load training dataset
            train_dataset = load_dataset(
                "json",
                data_files=self.config.training_data_path,
                split="train"
            )

            # Select appropriate columns based on format
            if self.config.use_triplets:
                train_dataset = train_dataset.select_columns(['anchor', 'positive', 'negative'])
            else:
                train_dataset = train_dataset.select_columns(['anchor', 'positive'])

            logger.info(f"Loaded {len(train_dataset)} training examples")

            # Load validation dataset if available
            eval_dataset = None
            if self.config.validation_data_path and Path(self.config.validation_data_path).exists():
                try:
                    eval_dataset = load_dataset(
                        "json",
                        data_files=self.config.validation_data_path,
                        split="train"
                    )

                    # Select same columns as training dataset
                    if self.config.use_triplets:
                        eval_dataset = eval_dataset.select_columns(['anchor', 'positive', 'negative'])
                    else:
                        eval_dataset = eval_dataset.select_columns(['anchor', 'positive'])

                    logger.info(f"Loaded {len(eval_dataset)} validation examples")
                except Exception as e:
                    logger.warning(f"Could not load validation dataset: {e}")
                    eval_dataset = None

            # Setup loss function
            inner_loss = MultipleNegativesRankingLoss(self.model)
            loss = MatryoshkaLoss(
                model=self.model,
                loss=inner_loss,
                matryoshka_dims=self.config.matryoshka_config.dimensions
            )

            logger.info(f"Configured Matryoshka loss with dimensions: {self.config.matryoshka_config.dimensions}")

            # Setup training arguments
            output_dir = str(self.config.get_output_dir())

            # Adjust eval_strategy based on whether we have validation data
            eval_strategy = self.config.training_args.eval_strategy
            if eval_dataset is None and eval_strategy != "no":
                logger.warning("No validation dataset available, disabling evaluation during training")
                eval_strategy = "no"

            training_args = SentenceTransformerTrainingArguments(
                output_dir=output_dir,
                num_train_epochs=self.config.training_args.num_train_epochs,
                per_device_train_batch_size=self.config.training_args.per_device_train_batch_size,
                per_device_eval_batch_size=self.config.training_args.per_device_eval_batch_size,
                gradient_accumulation_steps=self.config.training_args.gradient_accumulation_steps,
                warmup_ratio=self.config.training_args.warmup_ratio,
                learning_rate=self.config.training_args.learning_rate,
                lr_scheduler_type=self.config.training_args.lr_scheduler_type,
                optim=self.config.training_args.optim,
                weight_decay=self.config.training_args.weight_decay,
                fp16=self.config.training_args.fp16,
                bf16=self.config.training_args.bf16,
                tf32=self.config.training_args.tf32,
                batch_sampler=BatchSamplers.NO_DUPLICATES,
                # Checkpoint saving disabled (prevents memory/disk issues)
                eval_strategy="no",  # Force disable evaluation during training
                save_strategy="no",  # Force disable checkpoint saving during training
                save_steps=999999,  # Effectively disable step-based saving
                eval_steps=999999,  # Effectively disable step-based evaluation
                logging_steps=self.config.training_args.logging_steps,
                save_total_limit=1,  # Only keep final model
                load_best_model_at_end=False,  # Don't load best model at end
                save_safetensors=True,  # Use efficient safetensors format
                save_only_model=True,  # Don't save optimizer states
                save_on_each_node=False,  # Don't save on each node
                run_name=self.config.run_name,
                seed=self.config.training_args.seed
            )

            logger.info(f"Training configuration:")
            logger.info(f"  - Epochs: {self.config.training_args.num_train_epochs}")
            logger.info(f"  - Save strategy: no (all checkpoint saving disabled)")
            logger.info(f"  - Eval strategy: no (evaluation during training disabled)")
            logger.info(f"  - Intermediate checkpoints: DISABLED")
            logger.info(f"  - Final model will be saved manually after training completes")
            logger.info(f"  - Memory optimizations: enabled (no checkpoint overhead)")

            # Setup evaluator if validation data is available
            evaluator = None
            if self.config.validation_data_path and self.config.evaluation_enabled and eval_dataset is not None:
                try:
                    from .fine_tuning_evaluator import create_training_evaluator
                    evaluator = create_training_evaluator(
                        self.config.validation_data_path,
                        self.config.matryoshka_config.dimensions
                    )
                    logger.info("Configured evaluator for validation")
                except Exception as e:
                    logger.warning(f"Could not setup evaluator: {e}")

            # Create trainer with eval_dataset if available
            trainer_kwargs = {
                'model': self.model,
                'args': training_args,
                'train_dataset': train_dataset,
                'loss': loss,
                'evaluator': evaluator
            }

            # Add eval_dataset only if we have one
            if eval_dataset is not None:
                trainer_kwargs['eval_dataset'] = eval_dataset
                logger.info("Added eval_dataset to trainer")

            self.trainer = _CUDAGeneratorTrainer(**trainer_kwargs)

            logger.info("Trainer setup completed")

        except Exception as e:
            logger.error(f"Error setting up trainer: {e}")
            raise

    def _train(self) -> None:
        """Execute training"""
        self.current_job.status = FineTuningStatus.TRAINING
        self.current_job.started_at = datetime.now().isoformat()
        self._save_job_state()

        logger.info("Starting training...")
        logger.info(f"Total epochs: {self.config.training_args.num_train_epochs}")
        logger.info(f"Device: {self.config.device}")
        
        # Final safety check: ensure CPU-only mode before training
        if self.config.device == "cpu":
            os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
            torch.set_default_device('')
            logger.info("Final check: CPU-only mode enforced")

        try:
            # Start training
            train_result = self.trainer.train()

            # Extract training metrics
            self.current_job.training_loss = train_result.training_loss if hasattr(train_result, 'training_loss') else 0.0

            logger.info("Training completed successfully")
            logger.info(f"Final training loss: {self.current_job.training_loss:.4f}")

            # Save the final model (critical when save_strategy="no")
            best_model_dir = self.config.get_best_model_dir()

            # CRITICAL FIX: Create directory before saving
            best_model_dir.mkdir(parents=True, exist_ok=True)

            logger.info(f"Saving final fine-tuned model to: {best_model_dir}")

            # Use save_model to save only the model (not optimizer/scheduler if save_only_model=True)
            self.trainer.save_model(str(best_model_dir))
            self.current_job.best_model_path = str(best_model_dir)

            logger.info(f"Final model saved successfully to: {best_model_dir}")

            # Get final model size for logging
            model_size = sum(f.stat().st_size for f in Path(best_model_dir).rglob('*') if f.is_file())
            model_size_mb = model_size / (1024 * 1024)
            logger.info(f"Final model size: {model_size_mb:.2f} MB")

            # Clean up any intermediate checkpoints (if save_strategy was not "no")
            if self.config.training_args.save_strategy != "no":
                logger.info("Cleaning up intermediate checkpoints...")
                self._cleanup_checkpoints(keep_best=True)
            else:
                logger.info("No intermediate checkpoints to clean up (save_strategy='no')")
            
            # Clear memory cache after training
            try:
                import gc
                logger.info("Performing post-training memory cleanup...")
                
                # Garbage collection
                gc.collect()
                gc.collect()
                
                # Clear device caches
                if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                logger.info("Memory cleanup completed")
                
            except Exception as e:
                logger.warning(f"Post-training memory cleanup error: {e}")

        except Exception as e:
            logger.error(f"Error during training: {e}")
            raise

    def _save_results(self) -> None:
        """Save training results and metadata"""
        logger.info("Saving training results...")

        try:
            output_dir = self.config.get_output_dir()

            # Save configuration
            config_path = output_dir / "config.json"
            self.config.save_to_json(config_path)

            # Save training metrics
            metrics = {
                'job_id': self.job_id,
                'model_name': self.config.base_model_name,
                'training_loss': self.current_job.training_loss,
                'total_epochs': self.config.training_args.num_train_epochs,
                'matryoshka_dimensions': self.config.matryoshka_config.dimensions,
                'training_completed_at': datetime.now().isoformat()
            }

            metrics_path = output_dir / "training_metrics.json"
            with open(metrics_path, 'w') as f:
                json.dump(metrics, f, indent=2)

            logger.info(f"Training results saved to: {output_dir}")

        except Exception as e:
            logger.error(f"Error saving results: {e}")
            raise

    def _evaluate_model(self) -> None:
        """Evaluate fine-tuned model on validation set"""
        self.current_job.status = FineTuningStatus.EVALUATING
        logger.info("Evaluating fine-tuned model...")

        try:
            from .fine_tuning_evaluator import evaluate_fine_tuned_model

            # Get model path and validation data path
            model_path = str(self.current_job.best_model_path)
            validation_data_path = str(self.config.validation_data_path)
            output_dir = self.config.get_output_dir()

            logger.info(f"Model path: {model_path}")
            logger.info(f"Validation data: {validation_data_path}")
            logger.info(f"Matryoshka dimensions: {self.config.matryoshka_config.dimensions}")

            # Run evaluation
            evaluation_results = evaluate_fine_tuned_model(
                model_path=model_path,
                validation_data_path=validation_data_path,
                matryoshka_dimensions=self.config.matryoshka_config.dimensions,
                output_dir=output_dir
            )

            # Log results summary
            logger.info("Evaluation completed successfully!")
            for dim, metrics in evaluation_results.items():
                logger.info(f"\nDimension {dim} results:")
                logger.info(f"  NDCG@10: {metrics.ndcg_at_10:.4f}")
                logger.info(f"  MRR@10: {metrics.mrr_at_10:.4f}")
                logger.info(f"  MAP@100: {metrics.map_at_100:.4f}")
                logger.info(f"  Accuracy@10: {metrics.accuracy_at_10:.4f}")

            # Save evaluation summary to job
            self.current_job.evaluation_metrics = {
                dim: metrics.to_dict()
                for dim, metrics in evaluation_results.items()
            }

            logger.info(f"Evaluation results saved to: {output_dir / 'evaluation_results.json'}")

        except Exception as e:
            logger.error(f"Error during evaluation: {e}")
            logger.warning("Continuing despite evaluation error (training completed successfully)")
            # Don't raise - evaluation failure shouldn't fail the entire job

    def _save_job_state(self) -> None:
        """Save current job state to file"""
        try:
            job_file = self.jobs_dir / f"{self.job_id}.json"
            with open(job_file, 'w') as f:
                json.dump(self.current_job.to_dict(), f, indent=2)
        except Exception as e:
            logger.error(f"Error saving job state: {e}")

    def get_job_status(self) -> Optional[FineTuningJob]:
        """Get current job status"""
        return self.current_job

    @staticmethod
    def load_job(job_id: str) -> Optional[FineTuningJob]:
        """Load job state from file"""
        try:
            job_file = Path("./fine_tuning_jobs") / f"{job_id}.json"
            if not job_file.exists():
                return None

            with open(job_file, 'r') as f:
                job_data = json.load(f)

            return FineTuningJob.from_dict(job_data)

        except Exception as e:
            logger.error(f"Error loading job {job_id}: {e}")
            return None

    @staticmethod
    def list_jobs() -> List[FineTuningJob]:
        """List all fine-tuning jobs"""
        jobs_dir = Path("./fine_tuning_jobs")
        if not jobs_dir.exists():
            return []

        jobs = []
        for job_file in jobs_dir.glob("*.json"):
            try:
                with open(job_file, 'r') as f:
                    job_data = json.load(f)
                jobs.append(FineTuningJob.from_dict(job_data))
            except Exception as e:
                logger.error(f"Error loading job from {job_file}: {e}")

        # Sort by created_at (most recent first)
        jobs.sort(key=lambda x: x.created_at, reverse=True)
        return jobs


def fine_tune_model(
    model_name: str,
    workflow_id: str,
    chunking_method: Optional[str] = None,
    output_dir: str = "./fine_tuned_models",
    num_epochs: int = 4,
    **kwargs
) -> FineTuningJob:
    """
    Convenience function to fine-tune an embedding model.

    Args:
        model_name: HuggingFace model name
        workflow_id: Workflow ID with synthetic dataset
        chunking_method: Chunking method used
        output_dir: Output directory
        num_epochs: Number of training epochs
        **kwargs: Additional configuration parameters

    Returns:
        FineTuningJob with status and results
    """
    # Create configuration
    config = FineTuningConfig(
        base_model_name=model_name,
        workflow_id=workflow_id,
        chunking_method=chunking_method,
        output_dir=output_dir
    )

    # Update epochs
    config.training_args.num_train_epochs = num_epochs

    # Apply any additional kwargs
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)
        elif hasattr(config.training_args, key):
            setattr(config.training_args, key, value)

    # Create fine-tuner and start
    fine_tuner = EmbeddingFineTuner(config)
    return fine_tuner.start_fine_tuning()
