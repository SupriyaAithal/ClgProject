"""
Fine-Tuning Configuration

Configuration management for embedding model fine-tuning with Matryoshka learning.
Based on parameters from 4_finetuning_embedding_model.ipynb
"""

import os
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass, field, asdict
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class MatryoshkaConfig:
    """
    Configuration for Matryoshka Representation Learning.

    Matryoshka allows training models that can produce embeddings of different
    dimensions while maintaining quality, enabling efficient storage and retrieval.
    """
    dimensions: List[int] = field(default_factory=lambda: [768, 512, 256, 128])
    primary_dimension: int = 768  # Dimension to optimize primarily

    def __post_init__(self):
        """Validate configuration"""
        if not self.dimensions:
            raise ValueError("Matryoshka dimensions cannot be empty")

        if self.primary_dimension not in self.dimensions:
            raise ValueError(f"Primary dimension {self.primary_dimension} must be in dimensions list")

        # Sort dimensions from large to small (required by Matryoshka)
        self.dimensions = sorted(self.dimensions, reverse=True)


@dataclass
class TrainingArguments:
    """
    Training hyperparameters for embedding fine-tuning.

    Based on best practices from the Jupyter notebook with SentenceTransformers.
    """
    # Training duration
    num_train_epochs: int = 4
    max_steps: int = -1  # -1 means use num_epochs

    # Batch sizes
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 8  # Effective batch = 8 * 8 = 64

    # Learning rate
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    lr_scheduler_type: str = "cosine"

    # Optimization
    optim: str = "adamw_torch_fused"  # Fused AdamW for better performance
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # Precision
    fp16: bool = False  # Set to True if GPU supports FP16
    bf16: bool = True   # Set to True if GPU supports BF16 (better for stability)
    tf32: bool = True   # TensorFloat-32 for NVIDIA Ampere GPUs

    # Evaluation and saving
    # AGGRESSIVE DISK OPTIMIZATION: Only save final model, no intermediate checkpoints
    eval_strategy: str = "no"  # Disabled during training (post-training eval still runs)
    eval_steps: int = 100
    save_strategy: str = "no"  # Don't save checkpoints during training (saves 80-90% disk space)
    save_steps: int = 100
    save_total_limit: int = 1  # Keep only final model
    load_best_model_at_end: bool = False  # Not applicable when save_strategy="no"
    save_safetensors: bool = True  # Use safetensors format (more efficient)
    save_only_model: bool = True  # Skip optimizer/scheduler states (saves ~60% disk space per checkpoint)

    # Metric for best model
    metric_for_best_model: str = "eval_dim_768_cosine_ndcg@10"

    # Logging
    logging_steps: int = 50
    logging_first_step: bool = True
    report_to: List[str] = field(default_factory=lambda: ["none"])  # Can add "tensorboard", "wandb"

    # Other
    seed: int = 42
    dataloader_num_workers: int = 0  # 0 for debugging, increase for faster loading
    dataloader_pin_memory: bool = False  # Pin memory for faster CPU→GPU transfers (GPU only)
    dataloader_prefetch_factor: int = 2  # Prefetch factor for data loading
    remove_unused_columns: bool = False

    def to_sentence_transformer_args(self, output_dir: str) -> Dict[str, Any]:
        """Convert to SentenceTransformerTrainingArguments format"""
        from sentence_transformers.training_args import BatchSamplers

        args_dict = asdict(self)
        args_dict['output_dir'] = output_dir
        args_dict['batch_sampler'] = BatchSamplers.NO_DUPLICATES  # Important for MultipleNegativesRankingLoss

        return args_dict


@dataclass
class FineTuningConfig:
    """
    Complete configuration for fine-tuning embedding models.
    """
    # Model configuration
    base_model_name: str = "Alibaba-NLP/gte-large-en-v1.5"
    model_name_or_path: Optional[str] = None  # Path to local model if available
    trust_remote_code: bool = True

    # Training data
    training_data_path: Optional[str] = None
    validation_data_path: Optional[str] = None
    max_seq_length: int = 512
    use_triplets: bool = False  # False = positive pairs, True = triplets

    # Training configuration
    training_args: TrainingArguments = field(default_factory=TrainingArguments)
    matryoshka_config: MatryoshkaConfig = field(default_factory=MatryoshkaConfig)

    # Output configuration
    output_dir: str = "./fine_tuned_models"
    run_name: Optional[str] = None
    experiment_name: Optional[str] = None

    # Hardware configuration
    use_cuda: bool = True
    device: str = "cuda"  # "auto", "cuda", "cpu"

    # Workflow integration
    workflow_id: Optional[str] = None
    chunking_method: Optional[str] = None
    auto_deploy: bool = False  # Automatically use fine-tuned model in evaluation

    # Evaluation configuration
    evaluation_enabled: bool = True
    min_improvement_threshold: float = 0.05  # Minimum 5% improvement required

    def __post_init__(self):
        """Post-initialization validation and setup"""
        # Auto-generate run name if not provided
        if not self.run_name:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_short = self.base_model_name.split('/')[-1].replace('-', '_')
            self.run_name = f"{model_short}_{timestamp}"

        # Set device
        if self.device == "auto":
            import torch
            if torch.cuda.is_available() and self.use_cuda:
                self.device = "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() and self.use_cuda:
                self.device = "mps"
            else:
                self.device = "cpu"

        # Update precision settings based on device
        if self.device == "cpu":
            self.training_args.fp16 = False
            self.training_args.bf16 = False
            self.training_args.tf32 = False
        elif self.device == "mps":
            # MPS doesn't support mixed precision well - disable it
            self.training_args.fp16 = False
            self.training_args.bf16 = False
            self.training_args.tf32 = False

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'FineTuningConfig':
        """Create configuration from dictionary"""
        # Extract nested configs
        training_args_dict = config_dict.pop('training_args', {})
        matryoshka_dict = config_dict.pop('matryoshka_config', {})

        training_args = TrainingArguments(**training_args_dict)
        matryoshka_config = MatryoshkaConfig(**matryoshka_dict)

        return cls(
            training_args=training_args,
            matryoshka_config=matryoshka_config,
            **config_dict
        )

    @classmethod
    def from_json(cls, json_path: Path) -> 'FineTuningConfig':
        """Load configuration from JSON file"""
        try:
            with open(json_path, 'r') as f:
                config_dict = json.load(f)
            return cls.from_dict(config_dict)
        except Exception as e:
            logger.error(f"Error loading config from {json_path}: {e}")
            raise

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary"""
        return {
            'base_model_name': self.base_model_name,
            'model_name_or_path': self.model_name_or_path,
            'trust_remote_code': self.trust_remote_code,
            'training_data_path': self.training_data_path,
            'validation_data_path': self.validation_data_path,
            'max_seq_length': self.max_seq_length,
            'use_triplets': self.use_triplets,
            'training_args': asdict(self.training_args),
            'matryoshka_config': asdict(self.matryoshka_config),
            'output_dir': self.output_dir,
            'run_name': self.run_name,
            'experiment_name': self.experiment_name,
            'use_cuda': self.use_cuda,
            'device': self.device,
            'workflow_id': self.workflow_id,
            'chunking_method': self.chunking_method,
            'auto_deploy': self.auto_deploy,
            'evaluation_enabled': self.evaluation_enabled,
            'min_improvement_threshold': self.min_improvement_threshold
        }

    def save_to_json(self, json_path: Path) -> None:
        """Save configuration to JSON file"""
        try:
            json_path.parent.mkdir(parents=True, exist_ok=True)
            config_dict = self.to_dict()
            config_dict['saved_at'] = datetime.now().isoformat()

            with open(json_path, 'w') as f:
                json.dump(config_dict, f, indent=2)

            logger.info(f"Configuration saved to {json_path}")
        except Exception as e:
            logger.error(f"Error saving config to {json_path}: {e}")
            raise

    def get_output_dir(self) -> Path:
        """Get full output directory path for this run"""
        output_path = Path(self.output_dir) / self.run_name
        output_path.mkdir(parents=True, exist_ok=True)
        return output_path

    def get_best_model_dir(self) -> Path:
        """Get directory for best model checkpoint"""
        return self.get_output_dir() / "best_model"


def create_default_config(
    model_name: str,
    workflow_id: str,
    chunking_method: Optional[str] = None,
    output_dir: str = "./fine_tuned_models"
) -> FineTuningConfig:
    """
    Create default configuration for a specific model.

    Args:
        model_name: HuggingFace model name or local path
        workflow_id: Workflow ID for training data
        chunking_method: Chunking method used
        output_dir: Output directory for fine-tuned models

    Returns:
        FineTuningConfig with default settings
    """
    return FineTuningConfig(
        base_model_name=model_name,
        workflow_id=workflow_id,
        chunking_method=chunking_method,
        output_dir=output_dir,
        evaluation_enabled=True
    )


def get_supported_models() -> List[Dict[str, str]]:
    """Get list of supported embedding models for fine-tuning"""
    return [
        {
            'name': 'Alibaba-NLP/gte-large-en-v1.5',
            'short_name': 'gte-large',
            'embedding_dim': 1024,
            'description': 'GTE (General Text Embeddings) Large model'
        },
        {
            'name': 'BAAI/bge-large-en-v1.5',
            'short_name': 'bge-large',
            'embedding_dim': 1024,
            'description': 'BGE (BAAI General Embedding) Large model'
        },
        {
            'name': 'neuml/pubmedbert-base-embeddings',
            'short_name': 'pubmedbert',
            'embedding_dim': 768,
            'description': 'PubMedBERT fine-tuned for embeddings (NeuML)'
        },
        {
            'name': 'MedAI-HS/med-gte-hybrid',
            'short_name': 'med-gte-hybrid',
            'embedding_dim': 1024,
            'description': 'Medical GTE model fine-tuned on clinical texts (MIMIC-IV)'
        }
    ]


@dataclass
class GPUCapabilities:
    """GPU capability information"""
    available: bool
    device_count: int
    device_name: Optional[str] = None
    total_memory_gb: Optional[float] = None
    compute_capability: Optional[Tuple[int, int]] = None
    supports_fp16: bool = False
    supports_bf16: bool = False
    supports_tf32: bool = False
    supports_sdpa: bool = True  # SDPA is widely supported
    supports_compile: bool = False  # torch.compile support
    cuda_version: Optional[str] = None


def _safe_init_cuda() -> bool:
    """
    Safely initialize CUDA and verify GPU availability.
    
    This function ensures CUDA is properly initialized before accessing GPU memory,
    preventing NVML initialization errors.
    
    Returns:
        True if CUDA is available and initialized, False otherwise
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        
        # Initialize CUDA context by creating a small tensor on GPU
        # This ensures NVML and CUDA runtime are properly initialized
        try:
            _ = torch.zeros(1, device='cuda')
            torch.cuda.synchronize()  # Ensure CUDA operations complete
            return True
        except Exception as e:
            logger.warning(f"CUDA initialization failed: {e}")
            return False
            
    except Exception as e:
        logger.warning(f"Error checking CUDA availability: {e}")
        return False


def detect_gpu_capabilities() -> GPUCapabilities:
    """
    Detect GPU capabilities including memory, compute capability, and precision support.
    
    Returns:
        GPUCapabilities object with detected GPU information
    """
    import torch
    
    capabilities = GPUCapabilities(available=False, device_count=0)
    
    # Safely initialize CUDA before accessing GPU properties
    if not _safe_init_cuda():
        logger.info("CUDA not available or failed to initialize - no GPU detected")
        return capabilities
    
    try:
        capabilities.available = True
        capabilities.device_count = torch.cuda.device_count()
        
        # Get primary GPU (device 0) information
        device = torch.device("cuda:0")
        capabilities.device_name = torch.cuda.get_device_name(0)
        
        # Get GPU memory
        total_memory_bytes = torch.cuda.get_device_properties(0).total_memory
        capabilities.total_memory_gb = total_memory_bytes / (1024**3)
        
        # Get compute capability
        props = torch.cuda.get_device_properties(0)
        capabilities.compute_capability = (props.major, props.minor)
        compute_ver = props.major + props.minor / 10.0
        
        # Determine precision support based on compute capability
        # Ampere (8.0+) and newer: BF16 and TF32
        if compute_ver >= 8.0:
            capabilities.supports_bf16 = True
            capabilities.supports_tf32 = True
            capabilities.supports_fp16 = True
            logger.info(f"GPU detected: {capabilities.device_name} (Ampere+ with BF16/TF32 support)")
        # Turing (7.5): FP16 only
        elif compute_ver >= 7.5:
            capabilities.supports_fp16 = True
            logger.info(f"GPU detected: {capabilities.device_name} (Turing with FP16 support)")
        # Pascal/Volta (7.0): FP16 may be available
        elif compute_ver >= 7.0:
            capabilities.supports_fp16 = True  # Most Pascal+ support FP16
            logger.info(f"GPU detected: {capabilities.device_name} (Pascal/Volta with FP16 support)")
        else:
            logger.info(f"GPU detected: {capabilities.device_name} (Older architecture - FP32 only)")
        
        # Check torch.compile availability (PyTorch 2.0+)
        try:
            if hasattr(torch, 'compile'):
                # Test if compile is actually functional
                capabilities.supports_compile = True
                logger.info("torch.compile is available")
        except:
            capabilities.supports_compile = False
        
        # Get CUDA version
        try:
            capabilities.cuda_version = torch.version.cuda
        except:
            pass
        
        logger.info(f"GPU Memory: {capabilities.total_memory_gb:.2f} GB")
        logger.info(f"Compute Capability: {capabilities.compute_capability}")
        
        return capabilities
    except Exception as e:
        logger.error(f"Error detecting GPU capabilities: {e}")
        # Return capabilities with available=False on error
        capabilities.available = False
        return capabilities


def get_optimal_precision(gpu_caps: GPUCapabilities) -> Tuple[bool, bool, bool]:
    """
    Determine optimal precision settings based on GPU capabilities.
    
    Args:
        gpu_caps: GPU capabilities object
    
    Returns:
        Tuple of (fp16, bf16, tf32) boolean flags
    """
    if not gpu_caps.available:
        return (False, False, False)
    
    # Ampere+ (8.0+): Prefer BF16 for better stability, TF32 for speed
    if gpu_caps.compute_capability and gpu_caps.compute_capability[0] >= 8:
        return (False, True, True)
    # Turing (7.5): Use FP16
    elif gpu_caps.compute_capability and gpu_caps.compute_capability[0] == 7 and gpu_caps.compute_capability[1] >= 5:
        return (True, False, False)
    # Pascal/Volta (7.0): Try FP16 if supported
    elif gpu_caps.compute_capability and gpu_caps.compute_capability[0] == 7:
        return (True, False, False)
    # Older: FP32 only
    else:
        return (False, False, False)


def estimate_model_memory_footprint(model_name: str, max_seq_length: int = 512) -> float:
    """
    Estimate model memory footprint in GB.
    
    Rough estimates based on model architecture and sequence length.
    
    Args:
        model_name: Model name or identifier
        max_seq_length: Maximum sequence length
    
    Returns:
        Estimated memory footprint in GB
    """
    # Base model size estimates (in GB)
    model_base_sizes = {
        'gte-large': 1.2,
        'bge-large': 1.2,
        'gte-base': 0.6,
        'bge-base': 0.6,
        'pubmedbert': 0.4,
        'bert-base': 0.4,
        'bert-large': 0.6,
    }
    
    # Find matching model base size
    model_size = 0.8  # Default estimate
    model_lower = model_name.lower()
    for key, size in model_base_sizes.items():
        if key in model_lower:
            model_size = size
            break
    
    # Add activation memory estimate (rough: ~0.5-1GB for typical batch)
    activation_memory = 0.8
    
    # Sequence length scaling factor (longer sequences = more memory)
    seq_factor = max_seq_length / 512.0
    activation_memory *= seq_factor
    
    total = model_size + activation_memory
    logger.debug(f"Estimated memory footprint for {model_name}: {total:.2f} GB")
    
    return total


def calculate_optimal_batch_size(
    gpu_caps: GPUCapabilities,
    model_name: str,
    max_seq_length: int = 512,
    target_effective_batch: int = 64,
    memory_safety_margin: float = 0.15
) -> Tuple[int, int]:
    """
    Calculate optimal batch size and gradient accumulation steps.
    
    Args:
        gpu_caps: GPU capabilities
        model_name: Model name
        max_seq_length: Maximum sequence length
        target_effective_batch: Target effective batch size
        memory_safety_margin: Safety margin for memory (0.15 = 15% reserved)
    
    Returns:
        Tuple of (per_device_batch_size, gradient_accumulation_steps)
    """
    if not gpu_caps.available or not gpu_caps.total_memory_gb:
        # Fallback for CPU
        return (4, 16)
    
    # Estimate model memory footprint
    model_memory_gb = estimate_model_memory_footprint(model_name, max_seq_length)
    
    # Calculate available memory (reserve safety margin)
    available_memory_gb = gpu_caps.total_memory_gb * (1.0 - memory_safety_margin) - model_memory_gb
    
    if available_memory_gb < 0.5:
        logger.warning(f"Very limited GPU memory available ({available_memory_gb:.2f} GB), using minimal batch size")
        return (1, target_effective_batch)
    
    # Estimate memory per sample (rough approximation)
    # This varies by model and sequence length
    # For embedding models: ~50-150 MB per sample depending on model size and sequence length
    base_memory_per_sample_mb = 80  # MB per sample for typical embedding model
    
    # Scale by sequence length and model size
    seq_factor = max_seq_length / 512.0
    model_factor = 1.0
    if 'large' in model_name.lower():
        model_factor = 1.5
    elif 'base' in model_name.lower():
        model_factor = 0.8
    
    memory_per_sample_mb = base_memory_per_sample_mb * seq_factor * model_factor
    
    # If using mixed precision, reduce memory per sample
    fp16, bf16, _ = get_optimal_precision(gpu_caps)
    if fp16 or bf16:
        memory_per_sample_mb *= 0.6  # Mixed precision reduces memory by ~40%
    
    # Calculate maximum batch size that fits in memory
    available_memory_mb = available_memory_gb * 1024
    max_batch_size = int(available_memory_mb / memory_per_sample_mb)
    
    # Ensure reasonable bounds
    max_batch_size = max(1, min(max_batch_size, 128))  # Cap at 128 for stability
    
    # Calculate gradient accumulation to reach target effective batch
    gradient_accumulation = max(1, (target_effective_batch + max_batch_size - 1) // max_batch_size)
    
    # Adjust batch size if gradient accumulation would be too high
    if gradient_accumulation > 32:
        gradient_accumulation = 32
        max_batch_size = max(1, target_effective_batch // gradient_accumulation)
    
    logger.info(f"Calculated optimal batch size: {max_batch_size}, gradient accumulation: {gradient_accumulation}")
    logger.info(f"Effective batch size: {max_batch_size * gradient_accumulation}")
    logger.info(f"Estimated GPU memory utilization: ~{((model_memory_gb + (max_batch_size * memory_per_sample_mb / 1024)) / gpu_caps.total_memory_gb * 100):.1f}%")
    
    return (max_batch_size, gradient_accumulation)


def adjust_config_for_hardware(config: FineTuningConfig) -> FineTuningConfig:
    """
    Automatically adjust configuration based on available hardware.
    Optimized for single GPU training with maximum utilization.

    Args:
        config: Fine-tuning configuration

    Returns:
        Adjusted configuration optimized for available hardware
    """
    import psutil
    import shutil
    import torch
    
    # Detect GPU capabilities
    gpu_caps = detect_gpu_capabilities()
    
    # Check available disk space (applies to both GPU and CPU)
    disk_usage = shutil.disk_usage(config.output_dir if config.output_dir else '.')
    available_gb = disk_usage.free / (1024**3)
    logger.info(f"Available disk space: {available_gb:.2f} GB")
    
    # Aggressive disk optimization: Only save final model
    if config.training_args.save_strategy != "no":
        logger.info("Applying disk optimization: disabling intermediate checkpoints")
        config.training_args.save_strategy = "no"
        config.training_args.save_only_model = True
        config.training_args.load_best_model_at_end = False
    
    # Warn if disk space is critically low
    if available_gb < 5:
        logger.warning(
            f"Critically low disk space ({available_gb:.2f} GB). "
            f"Fine-tuning requires at least 5 GB for temporary files and final model. "
            f"Consider freeing up space before proceeding."
        )
    
    # GPU Optimization Path
    if gpu_caps.available and config.use_cuda:
        logger.info("=" * 60)
        logger.info("OPTIMIZING FOR SINGLE GPU TRAINING")
        logger.info("=" * 60)
        logger.info(f"GPU: {gpu_caps.device_name}")
        logger.info(f"GPU Memory: {gpu_caps.total_memory_gb:.2f} GB")
        logger.info(f"Compute Capability: {gpu_caps.compute_capability}")
        
        # Set device to CUDA
        config.device = "cuda"
        config.use_cuda = True
        
        # Configure precision based on GPU capabilities
        fp16, bf16, tf32 = get_optimal_precision(gpu_caps)
        config.training_args.fp16 = fp16
        config.training_args.bf16 = bf16
        config.training_args.tf32 = tf32
        
        logger.info(f"Precision settings: FP16={fp16}, BF16={bf16}, TF32={tf32}")
        
        # Calculate optimal batch size and gradient accumulation
        batch_size, grad_accum = calculate_optimal_batch_size(
            gpu_caps=gpu_caps,
            model_name=config.base_model_name,
            max_seq_length=config.max_seq_length,
            target_effective_batch=64  # Target effective batch size
        )
        
        config.training_args.per_device_train_batch_size = batch_size
        config.training_args.per_device_eval_batch_size = min(batch_size, 16)  # Eval can be smaller
        config.training_args.gradient_accumulation_steps = grad_accum
        
        logger.info(f"Batch configuration:")
        logger.info(f"  - Per-device batch size: {batch_size}")
        logger.info(f"  - Gradient accumulation: {grad_accum}")
        logger.info(f"  - Effective batch size: {batch_size * grad_accum}")
        
        # Use fused optimizer for better GPU performance
        config.training_args.optim = "adamw_torch_fused"
        
        # Optimize data loading for GPU
        try:
            import multiprocessing
            cpu_count = multiprocessing.cpu_count()
        except:
            cpu_count = 4  # Fallback
        # Use 4-8 workers for data loading (balance between speed and overhead)
        config.training_args.dataloader_num_workers = min(max(4, cpu_count // 2), 8)
        config.training_args.dataloader_pin_memory = True  # Faster CPU→GPU transfers
        config.training_args.dataloader_prefetch_factor = 2
        
        logger.info(f"Data loading optimization:")
        logger.info(f"  - Num workers: {config.training_args.dataloader_num_workers}")
        logger.info(f"  - Pin memory: {config.training_args.dataloader_pin_memory}")
        logger.info(f"  - Prefetch factor: {config.training_args.dataloader_prefetch_factor}")
        
        # Check RAM for data loading workers
        ram_gb = psutil.virtual_memory().total / (1024**3)
        logger.info(f"Available RAM: {ram_gb:.2f} GB")
        
        if ram_gb < 16:
            # Reduce workers if low RAM
            config.training_args.dataloader_num_workers = min(config.training_args.dataloader_num_workers, 2)
            logger.warning(f"Low RAM detected, reducing data loading workers to {config.training_args.dataloader_num_workers}")
        
        logger.info("=" * 60)
        logger.info("GPU OPTIMIZATION COMPLETE")
        logger.info("=" * 60)
        
    else:
        # CPU Fallback Path
        if config.device == "cuda" or config.use_cuda:
            logger.warning(
                "CUDA was requested but is not available or could not be initialized. "
                "Falling back to CPU training."
            )
        logger.info("=" * 60)
        logger.info("CONFIGURING FOR CPU TRAINING (GPU not available or disabled)")
        logger.info("=" * 60)
        
        # Force CPU configuration
        config.device = "cpu"
        config.use_cuda = False
        
        # Apply CPU-specific optimizations
        config.training_args.per_device_train_batch_size = 4
        config.training_args.per_device_eval_batch_size = 4
        config.training_args.gradient_accumulation_steps = 16
        config.training_args.fp16 = False
        config.training_args.bf16 = False
        config.training_args.tf32 = False
        config.training_args.optim = "adamw_torch"  # Non-fused for CPU
        config.training_args.dataloader_pin_memory = False  # Not needed for CPU
        config.training_args.dataloader_prefetch_factor = 2
        
        # Check RAM and adjust data loading accordingly
        ram_gb = psutil.virtual_memory().total / (1024**3)
        logger.info(f"Available RAM: {ram_gb:.2f} GB")
        
        if ram_gb < 16:
            config.training_args.dataloader_num_workers = 0
            logger.warning("Low RAM: disabled parallel data loading")
        else:
            # Use fewer workers for CPU to avoid overhead
            try:
                import multiprocessing
                cpu_count = multiprocessing.cpu_count()
                config.training_args.dataloader_num_workers = min(2, cpu_count // 4)
            except:
                config.training_args.dataloader_num_workers = 0
        
        logger.info("=" * 60)
        logger.info("CPU CONFIGURATION COMPLETE")
        logger.info("=" * 60)
    
    return config
