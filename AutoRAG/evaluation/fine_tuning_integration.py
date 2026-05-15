"""
Fine-Tuning Integration for Evaluation Workflow

Integrates embedding model fine-tuning into the evaluation workflow.
Fine-tunes models using training split before evaluation with test split.

Workflow:
1. Document upload/processing → chunks → embeddings
2. Generate synthetic dataset (train/test splits)
3. **Fine-tune embedding models using training split** ← THIS MODULE
4. Run evaluation using fine-tuned models on test split
5. Generate visualizations (heatmaps, correlation plots)
"""

import logging
import os
import json
import shutil
from typing import Dict, List, Any, Optional
from pathlib import Path
from datetime import datetime
from AutoRAG.utils.workflow_paths import get_workflow_dirs

# Import fine-tuning modules
from AutoRAG.fine_tuning import (
    EmbeddingFineTuner,
    FineTuningConfig,
    FineTuningStatus,
    FineTuningJob,
    TrainingDataProcessor,
    FineTuningEvaluator
)

logger = logging.getLogger(__name__)


class EvaluationFineTuningIntegration:
    """
    Handles fine-tuning of embedding models before evaluation.

    This class manages the complete fine-tuning workflow for evaluation:
    1. Check if fine-tuning is needed/requested
    2. Fine-tune all selected embedding models
    3. Track fine-tuning jobs and results
    4. Provide fine-tuned model paths for evaluation
    """

    def __init__(self, workflow_id: str, output_dir: str = "./fine_tuned_models"):
        """
        Initialize fine-tuning integration.

        Args:
            workflow_id: Workflow identifier
            output_dir: Output directory for fine-tuned models
        """
        self.workflow_id = workflow_id
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Track fine-tuning jobs
        self.fine_tuning_jobs = {}
        self.fine_tuned_models = {}

    def should_fine_tune(
        self,
        embedding_models: List[str],
        enable_fine_tuning: bool = True,
        use_existing_if_available: bool = True
    ) -> Dict[str, bool]:
        """
        Determine which models should be fine-tuned.

        Args:
            embedding_models: List of embedding model names
            enable_fine_tuning: Whether fine-tuning is enabled
            use_existing_if_available: Use existing fine-tuned models if available

        Returns:
            Dictionary mapping model name to whether it should be fine-tuned
        """
        decisions = {}

        if not enable_fine_tuning:
            return {model: False for model in embedding_models}

        for model_name in embedding_models:
            # Check if fine-tuned model already exists
            if use_existing_if_available:
                existing_model = self._find_existing_fine_tuned_model(model_name)
                if existing_model:
                    logger.info(f"Found existing fine-tuned model for {model_name}: {existing_model}")
                    self.fine_tuned_models[model_name] = existing_model
                    decisions[model_name] = False
                    continue

            # Model needs fine-tuning
            decisions[model_name] = True

        return decisions

    def _find_existing_fine_tuned_model(self, model_name: str) -> Optional[str]:
        """
        Find existing fine-tuned model for this workflow and base model.

        Args:
            model_name: Base model name

        Returns:
            Path to fine-tuned model if found, None otherwise
        """
        try:
            # Check deployment registry
            registry_path = Path("./fine_tuned_models/deployment_registry.json")
            if registry_path.exists():
                with open(registry_path) as f:
                    registry = json.load(f)

                # Look for deployed model matching this workflow and base model
                for alias, deployment in registry.items():
                    if (deployment.get('workflow_id') == self.workflow_id and
                        deployment.get('base_model') == model_name):
                        model_path = deployment.get('model_path')
                        if model_path and Path(model_path).exists():
                            return model_path

            # Check fine_tuned_models directory for models from this workflow
            for model_dir in self.output_dir.iterdir():
                if not model_dir.is_dir():
                    continue

                config_path = model_dir / "config.json"
                if not config_path.exists():
                    continue

                with open(config_path) as f:
                    config = json.load(f)

                if (config.get('workflow_id') == self.workflow_id and
                    config.get('base_model_name') == model_name):
                    best_model_path = model_dir / "best_model"
                    if best_model_path.exists():
                        return str(best_model_path)

            return None

        except Exception as e:
            logger.error(f"Error finding existing fine-tuned model: {e}")
            return None

    def _is_mps_memory_error(self, error: Exception) -> bool:
        """
        Check if error is an MPS out-of-memory error.
        
        Args:
            error: Exception to check
            
        Returns:
            True if MPS memory error, False otherwise
        """
        error_str = str(error).lower()
        mps_error_indicators = [
            "mps backend out of memory",
            "mps out of memory",
            "mps oom",
            "memory allocation failed on mps",
            "private pool fragmentation"
        ]
        return any(indicator in error_str for indicator in mps_error_indicators)

    def _cleanup_unfinished_fine_tuning(self) -> None:
        """
        Clean up unfinished fine-tuning files for this workflow.
        
        Removes:
        - Job files with status != COMPLETED for this workflow_id
        - Incomplete model directories (missing best_model/) for this workflow_id
        - Registry entries pointing to non-existent or incomplete models
        """
        logger.info(f"Cleaning up unfinished fine-tuning files for workflow {self.workflow_id}")
        
        # Track what was cleaned up
        jobs_removed = 0
        directories_removed = 0
        registry_entries_removed = 0
        
        # 1. Clean up unfinished job files
        try:
            jobs_dir = Path("./fine_tuning_jobs")
            if jobs_dir.exists():
                for job_file in jobs_dir.glob("*.json"):
                    try:
                        with open(job_file, 'r') as f:
                            job_data = json.load(f)
                        
                        # Check if job belongs to this workflow
                        config_data = job_data.get('config', {})
                        job_workflow_id = config_data.get('workflow_id')
                        
                        if job_workflow_id == self.workflow_id:
                            # Check if job is unfinished
                            job_status = job_data.get('status')
                            if job_status != FineTuningStatus.COMPLETED.value:
                                job_file.unlink()
                                jobs_removed += 1
                                logger.info(f"Removed unfinished job file: {job_file.name} (status: {job_status})")
                    except Exception as e:
                        logger.warning(f"Error processing job file {job_file}: {e}")
                        continue
        except Exception as e:
            logger.warning(f"Error cleaning up job files: {e}")
        
        # 2. Clean up incomplete model directories
        try:
            if self.output_dir.exists():
                for model_dir in self.output_dir.iterdir():
                    if not model_dir.is_dir():
                        continue
                    
                    try:
                        config_path = model_dir / "config.json"
                        if not config_path.exists():
                            continue
                        
                        with open(config_path, 'r') as f:
                            config = json.load(f)
                        
                        # Check if directory belongs to this workflow
                        dir_workflow_id = config.get('workflow_id')
                        if dir_workflow_id == self.workflow_id:
                            # Check if model is incomplete (missing best_model/)
                            best_model_path = model_dir / "best_model"
                            if not best_model_path.exists():
                                shutil.rmtree(model_dir)
                                directories_removed += 1
                                logger.info(f"Removed incomplete model directory: {model_dir.name}")
                    except Exception as e:
                        logger.warning(f"Error processing model directory {model_dir}: {e}")
                        continue
        except Exception as e:
            logger.warning(f"Error cleaning up model directories: {e}")
        
        # 3. Clean up deployment registry
        try:
            registry_path = Path("./fine_tuned_models/deployment_registry.json")
            if registry_path.exists():
                with open(registry_path, 'r') as f:
                    registry = json.load(f)
                
                registry_updated = False
                entries_to_remove = []
                
                for alias, deployment in registry.items():
                    if deployment.get('workflow_id') == self.workflow_id:
                        model_path = deployment.get('model_path')
                        # Remove if path doesn't exist or points to incomplete model
                        if model_path:
                            model_path_obj = Path(model_path)
                            # Check if it's a directory path to best_model
                            if not model_path_obj.exists():
                                entries_to_remove.append(alias)
                                registry_updated = True
                            elif model_path_obj.is_dir():
                                # If it's a directory, verify it contains model files
                                if not any(model_path_obj.glob("*.bin")) and not any(model_path_obj.glob("*.safetensors")):
                                    entries_to_remove.append(alias)
                                    registry_updated = True
                        else:
                            entries_to_remove.append(alias)
                            registry_updated = True
                
                if registry_updated:
                    for alias in entries_to_remove:
                        del registry[alias]
                        registry_entries_removed += 1
                        logger.info(f"Removed registry entry: {alias}")
                    
                    with open(registry_path, 'w') as f:
                        json.dump(registry, f, indent=2)
        except Exception as e:
            logger.warning(f"Error cleaning up deployment registry: {e}")
        
        logger.info(
            f"Cleanup completed for workflow {self.workflow_id}: "
            f"{jobs_removed} job files, {directories_removed} directories, "
            f"{registry_entries_removed} registry entries removed"
        )

    def _create_fine_tuning_config(
        self,
        model_name: str,
        workflow_id: str,
        chunking_method: Optional[str] = None,
        num_epochs: int = 4
    ) -> FineTuningConfig:
        """
        Create fine-tuning configuration for a model.

        Args:
            model_name: Name of the embedding model to fine-tune
            workflow_id: Workflow identifier
            chunking_method: Chunking method used
            num_epochs: Number of training epochs

        Returns:
            FineTuningConfig object
        """
        # Determine training and validation data paths with multiple fallbacks
        synthetic_dir = get_workflow_dirs(workflow_id, create=False)["synthetic_dir"]

        # Try new naming convention first (with chunking method suffix)
        training_data_path = None
        validation_data_path = None

        # Pattern 1: training-set_{workflow_id}_semantic.json (new format with chunking method)
        new_train_semantic = synthetic_dir / f"training-set_{workflow_id}_semantic.json"
        new_eval_semantic = synthetic_dir / f"evaluation-set_{workflow_id}_semantic.json"

        # Pattern 2: training-set_{workflow_id}.json (new format without chunking method)
        new_train = synthetic_dir / f"training-set_{workflow_id}.json"
        new_eval = synthetic_dir / f"evaluation-set_{workflow_id}.json"

        # Pattern 3: {workflow_id}_train.json (legacy format)
        legacy_train = synthetic_dir / f"{workflow_id}_train.json"
        legacy_test = synthetic_dir / f"{workflow_id}_test.json"

        # Check patterns in order of preference
        if new_train_semantic.exists() and new_eval_semantic.exists():
            training_data_path = str(new_train_semantic)
            validation_data_path = str(new_eval_semantic)
            logger.info(f"Using new format with chunking method: {training_data_path}")
        elif new_train.exists() and new_eval.exists():
            training_data_path = str(new_train)
            validation_data_path = str(new_eval)
            logger.info(f"Using new format: {training_data_path}")
        elif legacy_train.exists() and legacy_test.exists():
            training_data_path = str(legacy_train)
            validation_data_path = str(legacy_test)
            logger.info(f"Using legacy format: {training_data_path}")
        else:
            # Fallback to expected paths (will fail later if files don't exist)
            training_data_path = str(new_train_semantic)
            validation_data_path = str(new_eval_semantic)
            logger.warning(f"Training data not found. Expected one of:")
            logger.warning(f"  - {new_train_semantic}")
            logger.warning(f"  - {new_train}")
            logger.warning(f"  - {legacy_train}")

        # Create output directory for this specific fine-tuning job
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"{workflow_id}_{model_name.replace('/', '_')}_{timestamp}"

        # Use CUDA by default (target: remote VM with NVIDIA GPU); allow override via env
        use_cuda_env = os.environ.get("FINE_TUNING_USE_GPU", "true").lower() == "true"
        if use_cuda_env:
            device = "auto"
            use_cuda = True
            logger.info(f"Using device: auto (CUDA if available) for {model_name}")
        else:
            device = "cpu"
            use_cuda = False
            logger.info(f"Using CPU for {model_name} (FINE_TUNING_USE_GPU=false)")

        # Create config with base output_dir and explicit run_name
        # This ensures get_output_dir() creates the correct path structure
        config = FineTuningConfig(
            base_model_name=model_name,
            workflow_id=workflow_id,
            training_data_path=training_data_path,
            validation_data_path=validation_data_path,
            output_dir=str(self.output_dir),  # Base directory only
            run_name=run_name,  # Explicit run_name to match expected format
            chunking_method=chunking_method or "semantic",
            device=device,  # Add device parameter
            use_cuda=use_cuda  # Add use_cuda parameter
        )

        # Update training arguments with custom epochs
        config.training_args.num_train_epochs = num_epochs

        return config

    def fine_tune_models(
        self,
        embedding_models: List[str],
        chunking_method: Optional[str] = None,
        num_epochs: int = 4,
    ) -> Dict[str, Any]:
        """
        Fine-tune embedding models using training dataset.

        Args:
            embedding_models: List of embedding model names to fine-tune
            chunking_method: Chunking method used for dataset
            num_epochs: Number of training epochs

        Returns:
            Dictionary with fine-tuning results and model paths
        
        Raises:
            RuntimeError: If MPS out-of-memory error occurs, interrupts evaluation immediately
        """
        # Clean up unfinished fine-tuning files before starting
        self._cleanup_unfinished_fine_tuning()
        
        logger.info(f"Starting fine-tuning for {len(embedding_models)} models")

        results = {
            'status': 'started',
            'workflow_id': self.workflow_id,
            'models_fine_tuned': [],
            'models_failed': [],
            'fine_tuned_model_paths': {},
            'jobs': {}
        }

        # When using CPU for fine-tuning, disable MPS so PyTorch does not use it
        use_cuda_for_ft = os.environ.get("FINE_TUNING_USE_GPU", "true").lower() == "true"
        if not use_cuda_for_ft:
            os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
            os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'
            logger.info("Environment configured for CPU-only training (MPS disabled)")
        else:
            logger.info("Fine-tuning will use CUDA when available")
        
        # Initial memory cleanup before starting fine-tuning
        logger.info("Performing initial memory cleanup before fine-tuning...")
        try:
            import gc
            import torch
            gc.collect()
            if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                torch.mps.empty_cache()
                logger.info("Initial MPS cache cleared")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                logger.info("Initial CUDA cache cleared")
        except Exception as e:
            logger.warning(f"Initial memory cleanup failed: {e}")

        for model_idx, model_name in enumerate(embedding_models):
            try:
                logger.info(f"Fine-tuning model {model_idx + 1}/{len(embedding_models)}: {model_name}")

                # Create fine-tuning configuration
                config = self._create_fine_tuning_config(
                    model_name=model_name,
                    workflow_id=self.workflow_id,
                    chunking_method=chunking_method,
                    num_epochs=num_epochs
                )

                # Initialize fine-tuner
                fine_tuner = EmbeddingFineTuner(config)

                # Start fine-tuning
                job = fine_tuner.start_fine_tuning()
                
                # Memory cleanup between models
                try:
                    import torch
                    import gc
                    
                    logger.info(f"Performing memory cleanup after model {model_idx + 1}/{len(embedding_models)}...")
                    
                    # Release fine-tuner references
                    if 'fine_tuner' in locals():
                        if hasattr(fine_tuner, 'trainer'):
                            fine_tuner.trainer = None
                        if hasattr(fine_tuner, 'model'):
                            fine_tuner.model = None
                        del fine_tuner
                    
                    # Garbage collection
                    collected = gc.collect()
                    logger.info(f"Garbage collection: {collected} objects collected")
                    gc.collect()  # Second pass
                    
                    # Clear device caches (helps even on CPU to clear any leaked memory)
                    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                        logger.info("MPS cache cleared")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        logger.info("CUDA cache cleared")
                    
                    logger.info("Memory cleanup completed")
                    
                except Exception as mem_error:
                    logger.warning(f"Memory cleanup error: {mem_error}")

                # Check if fine-tuning succeeded
                if job.status == FineTuningStatus.COMPLETED and job.best_model_path:
                    logger.info(f"Successfully fine-tuned {model_name}")

                    self.fine_tuning_jobs[model_name] = job
                    self.fine_tuned_models[model_name] = job.best_model_path

                    results['models_fine_tuned'].append(model_name)
                    results['fine_tuned_model_paths'][model_name] = job.best_model_path
                    results['jobs'][model_name] = {
                        'job_id': job.job_id,
                        'status': job.status.value,
                        'training_loss': job.training_loss,
                        'best_model_path': job.best_model_path
                    }
                else:
                    logger.error(f"Fine-tuning failed for {model_name}: {job.error_message}")
                    results['models_failed'].append({
                        'model': model_name,
                        'error': job.error_message or 'Unknown error'
                    })

            except Exception as e:
                logger.error(f"Error fine-tuning {model_name}: {e}")
                
                # Check if this is an MPS memory error - if so, interrupt immediately
                if self._is_mps_memory_error(e):
                    logger.critical(f"MPS OUT OF MEMORY ERROR detected for {model_name}")
                    logger.critical("Interrupting fine-tuning evaluation to prevent system instability")
                    logger.critical("Suggestions:")
                    logger.critical("  1. Fine-tune one model at a time")
                    logger.critical("  2. Use CPU for large models (already implemented for GTE/BGE)")
                    logger.critical("  3. Reduce batch size further in fine_tuning_config.py")
                    logger.critical("  4. Close other applications to free memory")
                    
                    # Re-raise the error to interrupt the entire fine-tuning process
                    raise RuntimeError(
                        f"MPS out-of-memory error during fine-tuning of {model_name}. "
                        f"Fine-tuning evaluation interrupted. Original error: {str(e)}"
                    ) from e
                
                # For non-MPS errors, continue with current behavior
                results['models_failed'].append({
                    'model': model_name,
                    'error': str(e)
                })

        # Update overall status
        if len(results['models_fine_tuned']) == len(embedding_models):
            results['status'] = 'completed'
        elif len(results['models_fine_tuned']) > 0:
            results['status'] = 'partial'
        else:
            results['status'] = 'failed'

        logger.info(f"Fine-tuning completed: {len(results['models_fine_tuned'])}/{len(embedding_models)} succeeded")

        # Save deployment registry for evaluation workflow
        if len(results['models_fine_tuned']) > 0:
            self._save_deployment_registry(results['fine_tuned_model_paths'])

        return results

    def _save_deployment_registry(self, fine_tuned_model_paths: Dict[str, str]) -> None:
        """
        Save deployment registry mapping base models to fine-tuned model paths.

        This registry is used by the evaluation workflow to automatically discover
        and load fine-tuned models for a workflow.

        Args:
            fine_tuned_model_paths: Dictionary mapping base model names to fine-tuned paths
        """
        try:
            registry_dir = Path("./fine_tuned_models")
            registry_dir.mkdir(parents=True, exist_ok=True)
            registry_path = registry_dir / "deployment_registry.json"

            # Load existing registry or create new one
            registry = {}
            if registry_path.exists():
                try:
                    with open(registry_path, 'r') as f:
                        registry = json.load(f)
                except json.JSONDecodeError:
                    logger.warning("Existing registry file is corrupted, creating new one")
                    registry = {}

            # Add or update entries for this workflow
            for base_model, model_path in fine_tuned_model_paths.items():
                # Create a unique key for this workflow + model
                registry_key = f"{self.workflow_id}_{base_model}"

                registry[registry_key] = {
                    'workflow_id': self.workflow_id,
                    'base_model': base_model,
                    'model_path': str(model_path),
                    'registered_at': datetime.now().isoformat()
                }

            # Save updated registry
            with open(registry_path, 'w') as f:
                json.dump(registry, f, indent=2)

            logger.info(f"Deployment registry updated: {len(fine_tuned_model_paths)} models registered for workflow {self.workflow_id}")
            logger.info(f"Registry saved to: {registry_path}")

        except Exception as e:
            logger.error(f"Error saving deployment registry: {e}")

    def get_model_for_evaluation(self, base_model_name: str) -> str:
        """
        Get model path for evaluation (fine-tuned if available, base otherwise).

        Args:
            base_model_name: Base model name

        Returns:
            Model path or name to use for evaluation
        """
        # Return fine-tuned model if available
        if base_model_name in self.fine_tuned_models:
            logger.info(f"Using fine-tuned model for {base_model_name}")
            return self.fine_tuned_models[base_model_name]

        # Fall back to base model
        logger.info(f"Using base model for {base_model_name} (no fine-tuned version)")
        return base_model_name

    def get_fine_tuning_summary(self) -> Dict[str, Any]:
        """
        Get summary of fine-tuning results.

        Returns:
            Dictionary with summary information
        """
        summary = {
            'workflow_id': self.workflow_id,
            'total_models': len(self.fine_tuning_jobs),
            'fine_tuned_models': list(self.fine_tuned_models.keys()),
            'jobs': {}
        }

        for model_name, job in self.fine_tuning_jobs.items():
            summary['jobs'][model_name] = {
                'job_id': job.job_id,
                'status': job.status.value,
                'training_loss': job.training_loss,
                'model_path': self.fine_tuned_models.get(model_name),
                'created_at': job.created_at,
                'completed_at': job.completed_at
            }

        return summary

    def save_fine_tuning_metadata(self, output_path: Path) -> None:
        """
        Save fine-tuning metadata for this evaluation workflow.

        Args:
            output_path: Path to save metadata
        """
        try:
            metadata = {
                'workflow_id': self.workflow_id,
                'fine_tuning_summary': self.get_fine_tuning_summary(),
                'fine_tuned_model_paths': self.fine_tuned_models,
                'saved_at': datetime.now().isoformat()
            }

            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w') as f:
                json.dump(metadata, f, indent=2)

            logger.info(f"Fine-tuning metadata saved to {output_path}")

        except Exception as e:
            logger.error(f"Error saving fine-tuning metadata: {e}")


def integrate_fine_tuning_into_evaluation(
    workflow_id: str,
    embedding_models: List[str],
    chunking_method: Optional[str] = None,
    enable_fine_tuning: bool = True,
    num_epochs: int = 4,
    use_existing: bool = True,
) -> Dict[str, Any]:
    """
    Main entry point for fine-tuning integration in evaluation workflow.

    This function should be called BEFORE running the actual evaluation.
    It fine-tunes the embedding models and returns updated model paths.

    Args:
        workflow_id: Workflow identifier
        embedding_models: List of base embedding model names
        chunking_method: Chunking method used
        enable_fine_tuning: Whether to enable fine-tuning
        num_epochs: Number of training epochs
        use_existing: Use existing fine-tuned models if available

    Returns:
        Dictionary with:
        - model_mapping: Dict mapping base model names to evaluation model paths
        - fine_tuning_results: Results from fine-tuning process
        - summary: Summary of fine-tuning

    Example:
        ```python
        # Before evaluation
        ft_results = integrate_fine_tuning_into_evaluation(
            workflow_id="abc123",
            embedding_models=[
                "Alibaba-NLP/gte-large-en-v1.5",
                "BAAI/bge-large-en-v1.5"
            ],
            enable_fine_tuning=True
        )

        # Use fine-tuned models in evaluation
        model_paths = ft_results['model_mapping']
        # model_paths = {
        #     "Alibaba-NLP/gte-large-en-v1.5": "./fine_tuned_models/.../best_model",
        #     "BAAI/bge-large-en-v1.5": "BAAI/bge-large-en-v1.5"  # no fine-tuning
        # }
        ```
    """
    logger.info(f"Integrating fine-tuning into evaluation for workflow {workflow_id}")

    # Initialize integration
    integration = EvaluationFineTuningIntegration(workflow_id)
    
    # Clean up unfinished fine-tuning files before starting
    integration._cleanup_unfinished_fine_tuning()

    # Determine which models need fine-tuning
    fine_tune_decisions = integration.should_fine_tune(
        embedding_models=embedding_models,
        enable_fine_tuning=enable_fine_tuning,
        use_existing_if_available=use_existing
    )

    models_to_fine_tune = [
        model for model, should_ft in fine_tune_decisions.items()
        if should_ft
    ]

    # Fine-tune models if needed
    fine_tuning_results = {}
    if models_to_fine_tune:
        logger.info(f"Fine-tuning {len(models_to_fine_tune)} models: {models_to_fine_tune}")

        fine_tuning_results = integration.fine_tune_models(
            embedding_models=models_to_fine_tune,
            chunking_method=chunking_method,
            num_epochs=num_epochs,
        )
    else:
        logger.info("No models require fine-tuning (using existing or disabled)")
        fine_tuning_results = {
            'status': 'skipped',
            'message': 'No models required fine-tuning'
        }

    # Build model mapping for evaluation
    model_mapping = {}
    for base_model in embedding_models:
        model_mapping[base_model] = integration.get_model_for_evaluation(base_model)

    # Get summary
    summary = integration.get_fine_tuning_summary()

    return {
        'model_mapping': model_mapping,
        'fine_tuning_results': fine_tuning_results,
        'summary': summary,
        'integration': integration  # Return integration object for metadata saving
    }
