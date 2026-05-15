"""
Fine-Tuning API Routes

REST API endpoints for managing embedding model fine-tuning jobs.
Supports job creation, monitoring, evaluation, and model deployment.
"""

import os
import sys
import json
import logging
from typing import Dict, Any, Optional
from pathlib import Path

# Add app/ directory to path to access modules
_current_dir = Path(__file__).parent
_project_root = _current_dir.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
if str(_project_root / 'app') not in sys.path:
    sys.path.insert(0, str(_project_root / 'app'))

from flask import Blueprint, request, jsonify, send_file
from datetime import datetime

# Direct imports from original structure
try:
    from AutoRAG.fine_tuning.embedding_fine_tuner import (
        EmbeddingFineTuner,
        FineTuningConfig,
        FineTuningStatus,
        fine_tune_model,
        compare_models,
        evaluate_fine_tuned_model,
        get_supported_models,
        create_default_config,
    )
except ImportError:
    # If imports fail, set to None to allow graceful degradation
    EmbeddingFineTuner = None
    FineTuningConfig = None
    FineTuningStatus = None
    fine_tune_model = None
    compare_models = None
    evaluate_fine_tuned_model = None
    get_supported_models = None
    create_default_config = None

logger = logging.getLogger(__name__)

# Create Blueprint
fine_tuning_bp = Blueprint('fine_tuning', __name__, url_prefix='/api/fine-tuning')

# Active jobs tracking (in-memory for simplicity, could use Redis in production)
active_jobs = {}


# ==================== Job Management ====================

@fine_tuning_bp.route('/start', methods=['POST'])
def start_fine_tuning():
    """
    Start a new fine-tuning job.

    Request JSON:
    {
        "model_name": "Alibaba-NLP/gte-large-en-v1.5",
        "workflow_id": "abc123",
        "chunking_method": "semantic",  // optional
        "num_epochs": 4,  // optional
        "use_triplets": false,  // optional
        "config": {...}  // optional: full config override
    }

    Response:
    {
        "status": "success",
        "job_id": "abc12345",
        "message": "Fine-tuning started",
        "job": {...}
    }
    """
    try:
        data = request.get_json()

        # Validate required fields
        if 'model_name' not in data:
            return jsonify({
                'status': 'error',
                'message': 'model_name is required'
            }), 400

        if 'workflow_id' not in data:
            return jsonify({
                'status': 'error',
                'message': 'workflow_id is required'
            }), 400

        model_name = data['model_name']
        workflow_id = data['workflow_id']
        chunking_method = data.get('chunking_method')

        # Create configuration
        if 'config' in data:
            config = FineTuningConfig.from_dict(data['config'])
        else:
            config = create_default_config(
                model_name=model_name,
                workflow_id=workflow_id,
                chunking_method=chunking_method
            )

            # Apply optional parameters
            if 'num_epochs' in data:
                config.training_args.num_train_epochs = data['num_epochs']

            if 'use_triplets' in data:
                config.use_triplets = data['use_triplets']

        # Create fine-tuner
        fine_tuner = EmbeddingFineTuner(config)
        job_id = fine_tuner.job_id

        # Run training synchronously to avoid threading
        logger.info(f"Starting fine-tuning job {job_id} synchronously")
        active_jobs[job_id] = fine_tuner
        fine_tuner.start_fine_tuning()
        logger.info(f"Fine-tuning job {job_id} completed")

        # Return job info after completion
        job = fine_tuner.get_job_status()

        return jsonify({
            'status': 'success',
            'job_id': job_id,
            'message': 'Fine-tuning completed',
            'job': job.to_dict() if job else None
        }), 200

    except Exception as e:
        logger.error(f"Error starting fine-tuning: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@fine_tuning_bp.route('/status/<job_id>', methods=['GET'])
def get_job_status(job_id: str):
    """
    Get status of a fine-tuning job.

    Response:
    {
        "status": "success",
        "job": {
            "job_id": "abc12345",
            "status": "training",
            "current_epoch": 2,
            "total_epochs": 4,
            "training_loss": 0.234,
            ...
        }
    }
    """
    try:
        # Check if job is active
        if job_id in active_jobs:
            fine_tuner = active_jobs[job_id]
            job = fine_tuner.get_job_status()
        else:
            # Try loading from file
            job = EmbeddingFineTuner.load_job(job_id)

        if not job:
            return jsonify({
                'status': 'error',
                'message': f'Job {job_id} not found'
            }), 404

        return jsonify({
            'status': 'success',
            'job': job.to_dict()
        }), 200

    except Exception as e:
        logger.error(f"Error getting job status: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@fine_tuning_bp.route('/list', methods=['GET'])
def list_jobs():
    """
    List all fine-tuning jobs.

    Query parameters:
    - status: Filter by status (pending, training, completed, failed)
    - model: Filter by model name
    - limit: Maximum number of jobs to return

    Response:
    {
        "status": "success",
        "jobs": [...],
        "total": 10
    }
    """
    try:
        # Get all jobs
        all_jobs = EmbeddingFineTuner.list_jobs()

        # Apply filters
        status_filter = request.args.get('status')
        model_filter = request.args.get('model')
        limit = request.args.get('limit', type=int)

        filtered_jobs = all_jobs

        if status_filter:
            filtered_jobs = [
                job for job in filtered_jobs
                if job.status.value == status_filter
            ]

        if model_filter:
            filtered_jobs = [
                job for job in filtered_jobs
                if model_filter in job.config.base_model_name
            ]

        if limit:
            filtered_jobs = filtered_jobs[:limit]

        return jsonify({
            'status': 'success',
            'jobs': [job.to_dict() for job in filtered_jobs],
            'total': len(filtered_jobs)
        }), 200

    except Exception as e:
        logger.error(f"Error listing jobs: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@fine_tuning_bp.route('/cancel/<job_id>', methods=['POST'])
def cancel_job(job_id: str):
    """
    Cancel a running fine-tuning job.

    Response:
    {
        "status": "success",
        "message": "Job cancelled"
    }
    """
    try:
        # Check if job is active
        if job_id not in active_jobs:
            return jsonify({
                'status': 'error',
                'message': f'Job {job_id} is not active'
            }), 404

        # Remove from active jobs
        fine_tuner = active_jobs.pop(job_id)

        # Update job status
        if fine_tuner.current_job:
            fine_tuner.current_job.status = FineTuningStatus.CANCELLED
            fine_tuner.current_job.completed_at = datetime.now().isoformat()
            fine_tuner._save_job_state()

        return jsonify({
            'status': 'success',
            'message': f'Job {job_id} cancelled'
        }), 200

    except Exception as e:
        logger.error(f"Error cancelling job: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


# ==================== Model Information ====================

@fine_tuning_bp.route('/models', methods=['GET'])
def list_supported_models():
    """
    List supported embedding models for fine-tuning.

    Response:
    {
        "status": "success",
        "models": [
            {
                "name": "Alibaba-NLP/gte-large-en-v1.5",
                "short_name": "gte-large",
                "embedding_dim": 1024,
                "description": "..."
            }
        ]
    }
    """
    try:
        models = get_supported_models()

        return jsonify({
            'status': 'success',
            'models': models
        }), 200

    except Exception as e:
        logger.error(f"Error listing models: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@fine_tuning_bp.route('/models/fine-tuned', methods=['GET'])
def list_fine_tuned_models():
    """
    List all fine-tuned models.

    Response:
    {
        "status": "success",
        "models": [
            {
                "path": "./fine_tuned_models/gte_large_20251012/best_model",
                "base_model": "Alibaba-NLP/gte-large-en-v1.5",
                "workflow_id": "abc123",
                "created_at": "2025-10-12T10:30:00",
                "metrics": {...}
            }
        ]
    }
    """
    try:
        models_dir = Path("./fine_tuned_models")

        if not models_dir.exists():
            return jsonify({
                'status': 'success',
                'models': []
            }), 200

        fine_tuned_models = []

        # Scan for fine-tuned models
        for model_dir in models_dir.iterdir():
            if not model_dir.is_dir():
                continue

            best_model_path = model_dir / "best_model"
            config_path = model_dir / "config.json"
            metrics_path = model_dir / "training_metrics.json"

            if not best_model_path.exists():
                continue

            model_info = {
                'path': str(best_model_path),
                'model_dir': str(model_dir),
                'name': model_dir.name
            }

            # Load config
            if config_path.exists():
                with open(config_path) as f:
                    config = json.load(f)
                    model_info['base_model'] = config.get('base_model_name')
                    model_info['workflow_id'] = config.get('workflow_id')

            # Load metrics
            if metrics_path.exists():
                with open(metrics_path) as f:
                    metrics = json.load(f)
                    model_info['metrics'] = metrics
                    model_info['created_at'] = metrics.get('training_completed_at')

            fine_tuned_models.append(model_info)

        # Sort by creation time (most recent first)
        fine_tuned_models.sort(
            key=lambda x: x.get('created_at', ''),
            reverse=True
        )

        return jsonify({
            'status': 'success',
            'models': fine_tuned_models,
            'total': len(fine_tuned_models)
        }), 200

    except Exception as e:
        logger.error(f"Error listing fine-tuned models: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


# ==================== Evaluation ====================

@fine_tuning_bp.route('/evaluate/<job_id>', methods=['POST'])
def evaluate_model(job_id: str):
    """
    Evaluate a fine-tuned model.

    Request JSON:
    {
        "validation_data_path": "path/to/validation.json",  // optional, will use job's validation data
        "compare_with_base": true  // optional, compare with base model
    }

    Response:
    {
        "status": "success",
        "evaluation": {
            "768": {"ndcg_at_10": 0.8846, ...},
            "512": {"ndcg_at_10": 0.8808, ...}
        }
    }
    """
    try:
        data = request.get_json() or {}

        # Load job
        job = EmbeddingFineTuner.load_job(job_id)
        if not job:
            return jsonify({
                'status': 'error',
                'message': f'Job {job_id} not found'
            }), 404

        if not job.best_model_path:
            return jsonify({
                'status': 'error',
                'message': 'Job has no best model saved'
            }), 400

        # Get validation data path
        validation_path = data.get('validation_data_path')
        if not validation_path:
            validation_path = job.config.validation_data_path

        if not validation_path:
            return jsonify({
                'status': 'error',
                'message': 'No validation data available'
            }), 400

        # Evaluate
        results = evaluate_fine_tuned_model(
            model_path=job.best_model_path,
            validation_data_path=validation_path,
            matryoshka_dimensions=job.config.matryoshka_config.dimensions
        )

        # Convert to serializable format
        evaluation_results = {
            str(dim): metrics.to_dict()
            for dim, metrics in results.items()
        }

        # Compare with base model if requested
        comparison = None
        if data.get('compare_with_base', False):
            try:
                comparison_results = compare_models(
                    base_model_path=job.config.base_model_name,
                    finetuned_model_path=job.best_model_path,
                    validation_data_path=validation_path,
                    matryoshka_dimensions=job.config.matryoshka_config.dimensions,
                    improvement_threshold=job.config.min_improvement_threshold
                )
                comparison = comparison_results.to_dict()
            except Exception as e:
                logger.warning(f"Could not compare with base model: {e}")

        return jsonify({
            'status': 'success',
            'evaluation': evaluation_results,
            'comparison': comparison
        }), 200

    except Exception as e:
        logger.error(f"Error evaluating model: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@fine_tuning_bp.route('/compare', methods=['POST'])
def compare_models_endpoint():
    """
    Compare two models (base vs fine-tuned).

    Request JSON:
    {
        "base_model_path": "Alibaba-NLP/gte-large-en-v1.5",
        "finetuned_model_path": "./fine_tuned_models/.../best_model",
        "validation_data_path": "path/to/validation.json",
        "improvement_threshold": 0.05  // optional
    }

    Response:
    {
        "status": "success",
        "comparison": {
            "base_metrics": {...},
            "finetuned_metrics": {...},
            "improvements": {...},
            "overall_improvement": 0.15,
            "meets_threshold": true
        }
    }
    """
    try:
        data = request.get_json()

        # Validate required fields
        required = ['base_model_path', 'finetuned_model_path', 'validation_data_path']
        for field in required:
            if field not in data:
                return jsonify({
                    'status': 'error',
                    'message': f'{field} is required'
                }), 400

        # Run comparison
        results = compare_models(
            base_model_path=data['base_model_path'],
            finetuned_model_path=data['finetuned_model_path'],
            validation_data_path=data['validation_data_path'],
            improvement_threshold=data.get('improvement_threshold', 0.05)
        )

        return jsonify({
            'status': 'success',
            'comparison': results.to_dict()
        }), 200

    except Exception as e:
        logger.error(f"Error comparing models: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


# ==================== Model Deployment ====================

@fine_tuning_bp.route('/deploy/<job_id>', methods=['POST'])
def deploy_model(job_id: str):
    """
    Deploy a fine-tuned model for use in evaluation workflows.

    This registers the fine-tuned model so it can be used in the
    model comparison workflow alongside base models.

    Request JSON:
    {
        "model_alias": "gte-large-finetuned"  // optional, default: base_model_name + "-ft"
    }

    Response:
    {
        "status": "success",
        "message": "Model deployed",
        "deployment": {
            "model_alias": "gte-large-finetuned",
            "model_path": "...",
            "registered": true
        }
    }
    """
    try:
        data = request.get_json() or {}

        # Load job
        job = EmbeddingFineTuner.load_job(job_id)
        if not job:
            return jsonify({
                'status': 'error',
                'message': f'Job {job_id} not found'
            }), 404

        if not job.best_model_path:
            return jsonify({
                'status': 'error',
                'message': 'Job has no best model saved'
            }), 400

        # Generate model alias
        model_alias = data.get('model_alias')
        if not model_alias:
            base_name = job.config.base_model_name.split('/')[-1]
            model_alias = f"{base_name}-ft"

        # Create deployment registry file
        registry_path = Path("./fine_tuned_models/deployment_registry.json")
        registry_path.parent.mkdir(parents=True, exist_ok=True)

        # Load existing registry
        if registry_path.exists():
            with open(registry_path) as f:
                registry = json.load(f)
        else:
            registry = {}

        # Add deployment
        registry[model_alias] = {
            'job_id': job_id,
            'model_path': job.best_model_path,
            'base_model': job.config.base_model_name,
            'workflow_id': job.config.workflow_id,
            'chunking_method': job.config.chunking_method,
            'deployed_at': datetime.now().isoformat()
        }

        # Save registry
        with open(registry_path, 'w') as f:
            json.dump(registry, f, indent=2)

        return jsonify({
            'status': 'success',
            'message': f'Model deployed as {model_alias}',
            'deployment': registry[model_alias]
        }), 200

    except Exception as e:
        logger.error(f"Error deploying model: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@fine_tuning_bp.route('/deployments', methods=['GET'])
def list_deployments():
    """
    List all deployed fine-tuned models.

    Response:
    {
        "status": "success",
        "deployments": {
            "gte-large-finetuned": {
                "job_id": "abc123",
                "model_path": "...",
                ...
            }
        }
    }
    """
    try:
        registry_path = Path("./fine_tuned_models/deployment_registry.json")

        if not registry_path.exists():
            return jsonify({
                'status': 'success',
                'deployments': {}
            }), 200

        with open(registry_path) as f:
            registry = json.load(f)

        return jsonify({
            'status': 'success',
            'deployments': registry
        }), 200

    except Exception as e:
        logger.error(f"Error listing deployments: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


# ==================== Downloads ====================

@fine_tuning_bp.route('/download/<job_id>/model', methods=['GET'])
def download_model(job_id: str):
    """
    Download fine-tuned model files as a zip archive.

    Response: Binary file download
    """
    try:
        # Load job
        job = EmbeddingFineTuner.load_job(job_id)
        if not job:
            return jsonify({
                'status': 'error',
                'message': f'Job {job_id} not found'
            }), 404

        if not job.best_model_path:
            return jsonify({
                'status': 'error',
                'message': 'Job has no best model saved'
            }), 400

        # Create zip archive
        import zipfile
        import tempfile

        model_dir = Path(job.best_model_path)
        temp_zip = tempfile.NamedTemporaryFile(delete=False, suffix='.zip')

        with zipfile.ZipFile(temp_zip.name, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for file_path in model_dir.rglob('*'):
                if file_path.is_file():
                    arcname = file_path.relative_to(model_dir.parent)
                    zipf.write(file_path, arcname)

        return send_file(
            temp_zip.name,
            mimetype='application/zip',
            as_attachment=True,
            download_name=f'{job_id}_model.zip'
        )

    except Exception as e:
        logger.error(f"Error downloading model: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@fine_tuning_bp.route('/download/<job_id>/results', methods=['GET'])
def download_results(job_id: str):
    """
    Download training results (config, metrics, etc.) as JSON.

    Response: JSON file download
    """
    try:
        # Load job
        job = EmbeddingFineTuner.load_job(job_id)
        if not job:
            return jsonify({
                'status': 'error',
                'message': f'Job {job_id} not found'
            }), 404

        # Compile results
        results = {
            'job': job.to_dict(),
            'config': job.config.to_dict() if job.config else None,
        }

        # Add training metrics if available
        if job.output_dir:
            metrics_path = Path(job.output_dir) / "training_metrics.json"
            if metrics_path.exists():
                with open(metrics_path) as f:
                    results['training_metrics'] = json.load(f)

        return jsonify(results), 200

    except Exception as e:
        logger.error(f"Error downloading results: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500
