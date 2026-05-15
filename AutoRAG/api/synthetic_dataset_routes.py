"""
API routes for synthetic dataset generation and management.
"""

import os
import sys
import json
import logging
from pathlib import Path

# Add app/ directory to path to access modules
_current_dir = Path(__file__).parent
_project_root = _current_dir.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
if str(_project_root / 'app') not in sys.path:
    sys.path.insert(0, str(_project_root / 'app'))

from flask import Blueprint, request, jsonify, send_file
from werkzeug.exceptions import BadRequest

try:
    # Try app/ structure first
    from app.shared.utils.workflow_paths import (
        get_root,
        get_workflow_dirs,
        list_workflows,
    )
    # synthetic_dataset_generator is in backend/ directory
    backend_path = _project_root / 'backend'
    if str(backend_path) not in sys.path:
        sys.path.insert(0, str(backend_path))
    from synthetic_dataset_generator import generate_synthetic_dataset_from_chunks
except ImportError:
    # Fallback to root-level modules
    try:
        from utils.workflow_paths import (
            get_root,
            get_workflow_dirs,
            list_workflows,
        )
        backend_path = _project_root / 'backend'
        if str(backend_path) not in sys.path:
            sys.path.insert(0, str(backend_path))
        from synthetic_dataset_generator import generate_synthetic_dataset_from_chunks
    except ImportError:
        # Last fallback - try AutoRAG prefix
        from AutoRAG.utils.workflow_paths import (
            get_root,
            get_workflow_dirs,
            list_workflows,
        )
        backend_path = _project_root / 'backend'
        if str(backend_path) not in sys.path:
            sys.path.insert(0, str(backend_path))
        from synthetic_dataset_generator import generate_synthetic_dataset_from_chunks

logger = logging.getLogger(__name__)

# Create blueprint
synthetic_dataset_bp = Blueprint('synthetic_dataset', __name__)

# Base paths
WORKFLOW_ROOT = get_root(create=False)


def _workflow_dirs(workflow_id: str):
    """Resolve workflow directories without creating new folders."""
    return get_workflow_dirs(
        workflow_id,
        base_dir=WORKFLOW_ROOT,
        create=False,
    )


def _synthetic_dir(workflow_id: str) -> Path:
    """Return the synthetic dataset directory for a workflow."""
    return _workflow_dirs(workflow_id)["synthetic_dir"]

@synthetic_dataset_bp.route('/list', methods=['GET'])
def list_synthetic_datasets():
    """
    List all available synthetic datasets.

    Returns:
    {
        "success": true,
        "datasets": [
            {
                "workflow_id": "abc123",
                "dataset_id": "abc123_semantic",
                "total_questions": 65,
                "easy_questions": 22,
                "moderate_questions": 21,
                "difficult_questions": 22,
                "evaluation_count": 150,
                "training_count": 15,
                "created_time": "2025-10-12T10:30:00"
            }
        ]
    }
    """
    try:
        datasets = []
        workflows = list_workflows(base_dir=WORKFLOW_ROOT)

        if not workflows:
            return jsonify({"success": True, "datasets": []})

        for workflow_id in workflows:
            synthetic_dir = _synthetic_dir(workflow_id)
            if not synthetic_dir.exists():
                continue

            for file_path in synthetic_dir.glob("synthetic-questions_*.json"):
                try:
                    dataset_id = file_path.stem.replace("synthetic-questions_", "")

                    with open(file_path, 'r') as f:
                        questions = json.load(f)

                    easy_count = len([q for q in questions if q.get('type') in ['easy', 'einfach']])
                    moderate_count = len([q for q in questions if q.get('type') in ['moderate', 'mittel']])
                    difficult_count = len([q for q in questions if q.get('type') in ['difficult', 'schwer', 'schwierig']])

                    eval_file = synthetic_dir / f'evaluation-set_{dataset_id}.json'
                    train_file = synthetic_dir / f'training-set_{dataset_id}.json'

                    eval_count = 0
                    train_count = 0

                    if eval_file.exists():
                        with open(eval_file, 'r') as f:
                            eval_count = len(json.load(f))

                    if train_file.exists():
                        with open(train_file, 'r') as f:
                            train_count = len(json.load(f))

                    datasets.append({
                        'workflow_id': workflow_id,
                        'dataset_id': dataset_id,
                        'total_questions': len(questions),
                        'easy_questions': easy_count,
                        'moderate_questions': moderate_count,
                        'difficult_questions': difficult_count,
                        'evaluation_count': eval_count,
                        'training_count': train_count,
                        'created_time': file_path.stat().st_ctime,
                        'file_path': str(file_path)
                    })

                except Exception as e:
                    logger.warning(f"Error processing dataset {file_path}: {e}")
                    continue

        # Sort by creation time (most recent first)
        datasets.sort(key=lambda x: x['created_time'], reverse=True)

        return jsonify({
            "success": True,
            "datasets": datasets
        })

    except Exception as e:
        logger.error(f"Error listing synthetic datasets: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@synthetic_dataset_bp.route('/<workflow_id>', methods=['GET'])
def get_synthetic_dataset(workflow_id):
    """
    Get synthetic dataset for a specific workflow.

    Query parameters:
    - difficulty: optional, filter by difficulty (easy, moderate, difficult)
    - set_type: optional, filter by set type (evaluation, training)

    Returns:
    {
        "success": true,
        "workflow_id": "abc123",
        "questions": [...],
        "total_questions": 65,
        "statistics": {...}
    }
    """
    try:
        difficulty = request.args.get('difficulty')
        set_type = request.args.get('set_type')

        synthetic_dir = _synthetic_dir(workflow_id)
        if not synthetic_dir.exists():
            return jsonify({
                "success": False,
                "error": f"Synthetic dataset directory not found for workflow {workflow_id}"
            }), 404

        # Find dataset file
        dataset_file = None
        for pattern in [f"synthetic-questions_{workflow_id}.json", f"synthetic-questions_{workflow_id}_*.json"]:
            matches = list(synthetic_dir.glob(pattern))
            if matches:
                dataset_file = matches[0]
                break

        if not dataset_file or not dataset_file.exists():
            return jsonify({
                "success": False,
                "error": f"Dataset not found for workflow {workflow_id}"
            }), 404

        # Load based on set_type
        if set_type == 'evaluation':
            eval_file = synthetic_dir / f'evaluation-set_{workflow_id}.json'
            if not eval_file.exists():
                # Try with chunking method suffix
                eval_matches = list(synthetic_dir.glob(f'evaluation-set_{workflow_id}_*.json'))
                if eval_matches:
                    eval_file = eval_matches[0]
                else:
                    return jsonify({
                        "success": False,
                        "error": "Evaluation set not found"
                    }), 404

            with open(eval_file, 'r') as f:
                questions = json.load(f)

        elif set_type == 'training':
            train_file = synthetic_dir / f'training-set_{workflow_id}.json'
            if not train_file.exists():
                # Try with chunking method suffix
                train_matches = list(synthetic_dir.glob(f'training-set_{workflow_id}_*.json'))
                if train_matches:
                    train_file = train_matches[0]
                else:
                    return jsonify({
                        "success": False,
                        "error": "Training set not found"
                    }), 404

            with open(train_file, 'r') as f:
                questions = json.load(f)

        else:
            # Load all questions
            with open(dataset_file, 'r') as f:
                questions = json.load(f)

        # Filter by difficulty if specified
        if difficulty:
            difficulty_map = {
                'easy': ['easy', 'einfach'],
                'moderate': ['moderate', 'mittel'],
                'difficult': ['difficult', 'schwer', 'schwierig']
            }
            if difficulty in difficulty_map:
                questions = [q for q in questions if q.get('type') in difficulty_map[difficulty]]

        # Calculate statistics
        easy_count = len([q for q in questions if q.get('type') in ['easy', 'einfach']])
        moderate_count = len([q for q in questions if q.get('type') in ['moderate', 'mittel']])
        difficult_count = len([q for q in questions if q.get('type') in ['difficult', 'schwer', 'schwierig']])

        return jsonify({
            "success": True,
            "workflow_id": workflow_id,
            "questions": questions,
            "total_questions": len(questions),
            "statistics": {
                'easy_questions': easy_count,
                'moderate_questions': moderate_count,
                'difficult_questions': difficult_count
            }
        })

    except Exception as e:
        logger.error(f"Error getting synthetic dataset: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@synthetic_dataset_bp.route('/<workflow_id>/download', methods=['GET'])
def download_synthetic_dataset(workflow_id):
    """
    Download synthetic dataset as JSON file.

    Query parameters:
    - set_type: optional, specify which set to download (evaluation, training, all)
    """
    try:
        set_type = request.args.get('set_type', 'all')

        synthetic_dir = _synthetic_dir(workflow_id)
        if not synthetic_dir.exists():
            return jsonify({
                "success": False,
                "error": f"Synthetic dataset directory not found for workflow {workflow_id}"
            }), 404

        # Determine which file to download
        if set_type == 'evaluation':
            file_pattern = f'evaluation-set_{workflow_id}*.json'
        elif set_type == 'training':
            file_pattern = f'training-set_{workflow_id}*.json'
        else:
            file_pattern = f'synthetic-questions_{workflow_id}*.json'

        matches = list(synthetic_dir.glob(file_pattern))
        if not matches:
            return jsonify({
                "success": False,
                "error": f"Dataset file not found for workflow {workflow_id}"
            }), 404

        file_path = matches[0]
        return send_file(
            file_path,
            as_attachment=True,
            download_name=f'synthetic_dataset_{workflow_id}_{set_type}.json'
        )

    except Exception as e:
        logger.error(f"Error downloading synthetic dataset: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@synthetic_dataset_bp.route('/<workflow_id>/regenerate', methods=['POST'])
def regenerate_synthetic_dataset(workflow_id):
    """
    Regenerate synthetic dataset for an existing workflow.

    Request body:
    {
        "target_questions": 60  # optional, default 60
    }

    Returns:
    {
        "success": true,
        "message": "Dataset regenerated successfully",
        "statistics": {...}
    }
    """
    try:
        # Get workflow instance
        from simple_model_comparison_workflow import get_workflow
        workflow = get_workflow()

        # Get target questions from request
        data = request.get_json() or {}
        target_questions = data.get('target_questions', 60)

        # Regenerate dataset
        result = workflow.regenerate_synthetic_dataset(workflow_id, target_questions)

        if result.get('status') == 'success':
            return jsonify({
                "success": True,
                "message": "Dataset regenerated successfully",
                "statistics": {
                    'total_questions': len(result.get('questions', [])),
                    'easy_questions': len([q for q in result.get('questions', []) if q.get('type') in ['easy', 'einfach']]),
                    'moderate_questions': len([q for q in result.get('questions', []) if q.get('type') in ['moderate', 'mittel']]),
                    'difficult_questions': len([q for q in result.get('questions', []) if q.get('type') in ['difficult', 'schwer', 'schwierig']])
                }
            })
        else:
            return jsonify({
                "success": False,
                "error": result.get('error', 'Unknown error')
            }), 500

    except Exception as e:
        logger.error(f"Error regenerating synthetic dataset: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@synthetic_dataset_bp.route('/<workflow_id>/statistics', methods=['GET'])
def get_dataset_statistics(workflow_id):
    """
    Get statistics for a synthetic dataset.

    Returns:
    {
        "success": true,
        "workflow_id": "abc123",
        "statistics": {
            "total_questions": 65,
            "easy_questions": 22,
            "moderate_questions": 21,
            "difficult_questions": 22,
            "evaluation_count": 150,
            "training_count": 15,
            "distribution": {
                "easy_percentage": 33.8,
                "moderate_percentage": 32.3,
                "difficult_percentage": 33.8
            }
        }
    }
    """
    try:
        synthetic_dir = _synthetic_dir(workflow_id)
        if not synthetic_dir.exists():
            return jsonify({
                "success": False,
                "error": f"Synthetic dataset directory not found for workflow {workflow_id}"
            }), 404

        # Find dataset file
        dataset_file = None
        for pattern in [f"synthetic-questions_{workflow_id}.json", f"synthetic-questions_{workflow_id}_*.json"]:
            matches = list(synthetic_dir.glob(pattern))
            if matches:
                dataset_file = matches[0]
                break

        if not dataset_file or not dataset_file.exists():
            return jsonify({
                "success": False,
                "error": f"Dataset not found for workflow {workflow_id}"
            }), 404

        # Load questions
        with open(dataset_file, 'r') as f:
            questions = json.load(f)

        # Count by difficulty
        easy_count = len([q for q in questions if q.get('type') in ['easy', 'einfach']])
        moderate_count = len([q for q in questions if q.get('type') in ['moderate', 'mittel']])
        difficult_count = len([q for q in questions if q.get('type') in ['difficult', 'schwer', 'schwierig']])

        total = len(questions)

        # Load eval and train counts
        eval_file = synthetic_dir / f'evaluation-set_{workflow_id}.json'
        train_file = synthetic_dir / f'training-set_{workflow_id}.json'

        # Try with chunking method suffix if direct match not found
        if not eval_file.exists():
            eval_matches = list(synthetic_dir.glob(f'evaluation-set_{workflow_id}_*.json'))
            if eval_matches:
                eval_file = eval_matches[0]

        if not train_file.exists():
            train_matches = list(synthetic_dir.glob(f'training-set_{workflow_id}_*.json'))
            if train_matches:
                train_file = train_matches[0]

        eval_count = 0
        train_count = 0

        if eval_file.exists():
            with open(eval_file, 'r') as f:
                eval_count = len(json.load(f))

        if train_file.exists():
            with open(train_file, 'r') as f:
                train_count = len(json.load(f))

        # Calculate distribution percentages
        easy_pct = round((easy_count / total * 100), 1) if total > 0 else 0
        moderate_pct = round((moderate_count / total * 100), 1) if total > 0 else 0
        difficult_pct = round((difficult_count / total * 100), 1) if total > 0 else 0

        return jsonify({
            "success": True,
            "workflow_id": workflow_id,
            "statistics": {
                'total_questions': total,
                'easy_questions': easy_count,
                'moderate_questions': moderate_count,
                'difficult_questions': difficult_count,
                'evaluation_count': eval_count,
                'training_count': train_count,
                'distribution': {
                    'easy_percentage': easy_pct,
                    'moderate_percentage': moderate_pct,
                    'difficult_percentage': difficult_pct
                }
            }
        })

    except Exception as e:
        logger.error(f"Error getting dataset statistics: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500 
