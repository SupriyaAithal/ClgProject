"""API routes for evaluation functionality"""

import io
import os
import re
import sys
import zipfile
from pathlib import Path

# Add AutoRAG directory to path so app/ can be imported
_current_dir = Path(__file__).parent
_project_root = _current_dir.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from flask import Blueprint, jsonify, request, send_file, render_template_string
import json
from datetime import datetime
from typing import Dict, Any, List, Optional

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    # Load .env from AutoRAG directory (parent of api directory)
    env_path = Path(__file__).parent.parent / '.env'
    load_dotenv(env_path)
except ImportError:
    pass

# Direct imports from original structure
from AutoRAG.evaluation.config import EvaluationConfig
from AutoRAG.evaluation.workflow import EvaluationWorkflow
from AutoRAG.evaluation.validation import (
    EvaluationError,
    InputValidationError,
    safe_json_loads
)
from AutoRAG.utils.logging import get_logger
from AutoRAG.simple_model_comparison_workflow import get_workflow, SimpleModelComparisonWorkflow
from AutoRAG.utils.workflow_paths import get_workflow_dirs, workflow_file, get_root
from AutoRAG.evaluation.few_shot_registry import EVAL_BUILTIN_FEWSHOT, SYNTH_BUILTIN_FEWSHOT
from AutoRAG.core.prompt_manager import normalize_few_shot_examples_for_prompt

logger = get_logger(__name__)

evaluation_bp = Blueprint('evaluation', __name__)

WORKFLOW_ROOT = get_root(Path('./workflow_results'))


def _workflow_dirs(workflow_id: str, create: bool = False):
    return get_workflow_dirs(workflow_id, base_dir=WORKFLOW_ROOT, create=create)


def _workflow_result_path(workflow_id: str) -> Path:
    return workflow_file(workflow_id, "workflow_result.json", base_dir=WORKFLOW_ROOT, create_parent=False)


def _strip_dev_marker_synthetic_examples(examples: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Remove internal E2E test rows (MARK_SYNTH_Q with any answer, including JSON)."""
    out: List[Dict[str, str]] = []
    for ex in examples or []:
        q = str(ex.get("question", "")).strip()
        a = str(ex.get("answer", "")).strip()
        if q == "MARK_SYNTH_Q":
            continue
        out.append({"question": q, "answer": a})
    return out


def _strip_dev_marker_eval_examples(examples: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Remove MARK_*_Q rows used only for internal tests (answers are often JSON, not MARK_*_A)."""
    out: List[Dict[str, str]] = []
    for ex in examples or []:
        q = str(ex.get("question", "")).strip()
        a = str(ex.get("answer", "")).strip()
        if re.fullmatch(r"MARK_[A-Z0-9_]+_Q", q):
            continue
        out.append({"question": q, "answer": a})
    return out


def _normalize_prompt_customizations(raw: Any) -> Dict[str, Any]:
    """
    Normalize and validate prompt customizations payload.

    Supported shapes:
    - New (preferred):
      {
        "evaluation_prompts": {
          "<prompt_key>": {"mode": "append|replace", "examples": [{"question": "...", "answer": "..."}, ...]}
        },
        "synthetic_dataset_prompt": {"mode": "append|replace", "examples": [{"question": "...", "answer": "..."}, ...]}
      }
    - Legacy (backward compatible):
      {
        "evaluation_prompts": { "<prompt_key>": [{"question": "...", "answer": "..."}, ...], ... },
        "synthetic_dataset_prompt": [{"question": "...", "answer": "..."}, ...]
      }
    """
    def _norm_examples(value: Any) -> List[Dict[str, str]]:
        if not isinstance(value, list):
            return []
        normalized: List[Dict[str, str]] = []
        for item in value:
            if not isinstance(item, dict):
                continue
            q = str(item.get("question", "")).strip()
            a = str(item.get("answer", "")).strip()
            if not q and not a:
                continue
            normalized.append({"question": q, "answer": a})
        return normalized

    def _norm_mode(value: Any) -> str:
        mode = str(value or "append").strip().lower()
        return mode if mode in {"append", "replace"} else "append"

    if not isinstance(raw, dict):
        return {"evaluation_prompts": {}, "synthetic_dataset_prompt": {"mode": "append", "examples": []}}

    evaluation_prompts_raw = raw.get("evaluation_prompts", {})
    evaluation_prompts: Dict[str, Dict[str, Any]] = {}
    if isinstance(evaluation_prompts_raw, dict):
        for k, v in evaluation_prompts_raw.items():
            if not isinstance(k, str):
                continue
            # New shape: {"mode": "...", "examples": [...]}
            if isinstance(v, dict):
                examples = _strip_dev_marker_eval_examples(_norm_examples(v.get("examples", [])))
                examples = normalize_few_shot_examples_for_prompt(k, examples)
                evaluation_prompts[k] = {
                    "mode": _norm_mode(v.get("mode")),
                    "examples": examples,
                }
            # Legacy shape: [...]
            else:
                examples = _strip_dev_marker_eval_examples(_norm_examples(v))
                examples = normalize_few_shot_examples_for_prompt(k, examples)
                evaluation_prompts[k] = {
                    "mode": "append",
                    "examples": examples,
                }

    synth_raw = raw.get("synthetic_dataset_prompt", {})
    if isinstance(synth_raw, dict):
        synthetic_dataset_prompt = {
            "mode": _norm_mode(synth_raw.get("mode")),
            "examples": _strip_dev_marker_synthetic_examples(_norm_examples(synth_raw.get("examples", []))),
        }
    else:
        # Legacy: list
        synthetic_dataset_prompt = {
            "mode": "append",
            "examples": _strip_dev_marker_synthetic_examples(_norm_examples(synth_raw)),
        }

    return {
        "evaluation_prompts": evaluation_prompts,
        "synthetic_dataset_prompt": synthetic_dataset_prompt,
    }


def _load_workflow_result(workflow_id: str) -> Dict[str, Any]:
    path = _workflow_result_path(workflow_id)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f) or {}


def _save_workflow_result(workflow_id: str, data: Dict[str, Any]) -> None:
    path = _workflow_result_path(workflow_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _persist_prompt_customizations(workflow_id: str, prompt_customizations: Dict[str, Any]) -> None:
    workflow_result = _load_workflow_result(workflow_id)
    workflow_result["prompt_customizations"] = prompt_customizations
    workflow_result["prompt_customizations_updated_at"] = datetime.utcnow().isoformat()
    _save_workflow_result(workflow_id, workflow_result)


@evaluation_bp.route('/api/workflow/<workflow_id>/prompt-customizations', methods=['GET'])
def get_prompt_customizations(workflow_id: str):
    """Get persisted prompt customizations for a workflow."""
    try:
        workflow_result = _load_workflow_result(workflow_id)
        prompt_customizations = workflow_result.get("prompt_customizations") or {}
        normalized = _normalize_prompt_customizations(prompt_customizations)
        return jsonify({
            "status": "success",
            "workflow_id": workflow_id,
            "built_in_examples": {
                "evaluation_prompts": EVAL_BUILTIN_FEWSHOT,
                "synthetic_dataset_prompt": SYNTH_BUILTIN_FEWSHOT,
            },
            "prompt_customizations": normalized,
        }), 200
    except Exception as e:
        logger.exception("Error fetching prompt customizations")
        return jsonify({
            "status": "error",
            "message": str(e),
        }), 500


@evaluation_bp.route('/api/workflow/<workflow_id>/prompt-customizations', methods=['POST'])
def save_prompt_customizations(workflow_id: str):
    """Persist prompt customizations (few-shot examples) without starting evaluation or dataset generation."""
    try:
        request_json = request.get_json() or {}
        prompt_customizations = _normalize_prompt_customizations(request_json.get("prompt_customizations"))
        _persist_prompt_customizations(workflow_id, prompt_customizations)
        return jsonify({
            "status": "success",
            "workflow_id": workflow_id,
            "prompt_customizations": prompt_customizations,
        }), 200
    except Exception as e:
        logger.exception("Error saving prompt customizations")
        return jsonify({
            "status": "error",
            "message": str(e),
        }), 500


def run_workflow_evaluation_impl(workflow_id: str, request_json: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Run workflow evaluation with the same logic as the UI (POST /api/workflow/<id>/evaluate).
    Used by both the API route and the CLI script so behavior is identical.
    Returns the response data dict. Raises on error (caller may convert to HTTP 500 or exit code).
    """
    request_json = request_json or {}

    # Persist prompt customizations (if provided)
    prompt_customizations = _normalize_prompt_customizations(request_json.get("prompt_customizations"))
    try:
        _persist_prompt_customizations(workflow_id, prompt_customizations)
    except Exception as e:
        logger.warning(f"Could not persist prompt customizations for {workflow_id}: {e}")

    # COMPREHENSIVE EVALUATION PARAMETERS (match Jupyter notebook / UI)
    enable_fine_tuning = os.getenv("ENABLE_FINE_TUNING", "true").lower() == "true"
    fine_tuning_epochs = 4
    use_existing_fine_tuned = False

    config = EvaluationConfig()

    logger.info(f"Starting COMPREHENSIVE evaluation for workflow {workflow_id}")
    logger.info(f"Fixed parameters: fine_tuning={enable_fine_tuning}, epochs={fine_tuning_epochs}, retrain={not use_existing_fine_tuned}")

    # Workflow language from metadata (used for on-demand synthetic regeneration and evaluation)
    workflow_language = 'en'
    try:
        workflow_result_path = _workflow_result_path(workflow_id)
        if workflow_result_path.exists():
            with open(workflow_result_path, 'r') as f:
                workflow_data = json.load(f)
                workflow_language = workflow_data.get('effective_language', workflow_data.get('workflow_language', 'en'))
            logger.info(f"✅ Found effective workflow language from metadata: {workflow_language}")
        else:
            logger.warning("⚠️ No workflow metadata found, defaulting to English")
    except Exception as e:
        logger.warning(f"⚠️ Could not detect workflow language, using default 'en': {e}")

    # Ensure synthetic dataset exists
    synthetic_dir = _workflow_dirs(workflow_id, create=True)['synthetic_dir']
    dataset_files = list(synthetic_dir.glob(f"synthetic-questions_{workflow_id}*.json")) or \
        list(synthetic_dir.glob(f"evaluation-set_{workflow_id}*.json"))

    if not dataset_files:
        target_questions = request_json.get('target_questions', config.target_questions)
        logger.info(
            "No synthetic dataset found for workflow %s. Triggering regeneration (target_questions=%s).",
            workflow_id,
            target_questions,
        )
        workflow = SimpleModelComparisonWorkflow(
            output_dir=str(WORKFLOW_ROOT),
            enable_vector_db=True,
            vector_db_path="./simple_vector_db",
            enable_synthetic_dataset=True,
        )
        regeneration = workflow.regenerate_synthetic_dataset(
            workflow_id=workflow_id,
            target_questions=target_questions,
            language=workflow_language,
            prompt_customizations=prompt_customizations,
        )
        if regeneration.get('status') != 'success':
            raise RuntimeError(regeneration.get('error', 'Synthetic dataset regeneration failed'))
        logger.info(
            "Synthetic dataset regenerated for workflow %s with %s questions.",
            workflow_id,
            regeneration.get('total_questions')
        )
        dataset_files = list(synthetic_dir.glob(f"synthetic-questions_{workflow_id}*.json")) or \
            list(synthetic_dir.glob(f"evaluation-set_{workflow_id}*.json"))

    if not dataset_files:
        raise RuntimeError(
            f"No synthetic dataset files available for workflow {workflow_id} after regeneration attempt."
        )

    # Thread/ML safety env (same as UI)
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
    os.environ['NUMEXPR_NUM_THREADS'] = '1'

    evaluation_workflow = EvaluationWorkflow(
        config=config,
        vector_db_path="./simple_vector_db",
        language=workflow_language,
        prompt_customizations=prompt_customizations,
    )
    logger.info(f"Initialized EvaluationWorkflow for workflow {workflow_id} with language: {workflow_language}")

    # Step 1: Fine-tune if enabled
    fine_tuning_results = None
    if enable_fine_tuning:
        logger.info("Step 1: Fine-tuning embedding models...")
        try:
            os.environ['OBJC_DISABLE_INITIALIZE_FORK_SAFETY'] = 'YES'
            _fine_tuning_path = Path(__file__).parent.parent
            if str(_fine_tuning_path) not in sys.path:
                sys.path.insert(0, str(_fine_tuning_path))

            from AutoRAG.evaluation.fine_tuning_integration import integrate_fine_tuning_into_evaluation

            embedding_models = config.embedding_models
            chunking_method = request_json.get('chunking_method', 'semantic')

            synthetic_dir_ft = _workflow_dirs(workflow_id, create=False)['synthetic_dir']
            legacy_train = synthetic_dir_ft / f"{workflow_id}_train.json"
            legacy_test = synthetic_dir_ft / f"{workflow_id}_test.json"
            # Target the full combined train/eval files.
            # Try with chunking method suffix first (new format), then without (legacy).
            primary_train = synthetic_dir_ft / f"training-set_{workflow_id}_{chunking_method}.json"
            primary_eval = synthetic_dir_ft / f"evaluation-set_{workflow_id}_{chunking_method}.json"
            if not primary_train.exists():
                primary_train = synthetic_dir_ft / f"training-set_{workflow_id}.json"
            if not primary_eval.exists():
                primary_eval = synthetic_dir_ft / f"evaluation-set_{workflow_id}.json"

            if primary_train.exists() and primary_eval.exists():
                logger.info(f"Found training data files: {primary_train}, {primary_eval}")
                try:
                    if legacy_train.exists() or legacy_train.is_symlink():
                        legacy_train.unlink()
                    if legacy_test.exists() or legacy_test.is_symlink():
                        legacy_test.unlink()
                    legacy_train.symlink_to(primary_train.name)
                    legacy_test.symlink_to(primary_eval.name)
                    logger.info("Created legacy symlinks for training data")
                except Exception as link_error:
                    logger.warning(f"Could not create training data symlinks: {link_error}")

                ft_results = integrate_fine_tuning_into_evaluation(
                    workflow_id=workflow_id,
                    embedding_models=embedding_models,
                    chunking_method=chunking_method,
                    enable_fine_tuning=enable_fine_tuning,
                    num_epochs=fine_tuning_epochs,
                    use_existing=use_existing_fine_tuned,
                )
                fine_tuning_results = ft_results['fine_tuning_results']
                logger.info(f"Fine-tuning completed: {fine_tuning_results.get('status')}")
                logger.info("Fine-tuned models will be automatically included in evaluation")
            else:
                logger.warning(f"Training data files not found for workflow {workflow_id}. Skipping fine-tuning.")
                fine_tuning_results = {
                    'status': 'skipped',
                    'message': 'Training data not found. Fine-tuning requires both training and evaluation sets.',
                    'models_fine_tuned': [],
                    'models_failed': []
                }
        except ImportError as import_error:
            logger.error(f"Fine-tuning module import failed: {import_error}")
            fine_tuning_results = {
                'status': 'failed',
                'message': f'Fine-tuning module not available: {str(import_error)}',
                'models_fine_tuned': [],
                'models_failed': config.embedding_models
            }
        except Exception as ft_error:
            logger.error(f"Fine-tuning failed: {ft_error}", exc_info=True)
            fine_tuning_results = {
                'status': 'failed',
                'message': f'Fine-tuning error: {str(ft_error)}',
                'models_fine_tuned': [],
                'models_failed': config.embedding_models
            }

    # Step 2: Run evaluation
    logger.info("Step 2: Running evaluation...")
    results = evaluation_workflow.run_evaluation(
        workflow_id=workflow_id,
        chunking_methods=None,
        embedding_models=None,
        test_queries=None
    )
    if fine_tuning_results:
        results['fine_tuning'] = fine_tuning_results

    logger.info(f"Evaluation completed successfully for workflow {workflow_id}")

    visualization_paths = _get_visualization_paths(workflow_id)
    if visualization_paths:
        results['visualizations'] = visualization_paths
        logger.info(f"Found {len(visualization_paths)} visualization files for workflow {workflow_id}")

    # Cleanup
    try:
        import gc
        import torch
        if hasattr(evaluation_workflow, '_embedding_models'):
            for model_name, model in list(evaluation_workflow._embedding_models.items()):
                try:
                    if hasattr(model, 'to'):
                        model.to('cpu')
                    del model
                except Exception as cleanup_error:
                    logger.debug(f"Error cleaning up model {model_name}: {cleanup_error}")
            evaluation_workflow._embedding_models.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
            torch.backends.mps.empty_cache()
        logger.info(f"Cleaned up resources for workflow {workflow_id}")
    except Exception as cleanup_error:
        logger.warning(f"Error during resource cleanup: {cleanup_error}")

    response_data = {
        "status": "success",
        "message": "Evaluation completed successfully",
        "results": results,
        "fine_tuning_enabled": enable_fine_tuning,
        "fine_tuning_summary": fine_tuning_results.get('status') if fine_tuning_results else None
    }
    if results.get('visualizations'):
        response_data['visualization_viewer'] = f"/api/evaluation/visualizations/{workflow_id}"
        response_data['message'] += f" | View visualizations: /api/evaluation/visualizations/{workflow_id}"
    return response_data


@evaluation_bp.route('/api/workflow/<workflow_id>/evaluate', methods=['POST'])
def start_evaluation(workflow_id):
    """
    Start comprehensive evaluation workflow with fixed parameters (synchronously).
    Same behavior as run_workflow_evaluation.py script (shared impl).
    """
    try:
        request_json = request.get_json() or {}
    except Exception:
        request_json = {}
    try:
        response_data = run_workflow_evaluation_impl(workflow_id, request_json=request_json)
        return jsonify(response_data), 200
    except Exception as e:
        logger.exception("Error running evaluation workflow")
        import traceback
        error_trace = traceback.format_exc()
        return jsonify({
            "status": "error",
            "message": str(e),
            "type": type(e).__name__,
            "trace": error_trace
        }), 500

@evaluation_bp.route('/api/workflow/<workflow_id>/evaluation/results')
def get_evaluation_results(workflow_id):
    """Get evaluation results"""
    try:
        base_results_dir = Path("./evaluation_results")
        results_file = base_results_dir / f"evaluation_{workflow_id}.json"

        # Prefer the consolidated evaluation results file if present
        if results_file.exists():
            with open(results_file) as f:
                results = json.load(f)

            results["visualizations"] = _get_visualization_paths(workflow_id)
            results.setdefault("workflow_id", workflow_id)
            results.setdefault("has_results", True)

            return jsonify({
                "status": "success",
                "results": results
            })

        # Fallback: directory-based metrics structure
        eval_results_dir = base_results_dir / workflow_id

        if not eval_results_dir.exists():
            return jsonify({
                "status": "error",
                "message": "No evaluation results found for this workflow"
            }), 404

        # Load all available metrics from the evaluation results directory
        results = {
            "workflow_id": workflow_id,
            "embedding_metrics": {},
            "llm_metrics": {},
            "has_results": True
        }

        # Load embedding metrics
        embedding_metrics_dir = eval_results_dir / "embedding_metrics"
        if embedding_metrics_dir.exists():
            for metric_file in embedding_metrics_dir.glob("*.json"):
                with open(metric_file) as f:
                    metric_data = json.load(f)
                    results["embedding_metrics"][metric_file.stem] = metric_data

        # Load LLM metrics
        llm_metrics_dir = eval_results_dir / "llm_metrics"
        if llm_metrics_dir.exists():
            for metric_file in llm_metrics_dir.glob("*.json"):
                with open(metric_file) as f:
                    metric_data = json.load(f)
                    results["llm_metrics"][metric_file.stem] = metric_data

        results["visualizations"] = _get_visualization_paths(workflow_id)

        # Check if we have any results or visualizations
        if not results["embedding_metrics"] and not results["llm_metrics"] and not results["visualizations"]:
            return jsonify({
                "status": "error",
                "message": "Evaluation results directory exists but no metrics found"
            }), 404

        return jsonify({
            "status": "success",
            "results": results
        })

    except Exception as e:
        logger.exception("Error fetching evaluation results")
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


@evaluation_bp.route('/api/workflow/<workflow_id>/evaluation/results/zip')
def download_evaluation_results_zip(workflow_id):
    """Download evaluation visualization files as a zip."""
    try:
        viz_dir = Path("./evaluation_results/visualizations") / workflow_id
        if not viz_dir.exists() or not viz_dir.is_dir():
            return jsonify({
                "status": "error",
                "message": "No evaluation results found for this workflow"
            }), 404

        files = [f for f in viz_dir.iterdir() if f.is_file()]
        if not files:
            return jsonify({
                "status": "error",
                "message": "No visualization files found for this workflow"
            }), 404

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in files:
                zf.write(f, f.name)

        buf.seek(0)
        download_name = f"evaluation_results_{workflow_id}.zip"
        return send_file(
            buf,
            mimetype="application/zip",
            as_attachment=True,
            download_name=download_name,
        )
    except Exception as e:
        logger.exception("Error building evaluation results zip")
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


@evaluation_bp.route('/api/workflow/<workflow_id>/evaluation/status')
def get_evaluation_status(workflow_id):
    """
    Get evaluation status and progress.

    Note: Since evaluations are now synchronous, this endpoint checks for
    completed evaluation results rather than tracking in-progress jobs.
    """
    try:
        # Check if evaluation results directory exists
        eval_results_dir = Path("./evaluation_results") / workflow_id

        if eval_results_dir.exists():
            # Check if there are actual metric files
            has_metrics = False

            embedding_metrics_dir = eval_results_dir / "embedding_metrics"
            llm_metrics_dir = eval_results_dir / "llm_metrics"

            if embedding_metrics_dir.exists() and any(embedding_metrics_dir.glob("*.json")):
                has_metrics = True
            if llm_metrics_dir.exists() and any(llm_metrics_dir.glob("*.json")):
                has_metrics = True

            if has_metrics:
                return jsonify({
                    "status": "completed",
                    "message": "Evaluation completed",
                    "results_available": True
                })

        # No results found
        return jsonify({
            "status": "not_started",
            "message": "No evaluation results found for this workflow"
        })

    except Exception as e:
        logger.exception("Error fetching evaluation status")
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@evaluation_bp.route('/api/workflow/<workflow_id>/evaluation/visualizations')
def list_visualizations(workflow_id):
    """List all available visualizations for a workflow"""
    try:
        workflow = get_workflow()
        
        # Construct visualization directory path
        viz_dir = Path(workflow.config.results_dir) / "visualizations" / workflow_id
        
        if not viz_dir.exists():
            return jsonify({
                "status": "success",
                "visualizations": {}
            })
        
        # Collect all available visualizations
        visualizations = {}
        
        # Map file names to display names
        viz_map = {
            "main_heatmap.png": "heatmap",
            "correlation_matrix.png": "correlation",
            "per_query_hit_rate_5_llm.png": "hitRate",
            "per_query_faithfulness.png": "faithfulness",
            "per_query_answer_relevancy.png": "relevancy",
            "summary_report.md": "report"
        }
        
        for filename, key in viz_map.items():
            viz_file = viz_dir / filename
            if viz_file.exists():
                # Return URL path to access the visualization
                visualizations[key] = f"/api/workflow/{workflow_id}/evaluation/visualizations/{filename}"
        
        return jsonify({
            "status": "success",
            "visualizations": visualizations
        })
        
    except Exception as e:
        logger.exception("Error listing visualizations")
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@evaluation_bp.route('/api/workflow/<workflow_id>/evaluation/visualizations/<filename>')
def get_visualization(workflow_id, filename):
    """Get evaluation visualization"""
    try:
        workflow = get_workflow()
        
        # Construct visualization path
        viz_path = Path(workflow.config.results_dir) / "visualizations" / workflow_id / filename
        
        if not viz_path.exists():
            return jsonify({
                "status": "error",
                "message": "Visualization not found"
            }), 404
        
        # Determine mimetype based on file extension
        if filename.endswith('.md'):
            mimetype = 'text/markdown'
        elif filename.endswith('.csv'):
            mimetype = 'text/csv'
        else:
            mimetype = 'image/png'
            
        return send_file(
            viz_path,
            mimetype=mimetype
        )
        
    except Exception as e:
        logger.exception("Error fetching visualization")
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@evaluation_bp.route('/api/workflow/<workflow_id>/evaluation/report')
def get_evaluation_report(workflow_id):
    """Get evaluation report"""
    try:
        workflow = get_workflow()
        
        # Get report path
        report_path = Path(workflow.config.results_dir) / "monitoring" / f"{workflow_id}_report.json"
        
        if not report_path.exists():
            return jsonify({
                "status": "error",
                "message": "Report not found"
            }), 404
            
        with open(report_path) as f:
            report = json.load(f)
            
        return jsonify({
            "status": "success",
            "report": report
        })
        
    except Exception as e:
        logger.exception("Error fetching evaluation report")
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@evaluation_bp.route('/api/workflow/<workflow_id>/evaluation/config', methods=['POST'])
def update_evaluation_config(workflow_id):
    """Update evaluation configuration"""
    try:
        try:
            config_data = request.get_json() or {}
        except Exception:
            # Handle malformed JSON or empty body
            config_data = {}
        config = EvaluationConfig(**config_data)
        
        workflow = get_workflow()
        workflow.setup_evaluation(config)
        
        return jsonify({
            "status": "success",
            "message": "Configuration updated successfully",
            "config": config.dict()
        })
        
    except InputValidationError as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 400
    except Exception as e:
        logger.exception("Error updating evaluation config")
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500 

@evaluation_bp.route('/api/workflow/<workflow_id>/evaluation/config', methods=['GET'])
def get_evaluation_config(workflow_id):
    """Get evaluation configuration"""
    try:
        workflow = get_workflow()
        
        # Get current config or create default
        if not hasattr(workflow, 'evaluation_config') or not workflow.evaluation_config:
            workflow.setup_evaluation()
            
        return jsonify({
            "status": "success",
            "config": workflow.evaluation_config.dict()
        })
        
    except Exception as e:
        logger.exception("Error fetching evaluation config")
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@evaluation_bp.route('/api/workflow/<workflow_id>/synthetic-dataset-status', methods=['GET'])
def check_synthetic_dataset_status(workflow_id):
    """
    Check if synthetic dataset exists for a workflow.

    Returns:
    {
        "exists": true,
        "question_count": 142,
        "evaluation_count": 28,
        "training_count": 114,
        "easy_questions": 45,
        "moderate_questions": 52,
        "difficult_questions": 45,
        "easy_training": 36,
        "easy_evaluation": 9,
        "moderate_training": 42,
        "moderate_evaluation": 10,
        "difficult_training": 36,
        "difficult_evaluation": 9,
        "generated_at": "2025-10-14T13:00:40.382598",
        "chunking_method": "semantic"
    }
    """
    try:
        from pathlib import Path
        import json

        exists = False
        response_data = {
            "exists": False,
            "workflow_id": workflow_id
        }

        # Strategy 1: Check workflow metadata (NEW - most reliable)
        workflow_result_path = _workflow_result_path(workflow_id)
        if workflow_result_path.exists():
            try:
                with open(workflow_result_path, 'r') as f:
                    workflow_result = json.load(f)

                # Check for synthetic_dataset field
                if 'synthetic_dataset' in workflow_result:
                    dataset_info = workflow_result['synthetic_dataset']

                    # Check if files actually exist
                    output_files = dataset_info.get('synthetic_dataset_files', {})
                    eval_file_path = output_files.get('evaluation_set')

                    if eval_file_path:
                        eval_file = Path(eval_file_path)
                        if eval_file.exists():
                            exists = True
                            response_data.update({
                                "exists": True,
                                "question_count": dataset_info.get('total_questions', 0),
                                "evaluation_count": dataset_info.get('evaluation_count', 0),
                                "training_count": dataset_info.get('training_count', 0),
                                "easy_questions": dataset_info.get('easy_questions', 0),
                                "moderate_questions": dataset_info.get('moderate_questions', 0),
                                "difficult_questions": dataset_info.get('difficult_questions', 0),
                                "generated_at": dataset_info.get('generated_at'),
                                "chunking_method": dataset_info.get('chunking_method', 'semantic'),
                                "evaluation_file": str(eval_file),
                                "training_file": output_files.get('training_set', '')
                            })
                            logger.info(f"✅ Found synthetic dataset in workflow metadata for {workflow_id}")
                            return jsonify(response_data)
            except Exception as e:
                logger.warning(f"Error reading workflow metadata: {e}")

        # Strategy 2: Check SHARED synthetic dataset directory (where files are actually stored)
        # Files are stored as: synthetic_dataset/{filename}_{workflow_id}_semantic.json
        if not exists:
            # Check both workflow-specific directory and shared directory
            synthetic_dirs = [
                _workflow_dirs(workflow_id, create=False)['synthetic_dir'],
                Path(WORKFLOW_ROOT) / 'synthetic_dataset'  # Shared directory
            ]

            for synthetic_dir in synthetic_dirs:
                if not synthetic_dir.exists():
                    continue

                logger.info(f"Checking for synthetic dataset in: {synthetic_dir}")

                # Build the dataset_id that was used during generation
                dataset_id = f"{workflow_id}_semantic"

                # Look for the primary files with correct naming pattern
                evaluation_file = synthetic_dir / f"evaluation-set_{dataset_id}.json"
                training_file = synthetic_dir / f"training-set_{dataset_id}.json"
                all_questions_file = synthetic_dir / f"synthetic-questions_{dataset_id}.json"

                # Difficulty-specific files
                easy_file = synthetic_dir / f"easy-questions_{dataset_id}.json"
                moderate_file = synthetic_dir / f"moderate-questions_{dataset_id}.json"
                difficult_file = synthetic_dir / f"difficult-questions_{dataset_id}.json"

                # Per-difficulty training/evaluation files
                easy_train_file = synthetic_dir / f"easy-questions-training_{dataset_id}.json"
                easy_eval_file = synthetic_dir / f"easy-questions-evaluation_{dataset_id}.json"
                moderate_train_file = synthetic_dir / f"moderate-questions-training_{dataset_id}.json"
                moderate_eval_file = synthetic_dir / f"moderate-questions-evaluation_{dataset_id}.json"
                difficult_train_file = synthetic_dir / f"difficult-questions-training_{dataset_id}.json"
                difficult_eval_file = synthetic_dir / f"difficult-questions-evaluation_{dataset_id}.json"

                # Check if evaluation file exists (required)
                if evaluation_file.exists():
                    try:
                        # Load and count questions from various files
                        with open(evaluation_file, 'r') as f:
                            eval_data = json.load(f)
                        evaluation_count = len(eval_data) if isinstance(eval_data, list) else 0

                        training_count = 0
                        if training_file.exists():
                            with open(training_file, 'r') as f:
                                train_data = json.load(f)
                            training_count = len(train_data) if isinstance(train_data, list) else 0

                        # Count by difficulty
                        easy_count = moderate_count = difficult_count = 0
                        if easy_file.exists():
                            with open(easy_file, 'r') as f:
                                easy_count = len(json.load(f))
                        if moderate_file.exists():
                            with open(moderate_file, 'r') as f:
                                moderate_count = len(json.load(f))
                        if difficult_file.exists():
                            with open(difficult_file, 'r') as f:
                                difficult_count = len(json.load(f))

                        # Count per-difficulty splits
                        easy_train = easy_eval = 0
                        moderate_train = moderate_eval = 0
                        difficult_train = difficult_eval = 0

                        if easy_train_file.exists():
                            with open(easy_train_file, 'r') as f:
                                easy_train = len(json.load(f))
                        if easy_eval_file.exists():
                            with open(easy_eval_file, 'r') as f:
                                easy_eval = len(json.load(f))
                        if moderate_train_file.exists():
                            with open(moderate_train_file, 'r') as f:
                                moderate_train = len(json.load(f))
                        if moderate_eval_file.exists():
                            with open(moderate_eval_file, 'r') as f:
                                moderate_eval = len(json.load(f))
                        if difficult_train_file.exists():
                            with open(difficult_train_file, 'r') as f:
                                difficult_train = len(json.load(f))
                        if difficult_eval_file.exists():
                            with open(difficult_eval_file, 'r') as f:
                                difficult_eval = len(json.load(f))

                        total_questions = easy_count + moderate_count + difficult_count

                        response_data.update({
                            "exists": True,
                            "question_count": total_questions,
                            "evaluation_count": evaluation_count,
                            "training_count": training_count,
                            "easy_questions": easy_count,
                            "moderate_questions": moderate_count,
                            "difficult_questions": difficult_count,
                            "easy_training": easy_train,
                            "easy_evaluation": easy_eval,
                            "moderate_training": moderate_train,
                            "moderate_evaluation": moderate_eval,
                            "difficult_training": difficult_train,
                            "difficult_evaluation": difficult_eval,
                            "evaluation_file": str(evaluation_file),
                            "training_file": str(training_file) if training_file.exists() else "",
                            "chunking_method": "semantic",
                            "dataset_location": str(synthetic_dir)
                        })
                        exists = True
                        logger.info(f"✅ Found synthetic dataset in {synthetic_dir}")
                        logger.info(f"   Total: {total_questions} questions")
                        logger.info(f"   Training: {training_count}, Evaluation: {evaluation_count}")
                        logger.info(f"   Easy: {easy_count} ({easy_train} train, {easy_eval} eval)")
                        logger.info(f"   Moderate: {moderate_count} ({moderate_train} train, {moderate_eval} eval)")
                        logger.info(f"   Difficult: {difficult_count} ({difficult_train} train, {difficult_eval} eval)")
                        return jsonify(response_data)

                    except Exception as e:
                        logger.warning(f"Error reading dataset files from {synthetic_dir}: {e}")
                        continue

        # Strategy 3: Check for legacy file names (backward compatibility)
        if not exists:
            synthetic_dir = _workflow_dirs(workflow_id, create=False)['synthetic_dir']
            legacy_train = synthetic_dir / f"{workflow_id}_train.json"
            legacy_test = synthetic_dir / f"{workflow_id}_test.json"

            if legacy_train.exists() and legacy_test.exists():
                try:
                    with open(legacy_train) as f:
                        train_data = json.load(f)
                    with open(legacy_test) as f:
                        test_data = json.load(f)

                    response_data.update({
                        "exists": True,
                        "training_count": len(train_data) if isinstance(train_data, list) else 0,
                        "evaluation_count": len(test_data) if isinstance(test_data, list) else 0,
                        "question_count": (len(train_data) if isinstance(train_data, list) else 0) +
                                         (len(test_data) if isinstance(test_data, list) else 0),
                        "train_file": str(legacy_train),
                        "test_file": str(legacy_test),
                        "legacy_format": True
                    })
                    exists = True
                    logger.info(f"✅ Found legacy synthetic dataset files for {workflow_id}")
                except Exception as e:
                    logger.warning(f"Error reading legacy files: {e}")

        if not exists:
            logger.info(f"❌ No synthetic dataset found for workflow {workflow_id}")

        return jsonify(response_data)

    except Exception as e:
        logger.exception("Error checking synthetic dataset status")
        return jsonify({
            "exists": False,
            "error": str(e)
        }), 500

@evaluation_bp.route('/api/workflow/<workflow_id>/regenerate-synthetic-dataset', methods=['POST'])
def regenerate_synthetic_dataset(workflow_id):
    """
    Generate synthetic dataset for an existing workflow using ONLY semantic chunks.

    This is the unified on-demand generation endpoint. Automatic generation during
    workflow execution has been disabled - datasets are now generated only when
    explicitly requested via this endpoint.

    Request JSON:
    {
        "target_questions": 60  // Target number of questions (default: 60)
    }

    Note: Always uses semantic chunks for high-quality question generation.
    """
    try:
        # Get request parameters
        request_json = request.get_json() or {}
        target_questions = request_json.get('target_questions', 60)
        prompt_customizations = _normalize_prompt_customizations(request_json.get("prompt_customizations"))
        try:
            _persist_prompt_customizations(workflow_id, prompt_customizations)
        except Exception as e:
            logger.warning(f"Could not persist prompt customizations for {workflow_id}: {e}")

        logger.info(f"Generating synthetic dataset for workflow {workflow_id} using semantic chunks")
        logger.info(f"Target questions: {target_questions}")

        # Initialize workflow with synthetic dataset enabled
        workflow = SimpleModelComparisonWorkflow(
            output_dir=str(WORKFLOW_ROOT),
            enable_vector_db=True,
            enable_synthetic_dataset=True
        )

        # Try to detect language from workflow metadata or files
        workflow_language = 'en'  # Default fallback (most workflows will be English after translation)
        language_detection_status = "default"  # Track how language was determined

        try:
            # Check if workflow has language information stored
            workflow_result_path = _workflow_result_path(workflow_id)
            if workflow_result_path.exists():
                with open(workflow_result_path, 'r') as f:
                    workflow_data = json.load(f)
                    # Use effective_language (actual content after translation) not workflow_language (original)
                    workflow_language = workflow_data.get('effective_language', workflow_data.get('workflow_language', 'en'))
                    language_detection_status = "metadata"
                    logger.info(f"✅ Found effective workflow language from metadata: {workflow_language}")
            else:
                # No language found in workflow metadata - default to English
                logger.warning(f"⚠️ No language found in workflow metadata, defaulting to English")
                workflow_language = 'en'
                language_detection_status = "default_no_metadata"
        except Exception as e:
            logger.warning(f"⚠️ Could not detect workflow language, using default 'en': {e}")
            workflow_language = 'en'
            language_detection_status = "default_exception"

        # Log final language decision prominently
        logger.info(f"📝 Synthetic dataset will be generated in: {workflow_language.upper()} (source: {language_detection_status})")
        logger.info(f"   (Note: German documents are auto-translated to English, so effective_language='en')")

        # Regenerate synthetic dataset with detected language
        results = workflow.regenerate_synthetic_dataset(
            workflow_id=workflow_id,
            target_questions=target_questions,
            language=workflow_language,
            prompt_customizations=prompt_customizations,
        )

        if results.get('status') == 'success':
            return jsonify({
                "status": "success",
                "message": "Synthetic dataset generated successfully from semantic chunks",
                "chunking_method": "semantic",
                "results": {
                    "total_questions": results.get('total_questions', 0),
                    "easy_questions": results.get('easy_questions', 0),
                    "moderate_questions": results.get('moderate_questions', 0),
                    "difficult_questions": results.get('difficult_questions', 0),
                    "evaluation_count": results.get('evaluation_count', 0),
                    "training_count": results.get('training_count', 0),
                    "output_files": results.get('output_files', {})
                }
            })
        else:
            return jsonify({
                "status": "error",
                "message": results.get('error', 'Failed to generate synthetic dataset')
            }), 500

    except Exception as e:
        logger.exception("Error regenerating synthetic dataset")
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500 


def _get_visualization_paths(workflow_id: str) -> Dict[str, str]:
    """Get paths to visualization files for a workflow"""
    try:
        viz_dir = Path("./evaluation_results/visualizations") / workflow_id
        
        if not viz_dir.exists():
            return {}
        
        visualization_files = {}
        workflow_id_short = workflow_id[:8]
        
        # Check for common visualization files (with workflow_id suffix)
        viz_files = {
            'main_heatmap': f'main_heatmap_{workflow_id_short}.png',
            'correlation_matrix': f'correlation_matrix_{workflow_id_short}.png',
            'summary_report': f'summary_report_{workflow_id_short}.md',
            'main_heatmap_data': f'main_heatmap_data_{workflow_id_short}.csv',
            'correlation_data': f'correlation_data_{workflow_id_short}.csv'
        }
        
        for viz_type, filename in viz_files.items():
            file_path = viz_dir / filename
            if file_path.exists():
                visualization_files[viz_type] = f"/api/evaluation/visualizations/{workflow_id}/{filename}"
        
        # Check for per-query heatmaps (with workflow_id suffix)
        per_query_files = list(viz_dir.glob(f"per_query_*_{workflow_id_short}.png"))
        if per_query_files:
            visualization_files['per_query_heatmaps'] = [
                f"/api/evaluation/visualizations/{workflow_id}/{f.name}" 
                for f in per_query_files
            ]
        
        return visualization_files
        
    except Exception as e:
        logger.error(f"Error getting visualization paths for workflow {workflow_id}: {e}")
        return {}


# Add route without /api prefix for UI compatibility  
@evaluation_bp.route('/evaluation/visualizations/<workflow_id>/<filename>')
def serve_visualization_ui(workflow_id: str, filename: str):
    """Serve visualization files (UI route)"""
    return serve_visualization(workflow_id, filename)

@evaluation_bp.route('/api/evaluation/visualizations/<workflow_id>/<filename>')
def serve_visualization(workflow_id: str, filename: str):
    """Serve visualization files"""
    try:
        viz_dir = Path("./evaluation_results/visualizations") / workflow_id
        file_path = viz_dir / filename
        
        if not file_path.exists():
            return jsonify({
                "status": "error",
                "message": f"Visualization file {filename} not found for workflow {workflow_id}"
            }), 404
        
        # Determine content type based on file extension
        content_type = 'application/octet-stream'
        if filename.endswith('.png'):
            content_type = 'image/png'
        elif filename.endswith('.jpg') or filename.endswith('.jpeg'):
            content_type = 'image/jpeg'
        elif filename.endswith('.csv'):
            content_type = 'text/csv'
        elif filename.endswith('.md'):
            content_type = 'text/markdown'
        elif filename.endswith('.json'):
            content_type = 'application/json'
        
        return send_file(file_path, mimetype=content_type)
        
    except Exception as e:
        logger.error(f"Error serving visualization {filename} for workflow {workflow_id}: {e}")
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


# Add route without /api prefix for UI compatibility
@evaluation_bp.route('/evaluation/visualizations/<workflow_id>')
def view_visualizations_ui(workflow_id: str):
    """Display visualization results for a workflow (UI route)"""
    return view_visualizations(workflow_id)

@evaluation_bp.route('/api/evaluation/visualizations/<workflow_id>')
def view_visualizations(workflow_id: str):
    """Display visualization results for a workflow"""
    try:
        viz_dir = Path("./evaluation_results/visualizations") / workflow_id
        
        if not viz_dir.exists():
            return jsonify({
                "status": "error",
                "message": f"No visualizations found for workflow {workflow_id}"
            }), 404
        
        # Get all visualization files
        visualization_files = _get_visualization_paths(workflow_id)
        
        if not visualization_files:
            return jsonify({
                "status": "error",
                "message": f"No visualization files found for workflow {workflow_id}"
            }), 404
        
        # Create HTML template for displaying visualizations
        html_template = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Evaluation Visualizations - {{ workflow_id }}</title>
            <style>
                body {
                    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                    margin: 0;
                    padding: 20px;
                    background-color: #f5f5f5;
                }
                .container {
                    max-width: 1200px;
                    margin: 0 auto;
                    background: white;
                    border-radius: 8px;
                    box-shadow: 0 2px 10px rgba(0,0,0,0.1);
                    padding: 30px;
                }
                .header {
                    text-align: center;
                    margin-bottom: 30px;
                    padding-bottom: 20px;
                    border-bottom: 2px solid #e0e0e0;
                }
                .header h1 {
                    color: #333;
                    margin: 0;
                    font-size: 2.5em;
                }
                .header p {
                    color: #666;
                    margin: 10px 0 0 0;
                    font-size: 1.1em;
                }
                .visualization-grid {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
                    gap: 30px;
                    margin-top: 30px;
                }
                .viz-card {
                    background: #fafafa;
                    border-radius: 8px;
                    padding: 20px;
                    border: 1px solid #e0e0e0;
                }
                .viz-card h3 {
                    margin: 0 0 15px 0;
                    color: #333;
                    font-size: 1.3em;
                }
                .viz-card img {
                    max-width: 100%;
                    height: auto;
                    border-radius: 4px;
                    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
                }
                .viz-card pre {
                    background: #f0f0f0;
                    padding: 15px;
                    border-radius: 4px;
                    overflow-x: auto;
                    font-size: 0.9em;
                }
                .download-link {
                    display: inline-block;
                    margin-top: 10px;
                    padding: 8px 16px;
                    background: #007bff;
                    color: white;
                    text-decoration: none;
                    border-radius: 4px;
                    font-size: 0.9em;
                }
                .download-link:hover {
                    background: #0056b3;
                }
                .per-query-grid {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                    gap: 20px;
                    margin-top: 15px;
                }
                .per-query-item {
                    text-align: center;
                }
                .per-query-item img {
                    max-width: 100%;
                    height: auto;
                    border-radius: 4px;
                }
                .per-query-item p {
                    margin: 10px 0 0 0;
                    font-size: 0.9em;
                    color: #666;
                }
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>📊 Evaluation Visualizations</h1>
                    <p>Workflow ID: {{ workflow_id }}</p>
                </div>
                
                <div class="visualization-grid">
                    {% if visualizations.main_heatmap %}
                    <div class="viz-card">
                        <h3>🎯 Main Performance Heatmap</h3>
                        <img src="{{ visualizations.main_heatmap }}" alt="Main Heatmap">
                        <a href="{{ visualizations.main_heatmap }}" class="download-link" download>Download PNG</a>
                    </div>
                    {% endif %}
                    
                    {% if visualizations.correlation_matrix %}
                    <div class="viz-card">
                        <h3>🔗 Correlation Matrix</h3>
                        <img src="{{ visualizations.correlation_matrix }}" alt="Correlation Matrix">
                        <a href="{{ visualizations.correlation_matrix }}" class="download-link" download>Download PNG</a>
                    </div>
                    {% endif %}
                    
                    {% if visualizations.summary_report %}
                    <div class="viz-card">
                        <h3>📋 Summary Report</h3>
                        <pre>{{ summary_content }}</pre>
                        <a href="{{ visualizations.summary_report }}" class="download-link" download>Download Markdown</a>
                    </div>
                    {% endif %}
                    
                    {% if visualizations.per_query_heatmaps %}
                    <div class="viz-card">
                        <h3>📈 Per-Query Analysis</h3>
                        <div class="per-query-grid">
                            {% for heatmap_url in visualizations.per_query_heatmaps %}
                            <div class="per-query-item">
                                <img src="{{ heatmap_url }}" alt="Per-Query Heatmap">
                                <p>{{ heatmap_url.split('/')[-1].replace('.png', '').replace('_', ' ').title() }}</p>
                            </div>
                            {% endfor %}
                        </div>
                    </div>
                    {% endif %}
                </div>
            </div>
        </body>
        </html>
        """
        
        # Read summary report content if it exists
        summary_content = ""
        if visualization_files.get('summary_report'):
            try:
                summary_path = viz_dir / 'summary_report.md'
                if summary_path.exists():
                    with open(summary_path, 'r', encoding='utf-8') as f:
                        summary_content = f.read()
            except Exception as e:
                logger.warning(f"Could not read summary report: {e}")
                summary_content = "Summary report available for download"
        
        # Render the template
        from jinja2 import Template
        template = Template(html_template)
        html_content = template.render(
            workflow_id=workflow_id,
            visualizations=visualization_files,
            summary_content=summary_content
        )
        
        return html_content
        
    except Exception as e:
        logger.error(f"Error displaying visualizations for workflow {workflow_id}: {e}")
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500
