#!/usr/bin/env python3
"""
Run workflow evaluation for AutoRAG.

This script runs the same evaluation logic as the UI (POST /api/workflow/<id>/evaluate).
It calls the shared implementation so behavior is identical: same config, fine-tuning
rules, synthetic dataset handling, and result paths.

Usage:
  # From repo root (Dara)
  python -m AutoRAG.scripts.run_workflow_evaluation --workflow-id <WORKFLOW_ID>

  # From AutoRAG directory
  python scripts/run_workflow_evaluation.py --workflow-id <WORKFLOW_ID>

  # Skip fine-tuning (same as ENABLE_FINE_TUNING=false in .env)
  python -m AutoRAG.scripts.run_workflow_evaluation --workflow-id <ID> --no-fine-tuning
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

# Suppress NVML warning when no NVIDIA GPU/driver (PyTorch still runs on CPU)
warnings.filterwarnings("ignore", message="Can't initialize NVML", category=UserWarning)

# Set environment variables BEFORE any other imports (matches UI and avoids ML/lib issues)
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')
os.environ.setdefault('OBJC_DISABLE_INITIALIZE_FORK_SAFETY', 'YES')
if 'CUDA_VISIBLE_DEVICES' not in os.environ:
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:512,roundup_power2_divisions:2')

# Project paths: run from AutoRAG so relative paths match the UI
_script_dir = Path(__file__).resolve().parent
_AutoRAG_root = _script_dir.parent
_dara_root = _AutoRAG_root.parent

if str(_dara_root) not in sys.path:
    sys.path.insert(0, str(_dara_root))

# Load .env from AutoRAG (same as API)
try:
    from dotenv import load_dotenv
    env_path = _AutoRAG_root / '.env'
    if env_path.exists():
        load_dotenv(env_path)
    load_dotenv()
except ImportError:
    pass

# Working directory must be AutoRAG so ./workflow_results and ./evaluation_results match UI
os.chdir(str(_AutoRAG_root))


def main() -> int:
    parser = argparse.ArgumentParser(
        description='Run workflow evaluation (same as UI: Run Evaluation).',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        '--workflow-id',
        required=True,
        help='Workflow ID to evaluate',
    )
    parser.add_argument(
        '--no-fine-tuning',
        action='store_true',
        help='Skip fine-tuning (overrides ENABLE_FINE_TUNING env)',
    )
    args = parser.parse_args()

    if args.no_fine_tuning:
        os.environ['ENABLE_FINE_TUNING'] = 'false'

    from AutoRAG.api.evaluation_routes import run_workflow_evaluation_impl
    from AutoRAG.utils.logging import get_logger

    logger = get_logger(__name__)

    try:
        response_data = run_workflow_evaluation_impl(
            workflow_id=args.workflow_id,
            request_json={},
        )
    except Exception as e:
        logger.exception("Evaluation failed")
        return 1

    if response_data.get('status') != 'success':
        logger.error("Evaluation returned status: %s", response_data.get('status'))
        return 1

    logger.info("Evaluation completed successfully")
    logger.info("Results: ./evaluation_results/%s/", args.workflow_id)
    logger.info("Visualizations: ./evaluation_results/visualizations/%s/", args.workflow_id)
    if response_data.get('fine_tuning_summary'):
        logger.info("Fine-tuning: %s", response_data['fine_tuning_summary'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
