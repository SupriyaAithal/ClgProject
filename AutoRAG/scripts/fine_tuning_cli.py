#!/usr/bin/env python3
"""
Fine-Tuning CLI

Command-line interface for managing embedding model fine-tuning jobs.

Usage:
    python fine_tuning_cli.py start --model gte-large --workflow abc123
    python fine_tuning_cli.py status --job abc12345
    python fine_tuning_cli.py list
    python fine_tuning_cli.py evaluate --job abc12345 --compare
    python fine_tuning_cli.py deploy --job abc12345
"""

import argparse
import json
import sys
import time
import logging
from pathlib import Path
from typing import Optional
from datetime import datetime
from tabulate import tabulate

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from fine_tuning import (
    EmbeddingFineTuner,
    FineTuningConfig,
    FineTuningStatus,
    fine_tune_model,
    compare_models,
    evaluate_fine_tuned_model,
    get_supported_models,
    create_default_config
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ==================== Utility Functions ====================

def print_header(text: str):
    """Print formatted header"""
    width = 80
    print("\n" + "=" * width)
    print(text.center(width))
    print("=" * width + "\n")


def print_success(message: str):
    """Print success message"""
    print(f"✓ {message}")


def print_error(message: str):
    """Print error message"""
    print(f"✗ Error: {message}", file=sys.stderr)


def print_info(message: str):
    """Print info message"""
    print(f"ℹ {message}")


def format_duration(start_time: str, end_time: Optional[str] = None) -> str:
    """Format duration between two timestamps"""
    try:
        start = datetime.fromisoformat(start_time)
        end = datetime.fromisoformat(end_time) if end_time else datetime.now()
        duration = end - start

        hours = duration.seconds // 3600
        minutes = (duration.seconds % 3600) // 60
        seconds = duration.seconds % 60

        if hours > 0:
            return f"{hours}h {minutes}m {seconds}s"
        elif minutes > 0:
            return f"{minutes}m {seconds}s"
        else:
            return f"{seconds}s"
    except:
        return "N/A"


# ==================== Commands ====================

def cmd_start(args):
    """Start a new fine-tuning job"""
    print_header("Starting Fine-Tuning Job")

    try:
        # Resolve model name
        model_name_map = {
            'gte-large': 'Alibaba-NLP/gte-large-en-v1.5',
            'bge-large': 'BAAI/bge-large-en-v1.5',
            'pubmedbert': 'neuml/pubmedbert-base-embeddings'
        }

        model_name = model_name_map.get(args.model, args.model)

        print_info(f"Model: {model_name}")
        print_info(f"Workflow ID: {args.workflow}")

        if args.chunking:
            print_info(f"Chunking method: {args.chunking}")

        print_info(f"Epochs: {args.epochs}")

        # Create configuration
        config = create_default_config(
            model_name=model_name,
            workflow_id=args.workflow,
            chunking_method=args.chunking,
            output_dir=args.output_dir or "./fine_tuned_models"
        )

        # Apply optional parameters
        config.training_args.num_train_epochs = args.epochs

        if args.triplets:
            config.use_triplets = True
            print_info("Using triplets format")

        if args.batch_size:
            config.training_args.per_device_train_batch_size = args.batch_size

        if args.learning_rate:
            config.training_args.learning_rate = args.learning_rate

        # Start fine-tuning
        print_info("\nInitializing fine-tuner...")

        fine_tuner = EmbeddingFineTuner(config)
        job_id = fine_tuner.job_id

        print_success(f"Job created: {job_id}")
        print_info("\nStarting training (this may take 1-2 hours)...")

        # Start training
        job = fine_tuner.start_fine_tuning()

        print_success("Training completed!")
        print_info(f"Best model saved to: {job.best_model_path}")

        if job.eval_metrics:
            print("\nEvaluation Metrics:")
            for metric, value in job.eval_metrics.items():
                print(f"  {metric}: {value:.4f}")

        return 0

    except KeyboardInterrupt:
        print_error("Training interrupted by user")
        return 1
    except Exception as e:
        print_error(str(e))
        logger.exception("Error starting fine-tuning")
        return 1


def cmd_status(args):
    """Check status of a fine-tuning job"""
    print_header(f"Job Status: {args.job}")

    try:
        # Load job
        job = EmbeddingFineTuner.load_job(args.job)

        if not job:
            print_error(f"Job {args.job} not found")
            return 1

        # Display job information
        status_icon = {
            FineTuningStatus.PENDING: "⏳",
            FineTuningStatus.PREPARING_DATA: "📦",
            FineTuningStatus.LOADING_MODEL: "📥",
            FineTuningStatus.TRAINING: "🔄",
            FineTuningStatus.EVALUATING: "📊",
            FineTuningStatus.COMPLETED: "✅",
            FineTuningStatus.FAILED: "❌",
            FineTuningStatus.CANCELLED: "🚫"
        }.get(job.status, "❓")

        print(f"Status: {status_icon} {job.status.value.upper()}")
        print(f"Job ID: {job.job_id}")
        print(f"Model: {job.config.base_model_name}")
        print(f"Created: {job.created_at}")

        if job.started_at:
            duration = format_duration(job.started_at, job.completed_at)
            print(f"Duration: {duration}")

        if job.status == FineTuningStatus.TRAINING:
            print(f"\nProgress: Epoch {job.current_epoch}/{job.total_epochs}")
            if job.training_loss > 0:
                print(f"Training Loss: {job.training_loss:.4f}")

        if job.status == FineTuningStatus.COMPLETED:
            print(f"\nTraining Loss: {job.training_loss:.4f}")
            print(f"Best Model: {job.best_model_path}")

            if job.eval_metrics:
                print("\nEvaluation Metrics:")
                for metric, value in job.eval_metrics.items():
                    print(f"  {metric}: {value:.4f}")

        if job.error_message:
            print(f"\n❌ Error: {job.error_message}")

        # Show follow-up suggestions
        if job.status == FineTuningStatus.COMPLETED:
            print("\n💡 Next steps:")
            print(f"  • Evaluate: python fine_tuning_cli.py evaluate --job {job.job_id} --compare")
            print(f"  • Deploy: python fine_tuning_cli.py deploy --job {job.job_id}")

        return 0

    except Exception as e:
        print_error(str(e))
        logger.exception("Error getting job status")
        return 1


def cmd_list(args):
    """List all fine-tuning jobs"""
    print_header("Fine-Tuning Jobs")

    try:
        # Get all jobs
        jobs = EmbeddingFineTuner.list_jobs()

        if not jobs:
            print_info("No fine-tuning jobs found")
            return 0

        # Apply filters
        if args.status:
            jobs = [j for j in jobs if j.status.value == args.status]

        if args.model:
            jobs = [j for j in jobs if args.model in j.config.base_model_name]

        # Limit results
        if args.limit:
            jobs = jobs[:args.limit]

        # Prepare table data
        table_data = []
        for job in jobs:
            status_icon = {
                FineTuningStatus.COMPLETED: "✅",
                FineTuningStatus.TRAINING: "🔄",
                FineTuningStatus.FAILED: "❌",
                FineTuningStatus.CANCELLED: "🚫"
            }.get(job.status, "⏳")

            model_short = job.config.base_model_name.split('/')[-1]
            created = job.created_at.split('T')[0] if 'T' in job.created_at else job.created_at[:10]

            table_data.append([
                job.job_id[:8],
                f"{status_icon} {job.status.value}",
                model_short,
                job.config.workflow_id[:8] if job.config.workflow_id else "N/A",
                created
            ])

        # Print table
        headers = ["Job ID", "Status", "Model", "Workflow", "Created"]
        print(tabulate(table_data, headers=headers, tablefmt="grid"))
        print(f"\nTotal: {len(jobs)} jobs")

        return 0

    except Exception as e:
        print_error(str(e))
        logger.exception("Error listing jobs")
        return 1


def cmd_evaluate(args):
    """Evaluate a fine-tuned model"""
    print_header(f"Evaluating Job: {args.job}")

    try:
        # Load job
        job = EmbeddingFineTuner.load_job(args.job)

        if not job:
            print_error(f"Job {args.job} not found")
            return 1

        if job.status != FineTuningStatus.COMPLETED:
            print_error(f"Job is not completed (status: {job.status.value})")
            return 1

        if not job.best_model_path:
            print_error("Job has no best model saved")
            return 1

        # Get validation data path
        validation_path = args.validation_data or job.config.validation_data_path

        if not validation_path:
            print_error("No validation data available")
            return 1

        print_info(f"Model: {job.best_model_path}")
        print_info(f"Validation data: {validation_path}")
        print_info("\nEvaluating across Matryoshka dimensions...")

        # Evaluate
        results = evaluate_fine_tuned_model(
            model_path=job.best_model_path,
            validation_data_path=validation_path,
            matryoshka_dimensions=job.config.matryoshka_config.dimensions
        )

        # Display results
        print("\n" + "=" * 80)
        print("Evaluation Results".center(80))
        print("=" * 80 + "\n")

        table_data = []
        for dim, metrics in results.items():
            table_data.append([
                dim,
                f"{metrics.ndcg_at_10:.4f}",
                f"{metrics.mrr_at_10:.4f}",
                f"{metrics.accuracy_at_10:.4f}",
                f"{metrics.recall_at_10:.4f}"
            ])

        headers = ["Dimension", "NDCG@10", "MRR@10", "Acc@10", "Recall@10"]
        print(tabulate(table_data, headers=headers, tablefmt="grid"))

        # Compare with base model if requested
        if args.compare:
            print("\n" + "=" * 80)
            print("Comparison with Base Model".center(80))
            print("=" * 80 + "\n")

            print_info("Evaluating base model...")

            comparison = compare_models(
                base_model_path=job.config.base_model_name,
                finetuned_model_path=job.best_model_path,
                validation_data_path=validation_path,
                matryoshka_dimensions=job.config.matryoshka_config.dimensions,
                improvement_threshold=job.config.min_improvement_threshold
            )

            # Display comparison
            table_data = []
            for dim, improvement in comparison.improvements.items():
                base_val = improvement['base_ndcg']
                ft_val = improvement['finetuned_ndcg']
                abs_imp = improvement['absolute']
                pct_imp = improvement['percentage']

                table_data.append([
                    dim,
                    f"{base_val:.4f}",
                    f"{ft_val:.4f}",
                    f"{abs_imp:+.4f}",
                    f"{pct_imp:+.2f}%"
                ])

            headers = ["Dimension", "Base NDCG", "Fine-tuned NDCG", "Δ Absolute", "Δ Percentage"]
            print(tabulate(table_data, headers=headers, tablefmt="grid"))

            print(f"\nOverall improvement: {comparison.overall_improvement:+.4f}")
            print(f"Threshold ({comparison.threshold}): {'✓ PASSED' if comparison.meets_threshold else '✗ NOT MET'}")

        return 0

    except Exception as e:
        print_error(str(e))
        logger.exception("Error evaluating model")
        return 1


def cmd_deploy(args):
    """Deploy a fine-tuned model"""
    print_header(f"Deploying Job: {args.job}")

    try:
        # Load job
        job = EmbeddingFineTuner.load_job(args.job)

        if not job:
            print_error(f"Job {args.job} not found")
            return 1

        if job.status != FineTuningStatus.COMPLETED:
            print_error(f"Job is not completed (status: {job.status.value})")
            return 1

        if not job.best_model_path:
            print_error("Job has no best model saved")
            return 1

        # Generate model alias
        model_alias = args.alias
        if not model_alias:
            base_name = job.config.base_model_name.split('/')[-1]
            model_alias = f"{base_name}-ft"

        print_info(f"Model alias: {model_alias}")
        print_info(f"Model path: {job.best_model_path}")

        # Create deployment registry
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
            'job_id': job.job_id,
            'model_path': job.best_model_path,
            'base_model': job.config.base_model_name,
            'workflow_id': job.config.workflow_id,
            'chunking_method': job.config.chunking_method,
            'deployed_at': datetime.now().isoformat()
        }

        # Save registry
        with open(registry_path, 'w') as f:
            json.dump(registry, f, indent=2)

        print_success(f"Model deployed as '{model_alias}'")
        print_info(f"Registry updated: {registry_path}")

        print("\n💡 Usage in evaluation workflow:")
        print(f"  Use model alias '{model_alias}' in your evaluation configuration")

        return 0

    except Exception as e:
        print_error(str(e))
        logger.exception("Error deploying model")
        return 1


def cmd_models(args):
    """List supported models"""
    print_header("Supported Embedding Models")

    try:
        models = get_supported_models()

        table_data = []
        for model in models:
            table_data.append([
                model['short_name'],
                model['name'],
                model['embedding_dim'],
                model['description']
            ])

        headers = ["Alias", "Full Name", "Dim", "Description"]
        print(tabulate(table_data, headers=headers, tablefmt="grid"))

        print("\n💡 Use the alias or full name with --model parameter")

        return 0

    except Exception as e:
        print_error(str(e))
        return 1


# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser(
        description="Fine-Tuning CLI for Embedding Models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Start fine-tuning
  python fine_tuning_cli.py start --model gte-large --workflow abc123 --epochs 4

  # Check status
  python fine_tuning_cli.py status --job abc12345

  # List all jobs
  python fine_tuning_cli.py list --status completed

  # Evaluate and compare
  python fine_tuning_cli.py evaluate --job abc12345 --compare

  # Deploy model
  python fine_tuning_cli.py deploy --job abc12345 --alias my-custom-model

  # List supported models
  python fine_tuning_cli.py models
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Commands')

    # Start command
    parser_start = subparsers.add_parser('start', help='Start fine-tuning job')
    parser_start.add_argument('--model', '-m', required=True, help='Model name or alias (gte-large, bge-large, pubmedbert)')
    parser_start.add_argument('--workflow', '-w', required=True, help='Workflow ID with synthetic dataset')
    parser_start.add_argument('--chunking', '-c', help='Chunking method (semantic, recursive, propositional)')
    parser_start.add_argument('--epochs', '-e', type=int, default=4, help='Number of training epochs (default: 4)')
    parser_start.add_argument('--batch-size', '-b', type=int, help='Per-device batch size')
    parser_start.add_argument('--learning-rate', '-lr', type=float, help='Learning rate')
    parser_start.add_argument('--triplets', action='store_true', help='Use triplets format instead of positive pairs')
    parser_start.add_argument('--output-dir', '-o', help='Output directory for fine-tuned models')

    # Status command
    parser_status = subparsers.add_parser('status', help='Check job status')
    parser_status.add_argument('--job', '-j', required=True, help='Job ID')

    # List command
    parser_list = subparsers.add_parser('list', help='List all jobs')
    parser_list.add_argument('--status', '-s', help='Filter by status')
    parser_list.add_argument('--model', '-m', help='Filter by model name')
    parser_list.add_argument('--limit', '-l', type=int, help='Limit number of results')

    # Evaluate command
    parser_eval = subparsers.add_parser('evaluate', help='Evaluate fine-tuned model')
    parser_eval.add_argument('--job', '-j', required=True, help='Job ID')
    parser_eval.add_argument('--compare', '-c', action='store_true', help='Compare with base model')
    parser_eval.add_argument('--validation-data', '-v', help='Path to validation data')

    # Deploy command
    parser_deploy = subparsers.add_parser('deploy', help='Deploy fine-tuned model')
    parser_deploy.add_argument('--job', '-j', required=True, help='Job ID')
    parser_deploy.add_argument('--alias', '-a', help='Model alias (default: auto-generated)')

    # Models command
    parser_models = subparsers.add_parser('models', help='List supported models')

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 0

    # Execute command
    commands = {
        'start': cmd_start,
        'status': cmd_status,
        'list': cmd_list,
        'evaluate': cmd_evaluate,
        'deploy': cmd_deploy,
        'models': cmd_models
    }

    return commands[args.command](args)


if __name__ == '__main__':
    sys.exit(main())
