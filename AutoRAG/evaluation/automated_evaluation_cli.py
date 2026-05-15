#!/usr/bin/env python3
"""
CLI interface for automated RAG pipeline evaluation.

This script provides a command-line interface to run comprehensive evaluations
of RAG pipelines using the AutomatedEvaluationAgent.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.automated_evaluation_agent import AutomatedEvaluationAgent
from evaluation.config import EvaluationConfig

def setup_logging(verbose: bool = False):
    """Setup logging configuration"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('automated_evaluation.log')
        ]
    )

def load_synthetic_dataset(dataset_path: str) -> List[dict]:
    """Load synthetic dataset from file"""
    try:
        with open(dataset_path, 'r') as f:
            data = json.load(f)
        
        # Handle different dataset formats
        if isinstance(data, list):
            return data
        elif isinstance(data, dict) and 'questions' in data:
            return data['questions']
        else:
            raise ValueError(f"Unexpected dataset format in {dataset_path}")
            
    except Exception as e:
        print(f"Error loading dataset from {dataset_path}: {e}")
        sys.exit(1)

def progress_callback(message: str, progress: float):
    """Simple progress callback for CLI"""
    print(f"[{progress:.1%}] {message}")

def main():
    parser = argparse.ArgumentParser(
        description='Automated RAG Pipeline Evaluation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run comprehensive evaluation with default settings
  python automated_evaluation_cli.py --dataset synthetic_questions.json --workflow-id test_workflow

  # Run with custom test size and specific models
  python automated_evaluation_cli.py --dataset synthetic_questions.json --workflow-id test_workflow \\
    --test-size 0.2 --embedding-models gte-large bge-large

  # Run with specific chunking methods only
  python automated_evaluation_cli.py --dataset synthetic_questions.json --workflow-id test_workflow \\
    --chunking-methods recursive semantic

  # Generate report only from existing results
  python automated_evaluation_cli.py --results-file results.json --generate-report-only
        """
    )
    
    # Required arguments
    parser.add_argument('--dataset', 
                       help='Path to synthetic dataset JSON file')
    parser.add_argument('--workflow-id', 
                       help='Workflow identifier for results')
    
    # Optional arguments
    parser.add_argument('--test-size', type=float, default=0.3,
                       help='Proportion of questions for testing (default: 0.3)')
    parser.add_argument('--embedding-models', nargs='+',
                       help='Specific embedding models to evaluate (default: all)')
    parser.add_argument('--chunking-methods', nargs='+',
                       help='Specific chunking methods to evaluate (default: all)')
    parser.add_argument('--feature-combinations', nargs='+',
                       help='Specific feature combinations to evaluate (default: all)')
    parser.add_argument('--vector-db-path', default='./simple_vector_db',
                       help='Path to vector database (default: ./simple_vector_db)')
    parser.add_argument('--results-dir', default='./evaluation_results',
                       help='Directory for results (default: ./evaluation_results)')
    parser.add_argument('--output-report', 
                       help='Path for generated evaluation report')
    
    # Report generation only
    parser.add_argument('--results-file',
                       help='Path to existing evaluation results JSON file')
    parser.add_argument('--generate-report-only', action='store_true',
                       help='Generate report from existing results only')
    
    # Other options
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Enable verbose logging')
    parser.add_argument('--random-seed', type=int, default=42,
                       help='Random seed for reproducibility (default: 42)')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    
    # Validate arguments
    if args.generate_report_only:
        if not args.results_file:
            print("Error: --results-file is required when using --generate-report-only")
            sys.exit(1)
    else:
        if not args.dataset or not args.workflow_id:
            print("Error: --dataset and --workflow-id are required for evaluation")
            sys.exit(1)
    
    try:
        if args.generate_report_only:
            # Generate report from existing results
            logger.info(f"Loading existing results from {args.results_file}")
            with open(args.results_file, 'r') as f:
                results = json.load(f)
            
            agent = AutomatedEvaluationAgent(results_dir=args.results_dir)
            report_path = agent.generate_evaluation_report(
                results, 
                output_path=args.output_report
            )
            
            print(f"✅ Evaluation report generated: {report_path}")
            
        else:
            # Run comprehensive evaluation
            logger.info("Starting automated RAG pipeline evaluation")
            
            # Load synthetic dataset
            logger.info(f"Loading synthetic dataset from {args.dataset}")
            synthetic_questions = load_synthetic_dataset(args.dataset)
            logger.info(f"Loaded {len(synthetic_questions)} questions")
            
            # Create evaluation agent
            agent = AutomatedEvaluationAgent(
                vector_db_path=args.vector_db_path,
                results_dir=args.results_dir
            )
            
            # Override default configurations if specified
            if args.embedding_models:
                agent.embedding_models = args.embedding_models
            if args.chunking_methods:
                agent.chunking_methods = args.chunking_methods
            if args.feature_combinations:
                # Parse feature combinations from command line
                feature_combinations = []
                for combo in args.feature_combinations:
                    if combo.lower() == 'none' or combo.lower() == 'baseline':
                        feature_combinations.append([])
                    else:
                        features = combo.split(',')
                        feature_combinations.append([f.strip() for f in features])
                agent.feature_combinations = feature_combinations
            
            # Run evaluation
            logger.info("Running comprehensive evaluation...")
            results = agent.run_comprehensive_evaluation(
                workflow_id=args.workflow_id,
                synthetic_questions=synthetic_questions,
                test_size=args.test_size,
                embedding_models=args.embedding_models,
                chunking_methods=args.chunking_methods,
                feature_combinations=agent.feature_combinations,
                progress_callback=progress_callback
            )
            
            # Generate report
            logger.info("Generating evaluation report...")
            report_path = agent.generate_evaluation_report(
                results,
                output_path=args.output_report
            )
            
            print(f"✅ Comprehensive evaluation complete!")
            print(f"📊 Results saved to: {results.get('results_file', 'N/A')}")
            print(f"📋 Report generated: {report_path}")
            
            # Print summary
            analysis = results.get('analysis', {})
            summary = analysis.get('summary', {})
            print(f"\n📈 Summary:")
            print(f"   - Total configurations: {summary.get('total_configurations', 0)}")
            print(f"   - Successful evaluations: {summary.get('successful_configurations', 0)}")
            print(f"   - Success rate: {summary.get('success_rate', 0):.1%}")
            
            # Print best configuration
            best_configs = analysis.get('best_configurations', {})
            if 'answer_relevancy_avg' in best_configs:
                best = best_configs['answer_relevancy_avg']
                print(f"\n🏆 Best overall configuration:")
                print(f"   - Model: {best.get('embedding_model', 'N/A')}")
                print(f"   - Chunking: {best.get('chunking_method', 'N/A')}")
                print(f"   - Features: {best.get('features', 'N/A')}")
                print(f"   - Score: {best.get('score', 0):.2f}")
    
    except KeyboardInterrupt:
        print("\n⚠️  Evaluation interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        print(f"❌ Evaluation failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
