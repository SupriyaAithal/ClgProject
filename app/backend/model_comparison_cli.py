#!/usr/bin/env python3
"""
Command-line interface for the model comparison workflow.
Provides an easy way to run model comparisons from the terminal.
"""

import argparse
import json
import sys
import os
from pathlib import Path
from typing import List, Dict, Any
import logging

# Add the parent directory to the path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_comparison.workflow_orchestrator import ModelComparisonWorkflow
from model_comparison.base_evaluator import ModelInfo

def setup_logging(verbose: bool = False):
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )

def load_documents_from_directory(directory: str) -> List[Dict[str, Any]]:
    """Load documents from a directory."""
    documents = []
    dir_path = Path(directory)
    
    if not dir_path.exists():
        print(f"Directory {directory} does not exist!")
        return documents
    
    for file_path in dir_path.rglob('*'):
        if file_path.is_file() and file_path.suffix.lower() in ['.txt', '.json', '.pdf']:
            try:
                if file_path.suffix.lower() == '.json':
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        if isinstance(data, list):
                            documents.extend(data)
                        else:
                            documents.append(data)
                elif file_path.suffix.lower() == '.txt':
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                        documents.append({
                            'title': file_path.name,
                            'content': content,
                            'source': 'file_upload',
                            'file_path': str(file_path)
                        })
                print(f"Loaded document: {file_path.name}")
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
    
    return documents

def get_available_models() -> List[str]:
    """Get list of available models for comparison."""
    return [
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/all-mpnet-base-v2", 
        "BAAI/bge-large-en-v1.5",
        "BAAI/bge-base-en-v1.5",
        "Alibaba-NLP/gte-large-en-v1.5",
        "Alibaba-NLP/gte-base-en-v1.5",
        "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
        "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
    ]

def run_workflow(args):
    """Run the model comparison workflow."""
    print("🚀 Starting Model Comparison Workflow")
    print("=" * 50)
    
    # Setup logging
    setup_logging(args.verbose)
    
    # Load documents if directory provided
    uploaded_documents = []
    if args.documents_dir:
        print(f"📁 Loading documents from: {args.documents_dir}")
        uploaded_documents = load_documents_from_directory(args.documents_dir)
        print(f"📄 Loaded {len(uploaded_documents)} documents")
    
    # Prepare configuration
    config = {
        'pubmed_email': args.pubmed_email,
        'pubmed_api_key': args.pubmed_api_key,
        'workflow_dir': args.output_dir,
        'fine_tuning_epochs': args.fine_tuning_epochs,
        'fine_tuning_batch_size': args.fine_tuning_batch_size
    }
    
    # Create workflow
    workflow = ModelComparisonWorkflow(config)
    
    print(f"🎯 Topic: {args.topic}")
    print(f"🤖 Models to compare: {', '.join(args.models)}")
    print(f"📊 Max documents: {args.max_documents}")
    print(f"🔬 PubMed supplement: {args.pubmed_supplement}")
    print(f"🎛️  Fine-tuning: {args.fine_tune}")
    print()
    
    try:
        # Run the workflow
        results = workflow.run_complete_workflow(
            topic=args.topic,
            base_models=args.models,
            uploaded_documents=uploaded_documents if uploaded_documents else None,
            pubmed_supplement=args.pubmed_supplement,
            fine_tune_models=args.fine_tune,
            max_documents=args.max_documents
        )
        
        # Display results
        print("\n" + "=" * 50)
        print("📊 WORKFLOW RESULTS")
        print("=" * 50)
        
        if results.get('status') == 'completed':
            print("✅ Workflow completed successfully!")
            
            # Corpus info
            corpus_info = results.get('corpus_info', {})
            print(f"📚 Corpus: {corpus_info.get('document_count', 0)} documents")
            
            # Best model
            best_model = results.get('best_model', {})
            if best_model:
                print(f"🏆 Best Model: {best_model.get('name', 'Unknown')}")
                print(f"📈 Overall Score: {best_model.get('overall_score', 0):.3f}")
            
            # Evaluation results
            eval_results = results.get('evaluation_results', [])
            if eval_results:
                print("\n📋 Model Rankings:")
                for i, result in enumerate(sorted(eval_results, 
                                                key=lambda x: x.metrics.overall_score, 
                                                reverse=True), 1):
                    print(f"{i}. {result.model_info.name}: {result.metrics.overall_score:.3f}")
            
            # Reports
            reports = results.get('reports', {})
            if reports:
                print(f"\n📄 Reports saved to: {args.output_dir}")
                for report_type, path in reports.items():
                    print(f"   - {report_type}: {path}")
            
        else:
            print("❌ Workflow failed!")
            if 'error' in results:
                print(f"Error: {results['error']}")
        
        # Save results to JSON
        results_file = Path(args.output_dir) / 'workflow_results.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n💾 Complete results saved to: {results_file}")
        
    except Exception as e:
        print(f"❌ Workflow failed with error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)

def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="Model Comparison Workflow CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic comparison with PubMed documents
  python model_comparison_cli.py --topic "cancer immunotherapy" --models "BAAI/bge-large-en-v1.5" "Alibaba-NLP/gte-large-en-v1.5"
  
  # With custom documents
  python model_comparison_cli.py --topic "diabetes treatment" --documents-dir ./my_documents --models "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract"
  
  # Full comparison with fine-tuning
  python model_comparison_cli.py --topic "COVID-19 vaccines" --fine-tune --max-documents 2000 --output-dir ./results
        """
    )
    
    # Required arguments
    parser.add_argument('--topic', required=True,
                       help='Research topic for corpus generation')
    parser.add_argument('--models', nargs='+', required=True,
                       help='List of models to compare')
    
    # Optional arguments
    parser.add_argument('--documents-dir', 
                       help='Directory containing documents to upload')
    parser.add_argument('--output-dir', default='./model_comparison_results',
                       help='Output directory for results (default: ./model_comparison_results)')
    parser.add_argument('--max-documents', type=int, default=1000,
                       help='Maximum number of documents in corpus (default: 1000)')
    parser.add_argument('--pubmed-supplement', action='store_true', default=True,
                       help='Supplement with PubMed documents (default: True)')
    parser.add_argument('--no-pubmed-supplement', dest='pubmed_supplement', action='store_false',
                       help='Disable PubMed supplementation')
    parser.add_argument('--fine-tune', action='store_true', default=False,
                       help='Enable model fine-tuning')
    parser.add_argument('--fine-tuning-epochs', type=int, default=3,
                       help='Number of fine-tuning epochs (default: 3)')
    parser.add_argument('--fine-tuning-batch-size', type=int, default=16,
                       help='Fine-tuning batch size (default: 16)')
    parser.add_argument('--pubmed-email',
                       help='Email for PubMed API (recommended for higher rate limits)')
    parser.add_argument('--pubmed-api-key',
                       help='PubMed API key (optional, for higher rate limits)')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Enable verbose logging')
    parser.add_argument('--list-models', action='store_true',
                       help='List available models and exit')
    
    args = parser.parse_args()
    
    # Handle list models
    if args.list_models:
        print("Available models for comparison:")
        for model in get_available_models():
            print(f"  - {model}")
        sys.exit(0)
    
    # Validate models
    available_models = get_available_models()
    for model in args.models:
        if model not in available_models:
            print(f"Warning: Model '{model}' is not in the recommended list.")
            print("Available models:")
            for available in available_models:
                print(f"  - {available}")
            print()
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Run workflow
    run_workflow(args)

if __name__ == '__main__':
    main() 