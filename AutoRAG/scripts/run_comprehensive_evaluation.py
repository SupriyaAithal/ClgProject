#!/usr/bin/env python3
"""
Comprehensive Evaluation Runner - Complete notebook-style evaluation pipeline

This script runs the complete evaluation pipeline that was originally implemented
in the 2_pre-to-evaluation-steps.ipynb notebook, now fully integrated into the
model comparison workflow.

Features integrated from the notebook:
- Multiple embedding models × chunk types × feature combinations
- Embedding-based and LLM-based precision evaluation
- Enhanced exact match scoring
- Comprehensive metrics collection
- Advanced visualizations (heatmaps, correlation analysis)
- Statistical reporting

Usage:
    python run_comprehensive_evaluation.py
    python run_comprehensive_evaluation.py --evaluation-set path/to/evaluation.json
    python run_comprehensive_evaluation.py --quick-test
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import List, Dict, Any

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent))

from evaluation.comprehensive_evaluator import ComprehensiveEvaluator, run_notebook_evaluation_pipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_sample_evaluation_set() -> List[Dict[str, Any]]:
    """
    Create a sample evaluation set for testing
    
    Returns:
        List of evaluation questions and answers
    """
    return [
        {
            "question": "What are the main symptoms of laryngeal cancer?",
            "answer": "The main symptoms of laryngeal cancer include persistent hoarseness, difficulty swallowing (dysphagia), persistent cough, throat pain, ear pain, and a lump in the neck. Voice changes are often the earliest and most common symptom."
        },
        {
            "question": "What are the risk factors for developing laryngeal cancer?",
            "answer": "The primary risk factors for laryngeal cancer include smoking tobacco, excessive alcohol consumption, HPV infection, occupational exposure to certain chemicals like asbestos, and gastroesophageal reflux disease (GERD)."
        },
        {
            "question": "What are the treatment options for early-stage laryngeal cancer?",
            "answer": "Treatment options for early-stage laryngeal cancer include radiation therapy, endoscopic laser surgery, partial laryngectomy, and voice-sparing surgical procedures. The choice depends on tumor location, size, and patient factors."
        },
        {
            "question": "What staging system is used for laryngeal cancer?",
            "answer": "Laryngeal cancer is staged using the TNM staging system developed by the American Joint Committee on Cancer (AJCC), which evaluates tumor size and extent (T), lymph node involvement (N), and distant metastases (M)."
        },
        {
            "question": "What is the role of chemotherapy in laryngeal cancer treatment?",
            "answer": "Chemotherapy in laryngeal cancer is primarily used in combination with radiation therapy for organ preservation protocols, as neoadjuvant therapy to shrink tumors, or for treating advanced or metastatic disease."
        },
        {
            "question": "How is speech rehabilitation managed after laryngectomy?",
            "answer": "Speech rehabilitation after laryngectomy includes several options: tracheoesophageal puncture with voice prosthesis, esophageal speech training, and electrolarynx devices. Voice prosthesis is often the preferred method for voice restoration."
        },
        {
            "question": "What are the complications of radiation therapy for laryngeal cancer?",
            "answer": "Complications of radiation therapy for laryngeal cancer include acute effects like mucositis and dysphagia, and late effects such as xerostomia, fibrosis, laryngeal edema, and increased risk of aspiration."
        },
        {
            "question": "When is total laryngectomy indicated for laryngeal cancer?",
            "answer": "Total laryngectomy is indicated for advanced laryngeal cancers that cannot be treated with voice-preserving approaches, recurrent disease after radiation therapy, or when organ preservation protocols have failed."
        },
        {
            "question": "What follow-up care is required after laryngeal cancer treatment?",
            "answer": "Follow-up care includes regular physical examinations, endoscopic evaluations, imaging studies when indicated, speech and swallowing assessments, nutritional monitoring, and surveillance for second primary cancers."
        },
        {
            "question": "How does HPV infection relate to laryngeal cancer?",
            "answer": "HPV infection, particularly high-risk types like HPV-16 and HPV-18, is associated with laryngeal cancer development, though less frequently than in oropharyngeal cancers. HPV-positive laryngeal cancers may have different treatment responses."
        }
    ]


def run_quick_test():
    """Run a quick test with limited models and features"""
    logger.info("Running quick test evaluation...")
    
    # Create sample evaluation set
    evaluation_set = create_sample_evaluation_set()
    
    # Save sample evaluation set
    sample_path = Path("sample_evaluation_set.json")
    with open(sample_path, 'w') as f:
        json.dump(evaluation_set, f, indent=2)
    
    # Run quick evaluation
    results = run_notebook_evaluation_pipeline(
        evaluation_set_path=str(sample_path),
        workflow_id="quick_test_evaluation",
        embedding_models=["neuml/pubmedbert-base-embeddings"],
        chunk_types=["semantic"],
        feature_combinations=[
            [],  # baseline
            ["reranker"]
        ],
        create_visualizations=True
    )
    
    # Print results summary
    if results.get("evaluation_completed"):
        logger.info("✅ Quick test completed successfully!")
        summary = results.get("evaluation_summary", [])
        logger.info(f"📊 Evaluated {len(summary)} model configurations")
        
        if summary:
            best_model = max(summary, key=lambda x: x.get("average_score", 0))
            logger.info(f"🥇 Best performing model: {best_model['model_name']}")
            logger.info(f"   Average score: {best_model.get('average_score', 0):.3f}")
            logger.info(f"   Precision LLM: {best_model.get('precision_llm', 0):.3f}")
            logger.info(f"   Answer relevancy: {best_model.get('answer_relevancy', 0):.3f}")
            logger.info(f"   Faithfulness: {best_model.get('faithfulness', 0):.3f}")
        
        viz = results.get("visualizations", {})
        if viz.get("visualization_complete"):
            logger.info("📈 Visualizations created successfully")
        
        # Clean up
        if sample_path.exists():
            sample_path.unlink()
            
    else:
        logger.error(f"❌ Quick test failed: {results.get('error', 'Unknown error')}")


def run_full_evaluation(evaluation_set_path: str, 
                       workflow_id: str = None,
                       embedding_models: List[str] = None,
                       chunk_types: List[str] = None,
                       feature_combinations: List[List[str]] = None):
    """Run full evaluation pipeline exactly as in the notebook"""
    
    # Use notebook defaults if not specified
    if embedding_models is None:
        embedding_models = [
            "Alibaba-NLP/gte-large-en-v1.5",
            "BAAI/bge-large-en-v1.5",
            "neuml/pubmedbert-base-embeddings"
        ]
    
    if chunk_types is None:
        chunk_types = ["recursive", "semantic", "propositional"]
    
    if feature_combinations is None:
        feature_combinations = [
            [],  # baseline
            ["reranker"],
            ["q_expansion"],
            ["q_hyde"],
            ["q_hyde", "reranker"],
            ["q_expansion", "reranker"]
        ]
    
    # Generate workflow ID if not provided
    if workflow_id is None:
        workflow_id = f"comprehensive_eval_{int(time.time())}"
    
    logger.info("🚀 Starting comprehensive evaluation pipeline")
    logger.info(f"📂 Evaluation set: {evaluation_set_path}")
    logger.info(f"🔬 Models: {len(embedding_models)}")
    logger.info(f"🧩 Chunk types: {len(chunk_types)}")
    logger.info(f"⚙️  Feature combinations: {len(feature_combinations)}")
    logger.info(f"📊 Total combinations: {len(embedding_models) * len(chunk_types) * len(feature_combinations)}")
    
    # Run evaluation
    start_time = time.time()
    
    results = run_notebook_evaluation_pipeline(
        evaluation_set_path=evaluation_set_path,
        workflow_id=workflow_id,
        embedding_models=embedding_models,
        chunk_types=chunk_types,
        feature_combinations=feature_combinations,
        create_visualizations=True
    )
    
    duration = time.time() - start_time
    
    # Print results
    if results.get("evaluation_completed"):
        logger.info("✅ Comprehensive evaluation completed successfully!")
        logger.info(f"⏱️  Total duration: {duration:.1f} seconds ({duration/60:.1f} minutes)")
        
        summary = results.get("evaluation_summary", [])
        logger.info(f"📊 Evaluated {len(summary)} model configurations")
        
        if summary:
            # Top 3 performers
            top_3 = sorted(summary, key=lambda x: x.get("average_score", 0), reverse=True)[:3]
            
            logger.info("🏆 Top 3 performing models:")
            for i, model in enumerate(top_3, 1):
                logger.info(f"   {i}. {model['model_name']}")
                logger.info(f"      Average score: {model.get('average_score', 0):.3f}")
                logger.info(f"      Hit rate 5 LLM: {model.get('hit_rate_5_llm', 0):.3f}")
                logger.info(f"      Answer relevancy: {model.get('answer_relevancy', 0):.3f}")
                logger.info(f"      Faithfulness: {model.get('faithfulness', 0):.3f}")
        
        viz = results.get("visualizations", {})
        if viz.get("visualization_complete"):
            logger.info("📈 All visualizations created successfully")
            logger.info("   - Comprehensive heatmap")
            logger.info("   - Per-question heatmaps")
            logger.info("   - Correlation analysis")
            logger.info("   - Performance comparison chart")
            logger.info("   - Statistical report")
        
        logger.info(f"💾 Results saved in ./results/ directory")
        logger.info(f"🔍 Workflow ID: {workflow_id}")
        
    else:
        logger.error(f"❌ Evaluation failed: {results.get('error', 'Unknown error')}")
        return False
    
    return True


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Run comprehensive evaluation pipeline from the notebook",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick test with limited models
  python run_comprehensive_evaluation.py --quick-test
  
  # Full evaluation with custom dataset
  python run_comprehensive_evaluation.py --evaluation-set evaluation_questions.json
  
  # Custom model selection
  python run_comprehensive_evaluation.py --evaluation-set data.json --models pubmedbert gte
  
  # Custom features
  python run_comprehensive_evaluation.py --evaluation-set data.json --features baseline reranker
        """
    )
    
    parser.add_argument(
        "--evaluation-set", 
        type=str,
        help="Path to JSON file containing evaluation questions and answers"
    )
    
    parser.add_argument(
        "--quick-test", 
        action="store_true",
        help="Run quick test with limited models and features"
    )
    
    parser.add_argument(
        "--workflow-id", 
        type=str,
        help="Unique identifier for this evaluation run"
    )
    
    parser.add_argument(
        "--models", 
        nargs="+",
        choices=["pubmedbert", "gte", "bge", "all"],
        help="Embedding models to evaluate"
    )
    
    parser.add_argument(
        "--chunks", 
        nargs="+",
        choices=["recursive", "semantic", "propositional", "all"],
        help="Chunk types to evaluate"
    )
    
    parser.add_argument(
        "--features",
        nargs="+", 
        choices=["baseline", "reranker", "q_expansion", "q_hyde", "all"],
        help="Feature combinations to test"
    )
    
    args = parser.parse_args()
    
    # Quick test mode
    if args.quick_test:
        run_quick_test()
        return
    
    # Check if evaluation set is provided
    if not args.evaluation_set:
        logger.error("❌ Please provide --evaluation-set path or use --quick-test")
        parser.print_help()
        return
    
    # Validate evaluation set exists
    if not Path(args.evaluation_set).exists():
        logger.error(f"❌ Evaluation set not found: {args.evaluation_set}")
        return
    
    # Parse model selection
    embedding_models = None
    if args.models:
        model_map = {
            "pubmedbert": "neuml/pubmedbert-base-embeddings",
            "gte": "Alibaba-NLP/gte-large-en-v1.5",
            "bge": "BAAI/bge-large-en-v1.5"
        }
        
        if "all" in args.models:
            embedding_models = list(model_map.values())
        else:
            embedding_models = [model_map[m] for m in args.models]
    
    # Parse chunk selection
    chunk_types = None
    if args.chunks:
        if "all" in args.chunks:
            chunk_types = ["recursive", "semantic", "propositional"]
        else:
            chunk_types = args.chunks
    
    # Parse feature selection  
    feature_combinations = None
    if args.features:
        feature_map = {
            "baseline": [],
            "reranker": ["reranker"],
            "q_expansion": ["q_expansion"],
            "q_hyde": ["q_hyde"]
        }
        
        if "all" in args.features:
            feature_combinations = [
                [],
                ["reranker"],
                ["q_expansion"],
                ["q_hyde"],
                ["q_hyde", "reranker"],
                ["q_expansion", "reranker"]
            ]
        else:
            feature_combinations = [feature_map[f] for f in args.features]
    
    # Run evaluation
    success = run_full_evaluation(
        evaluation_set_path=args.evaluation_set,
        workflow_id=args.workflow_id,
        embedding_models=embedding_models,
        chunk_types=chunk_types,
        feature_combinations=feature_combinations
    )
    
    if success:
        logger.info("🎉 Evaluation pipeline completed successfully!")
    else:
        logger.error("💥 Evaluation pipeline failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()