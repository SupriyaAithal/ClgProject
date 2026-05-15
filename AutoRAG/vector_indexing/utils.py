"""
Vector Indexing Utilities
Helper functions for vector indexing evaluation and management.
"""

import numpy as np
import time
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

from .config import VectorIndexingTechnology, VectorIndexingEvaluationConfig
from .evaluator import run_vector_indexing_evaluation

logger = logging.getLogger(__name__)

def create_test_documents(num_docs: int = 1000, 
                         dimension: int = 512,
                         include_metadata: bool = True) -> List[Dict[str, Any]]:
    """
    Create test documents for vector indexing evaluation.
    
    Args:
        num_docs: Number of documents to create
        dimension: Vector dimension
        include_metadata: Whether to include rich metadata
        
    Returns:
        List of test documents with vectors and metadata
    """
    logger.info(f"Creating {num_docs} test documents with {dimension} dimensions...")
    
    documents = []
    for i in range(num_docs):
        # Create random vector
        vector = np.random.randn(dimension).astype(np.float32)
        # Normalize for cosine similarity
        vector = vector / np.linalg.norm(vector)
        
        # Create document
        doc = {
            'id': f"test_doc_{i}",
            'vector': vector.tolist(),  # Convert to list for JSON serialization
        }
        
        if include_metadata:
            doc['metadata'] = {
                "content": f"This is test document {i} for vector indexing evaluation.",
                "category": f"category_{i % 5}",
                "type": "test",
                "index": i,
                "timestamp": time.time(),
                "source": "synthetic_generation"
            }
        
        documents.append(doc)
    
    logger.info(f"✅ Created {len(documents)} test documents")
    return documents

def run_quick_evaluation(num_test_docs: int = 1000,
                        test_dimensions: Optional[List[int]] = None,
                        technologies: Optional[List[VectorIndexingTechnology]] = None,
                        output_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Run a quick vector indexing evaluation with synthetic data.
    
    Args:
        num_test_docs: Number of test documents to generate
        test_dimensions: Vector dimensions to test (default: [512])
        technologies: Technologies to evaluate (default: available ones)
        output_dir: Output directory for results
        
    Returns:
        Evaluation results
    """
    logger.info("🚀 Starting quick vector indexing evaluation")
    
    # Set defaults
    if test_dimensions is None:
        test_dimensions = [512]
    
    # Create configuration for quick evaluation
    config = VectorIndexingEvaluationConfig(
        technologies_to_evaluate=technologies or [
            VectorIndexingTechnology.CHROMADB,
            VectorIndexingTechnology.FAISS
        ],
        test_vector_counts=[min(500, num_test_docs), num_test_docs],
        test_dimensions=test_dimensions,
        num_evaluation_runs=1,  # Quick single run
        evaluation_timeout_minutes=10,
        results_dir=output_dir or "./quick_vector_evaluation"
    )
    
    # Generate test documents for the largest dimension
    max_dimension = max(test_dimensions)
    test_documents = create_test_documents(
        num_docs=num_test_docs,
        dimension=max_dimension,
        include_metadata=True
    )
    
    # If we need multiple dimensions, create additional documents
    if len(test_dimensions) > 1:
        for dim in test_dimensions:
            if dim != max_dimension:
                additional_docs = create_test_documents(
                    num_docs=num_test_docs,
                    dimension=dim,
                    include_metadata=True
                )
                test_documents.extend(additional_docs)
    
    # Run evaluation
    results = run_vector_indexing_evaluation(
        test_documents=test_documents,
        technologies=config.technologies_to_evaluate,
        output_dir=config.results_dir
    )
    
    logger.info("✅ Quick evaluation completed")
    return results

def compare_technologies(technology_results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compare vector indexing technologies and provide recommendations.
    
    Args:
        technology_results: Results from vector indexing evaluation
        
    Returns:
        Comparison analysis with recommendations
    """
    if "performance_comparison" not in technology_results:
        return {"error": "Invalid results format"}
    
    comparison = {
        "fastest_indexing": None,
        "fastest_search": None,
        "most_accurate": None,
        "most_memory_efficient": None,
        "best_overall": None,
        "recommendations": {}
    }
    
    perf_data = technology_results["performance_comparison"]
    quality_data = technology_results.get("quality_comparison", {})
    
    if not perf_data:
        return comparison
    
    # Find best performers
    technologies = list(perf_data.keys())
    
    # Fastest indexing
    indexing_times = {tech: data["avg_indexing_time"] for tech, data in perf_data.items()}
    if indexing_times:
        fastest_indexing = min(indexing_times.items(), key=lambda x: x[1])
        comparison["fastest_indexing"] = {
            "technology": fastest_indexing[0],
            "time_seconds": fastest_indexing[1]
        }
    
    # Fastest search
    search_times = {tech: data["avg_search_latency"] for tech, data in perf_data.items()}
    if search_times:
        fastest_search = min(search_times.items(), key=lambda x: x[1])
        comparison["fastest_search"] = {
            "technology": fastest_search[0],
            "latency_ms": fastest_search[1]
        }
    
    # Most accurate
    if quality_data:
        accuracies = {tech: data["avg_accuracy"] for tech, data in quality_data.items()}
        if accuracies:
            most_accurate = max(accuracies.items(), key=lambda x: x[1])
            comparison["most_accurate"] = {
                "technology": most_accurate[0],
                "accuracy": most_accurate[1]
            }
    
    # Most memory efficient
    memory_usage = {tech: data["avg_memory_usage"] for tech, data in perf_data.items()}
    if memory_usage:
        most_efficient = min(memory_usage.items(), key=lambda x: x[1])
        comparison["most_memory_efficient"] = {
            "technology": most_efficient[0],
            "memory_mb": most_efficient[1]
        }
    
    # Best overall (from existing analysis)
    if "best_performers" in technology_results and "overall" in technology_results["best_performers"]:
        best_overall = technology_results["best_performers"]["overall"]
        comparison["best_overall"] = best_overall
    
    # Copy recommendations
    if "recommendations" in technology_results:
        comparison["recommendations"] = technology_results["recommendations"]
    
    return comparison

def validate_test_documents(documents: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Validate test documents for vector indexing evaluation.
    
    Args:
        documents: List of documents to validate
        
    Returns:
        Validation results with errors and warnings
    """
    validation = {
        "is_valid": True,
        "errors": [],
        "warnings": [],
        "statistics": {
            "total_documents": len(documents),
            "documents_with_vectors": 0,
            "vector_dimensions": set(),
            "documents_with_metadata": 0
        }
    }
    
    if not documents:
        validation["is_valid"] = False
        validation["errors"].append("No documents provided")
        return validation
    
    for i, doc in enumerate(documents):
        # Check for required fields
        if 'id' not in doc:
            validation["warnings"].append(f"Document {i} missing 'id' field")
        
        # Check vector
        if 'vector' in doc:
            validation["statistics"]["documents_with_vectors"] += 1
            try:
                vector = np.array(doc['vector'])
                validation["statistics"]["vector_dimensions"].add(vector.shape[0])
                
                # Check vector normalization
                norm = np.linalg.norm(vector)
                if abs(norm - 1.0) > 0.1:
                    validation["warnings"].append(f"Document {i} vector not normalized (norm: {norm:.3f})")
                    
            except Exception as e:
                validation["errors"].append(f"Document {i} has invalid vector: {e}")
        else:
            validation["warnings"].append(f"Document {i} missing 'vector' field")
        
        # Check metadata
        if 'metadata' in doc:
            validation["statistics"]["documents_with_metadata"] += 1
    
    # Additional validations
    if validation["statistics"]["documents_with_vectors"] < len(documents) * 0.5:
        validation["warnings"].append("Less than 50% of documents have vectors")
    
    if len(validation["statistics"]["vector_dimensions"]) > 3:
        validation["warnings"].append("Many different vector dimensions detected - may slow evaluation")
    
    # Convert set to list for JSON serialization
    validation["statistics"]["vector_dimensions"] = list(validation["statistics"]["vector_dimensions"])
    
    return validation

def generate_evaluation_report(results: Dict[str, Any], 
                             output_file: Optional[str] = None) -> str:
    """
    Generate a human-readable evaluation report.
    
    Args:
        results: Evaluation results from vector indexing evaluation
        output_file: Optional file to save the report
        
    Returns:
        Report as string
    """
    report_lines = [
        "# Vector Indexing Technology Evaluation Report",
        f"Generated: {results['summary']['evaluation_timestamp']}",
        "",
        "## Executive Summary",
        f"- **Technologies Evaluated**: {len(results['summary']['technologies_tested'])}",
        f"- **Total Benchmarks**: {results['summary']['total_evaluations']}",
        ""
    ]
    
    # Best performers section
    if results.get("best_performers", {}).get("overall"):
        best = results["best_performers"]["overall"]
        report_lines.extend([
            "## Best Performer",
            f"**{best['technology']}** achieved the highest overall score of {best['score']:.3f}",
            ""
        ])
    
    # Performance comparison
    if results.get("performance_comparison"):
        report_lines.extend([
            "## Performance Comparison",
            "| Technology | Avg Indexing Time (s) | Avg Search Latency (ms) | Avg Memory (MB) |",
            "|------------|----------------------|------------------------|-----------------|"
        ])
        
        for tech, metrics in results["performance_comparison"].items():
            report_lines.append(
                f"| {tech} | {metrics['avg_indexing_time']:.2f} | "
                f"{metrics['avg_search_latency']:.2f} | {metrics['avg_memory_usage']:.1f} |"
            )
        
        report_lines.append("")
    
    # Quality comparison
    if results.get("quality_comparison"):
        report_lines.extend([
            "## Quality Comparison",
            "| Technology | Avg Accuracy | Avg Consistency | Recall@5 | Recall@10 |",
            "|------------|--------------|-----------------|----------|-----------|"
        ])
        
        for tech, metrics in results["quality_comparison"].items():
            report_lines.append(
                f"| {tech} | {metrics['avg_accuracy']:.3f} | "
                f"{metrics['avg_consistency']:.3f} | {metrics['avg_recall_at_5']:.3f} | "
                f"{metrics['avg_recall_at_10']:.3f} |"
            )
        
        report_lines.append("")
    
    # Recommendations
    if results.get("recommendations"):
        report_lines.extend([
            "## Recommendations",
            ""
        ])
        
        for tech, recommendation in results["recommendations"].items():
            report_lines.extend([
                f"### {tech}",
                recommendation,
                ""
            ])
    
    report_text = '\n'.join(report_lines)
    
    # Save to file if specified
    if output_file:
        with open(output_file, 'w') as f:
            f.write(report_text)
        logger.info(f"Report saved to {output_file}")
    
    return report_text