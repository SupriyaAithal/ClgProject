"""
Vector Indexing Evaluator
Specialized evaluator that focuses specifically on comparing vector indexing technologies.
"""

import logging
import time
import json
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from datetime import datetime

import sys
import os
from pathlib import Path

# Add parent directory to path for imports
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

try:
    # Try relative imports first (more specific, less likely to conflict)
    from ..config import (
        VectorIndexingConfig,
        VectorIndexingEvaluationConfig,
        VectorIndexingTechnology,
        default_config_manager
    )
    from ..adaptive_vector_index_manager import (
        AdaptiveVectorIndexManager,
        VectorDocument,
        IndexConfiguration,
        IndexTechnology
    )
    from .monitoring import EvaluationMonitor, time_metric
    from ..utils.logging import get_logger
except ImportError as e1:
    # Fallback for absolute imports when run as script
    try:
        from config import (
            VectorIndexingConfig,
            VectorIndexingEvaluationConfig,
            VectorIndexingTechnology,
            default_config_manager
        )
        from adaptive_vector_index_manager import (
            AdaptiveVectorIndexManager,
            VectorDocument,
            IndexConfiguration,
            IndexTechnology
        )
        from evaluation.monitoring import EvaluationMonitor, time_metric
        from utils.logging import get_logger
    except ImportError as e2:
        raise ImportError(f"Could not import required modules. Relative import error: {e1}. Absolute import error: {e2}")

logger = get_logger(__name__)

@dataclass
class VectorIndexingBenchmark:
    """Benchmark results for a vector indexing technology."""
    technology: str
    configuration: Dict[str, Any]
    test_parameters: Dict[str, Any]
    
    # Performance metrics
    indexing_time_seconds: float
    search_latency_ms: float
    throughput_ops_per_second: float
    memory_usage_mb: float
    
    # Quality metrics
    search_accuracy: float
    consistency_score: float
    recall_at_k: Dict[int, float]  # recall@5, recall@10, recall@20
    
    # Scalability metrics
    scalability_score: float
    performance_degradation: float
    
    # Overall score
    overall_score: float
    
    # Additional metadata
    timestamp: float
    test_duration_seconds: float
    errors: List[str]
    warnings: List[str]

class VectorIndexingEvaluator:
    """
    Evaluates and compares vector indexing technologies.
    
    This evaluator focuses specifically on vector indexing performance,
    separated from embedding models and chunking strategies.
    """
    
    def __init__(self, 
                 evaluation_config: Optional[VectorIndexingEvaluationConfig] = None,
                 output_dir: str = "./vector_indexing_evaluation"):
        """Initialize the vector indexing evaluator."""
        self.config = evaluation_config or default_config_manager.load_evaluation_config()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.manager = AdaptiveVectorIndexManager()
        self.monitor = None
        
        # Store evaluation results
        self.evaluation_results: List[VectorIndexingBenchmark] = []
        
        logger.info(f"Vector Indexing Evaluator initialized with {len(self.config.technologies_to_evaluate)} technologies")
    
    @time_metric("vector_indexing_evaluation")
    def run_comprehensive_evaluation(self, 
                                   test_documents: List[VectorDocument],
                                   progress_callback: Optional[callable] = None) -> Dict[str, Any]:
        """
        Run comprehensive evaluation of all configured vector indexing technologies.
        
        Args:
            test_documents: Documents to use for testing
            progress_callback: Optional callback for progress updates
            
        Returns:
            Comprehensive evaluation results
        """
        logger.info("🚀 Starting comprehensive vector indexing evaluation")
        
        # Initialize monitoring
        evaluation_id = f"vector_eval_{int(time.time())}"
        self.monitor = EvaluationMonitor(
            workflow_id=evaluation_id,
            output_dir=self.output_dir
        )
        
        all_results = []
        total_tests = len(self.config.technologies_to_evaluate) * len(self.config.test_vector_counts) * len(self.config.test_dimensions)
        completed_tests = 0
        
        for technology in self.config.technologies_to_evaluate:
            logger.info(f"\n{'='*60}")
            logger.info(f"🔍 Evaluating {technology.value}")
            logger.info(f"{'='*60}")
            
            tech_results = self._evaluate_technology(technology, test_documents, progress_callback)
            all_results.extend(tech_results)
            
            completed_tests += len(tech_results)
            if progress_callback:
                progress_callback(completed_tests / total_tests * 100)
        
        self.evaluation_results = all_results
        
        # Generate comprehensive analysis
        analysis = self._analyze_evaluation_results()
        
        # Save results
        self._save_evaluation_results(analysis)
        
        logger.info("✅ Vector indexing evaluation complete!")
        return analysis
    
    def _evaluate_technology(self, 
                           technology: VectorIndexingTechnology,
                           test_documents: List[VectorDocument],
                           progress_callback: Optional[callable] = None) -> List[VectorIndexingBenchmark]:
        """Evaluate a single vector indexing technology across all test configurations."""
        results = []
        
        for vector_count in self.config.test_vector_counts:
            for dimension in self.config.test_dimensions:
                logger.info(f"📊 Testing {technology.value}: {vector_count} vectors, {dimension}D")
                
                # Filter test documents for this configuration
                test_subset = self._prepare_test_subset(test_documents, vector_count, dimension)
                
                if not test_subset:
                    logger.warning(f"No test documents available for {vector_count} vectors, {dimension}D")
                    continue
                
                try:
                    benchmark = self._run_single_benchmark(
                        technology, test_subset, vector_count, dimension
                    )
                    if benchmark:
                        results.append(benchmark)
                except Exception as e:
                    logger.error(f"Benchmark failed for {technology.value}: {e}")
        
        return results
    
    def _run_single_benchmark(self,
                            technology: VectorIndexingTechnology,
                            test_documents: List[VectorDocument],
                            vector_count: int,
                            dimension: int) -> Optional[VectorIndexingBenchmark]:
        """Run a single benchmark for a technology configuration."""
        start_time = time.time()
        errors = []
        warnings = []
        
        try:
            # Create index configuration
            config = self._create_index_config(technology, dimension)
            index_name = f"{technology.value}_{vector_count}_{dimension}_{int(time.time())}"
            
            # Create index
            success = self.manager.create_index(index_name, config)
            if not success:
                errors.append(f"Failed to create index {index_name}")
                return None
            
            # Measure indexing performance
            indexing_start = time.time()
            success = self.manager.add_documents(index_name, test_documents)
            indexing_time = time.time() - indexing_start
            
            if not success:
                errors.append(f"Failed to add documents to index {index_name}")
                return None
            
            # Measure search performance
            search_metrics = self._measure_search_performance(index_name, test_documents)
            
            # Measure quality metrics
            quality_metrics = self._measure_search_quality(index_name, test_documents)
            
            # Measure memory usage
            memory_usage = self._estimate_memory_usage(index_name)
            
            # Calculate scalability score
            scalability_score = self._calculate_scalability_score(
                technology, vector_count, indexing_time, search_metrics['avg_latency']
            )
            
            # Calculate overall score
            overall_score = self._calculate_overall_score(
                indexing_time, search_metrics['avg_latency'], quality_metrics['accuracy'],
                memory_usage, scalability_score
            )
            
            test_duration = time.time() - start_time
            
            return VectorIndexingBenchmark(
                technology=technology.value,
                configuration=config.__dict__ if hasattr(config, '__dict__') else asdict(config),
                test_parameters={
                    'vector_count': vector_count,
                    'dimension': dimension,
                    'distance_metric': config.distance_metric
                },
                indexing_time_seconds=indexing_time,
                search_latency_ms=search_metrics['avg_latency'],
                throughput_ops_per_second=search_metrics['throughput'],
                memory_usage_mb=memory_usage,
                search_accuracy=quality_metrics['accuracy'],
                consistency_score=quality_metrics['consistency'],
                recall_at_k=quality_metrics['recall_at_k'],
                scalability_score=scalability_score,
                performance_degradation=quality_metrics.get('degradation', 0.0),
                overall_score=overall_score,
                timestamp=time.time(),
                test_duration_seconds=test_duration,
                errors=errors,
                warnings=warnings
            )
            
        except Exception as e:
            logger.error(f"Benchmark failed for {technology.value}: {e}")
            errors.append(str(e))
            return None
    
    def _create_index_config(self, technology: VectorIndexingTechnology, dimension: int) -> IndexConfiguration:
        """Create index configuration for a technology."""
        # Map our technology enum to the adaptive manager's enum
        tech_mapping = {
            VectorIndexingTechnology.FAISS: IndexTechnology.FAISS,
            VectorIndexingTechnology.CHROMADB: IndexTechnology.CHROMADB,
            VectorIndexingTechnology.QDRANT: IndexTechnology.QDRANT,
        }
        
        mapped_tech = tech_mapping.get(technology, IndexTechnology.CHROMADB)
        
        # Get technology-specific parameters
        tech_params = {}
        if technology == VectorIndexingTechnology.FAISS:
            tech_params = {'type': 'HNSW32'}
        
        return IndexConfiguration(
            technology=mapped_tech,
            dimension=dimension,
            distance_metric="cosine",
            index_params=tech_params,
            auto_rebuild_threshold=0.1,
            quality_monitoring=True
        )
    
    def _prepare_test_subset(self, 
                           test_documents: List[VectorDocument], 
                           target_count: int, 
                           target_dimension: int) -> List[VectorDocument]:
        """Prepare a subset of test documents for a specific configuration."""
        # Filter documents by dimension
        filtered_docs = [doc for doc in test_documents if doc.vector.shape[0] == target_dimension]
        
        # Take the requested number of documents
        return filtered_docs[:target_count] if len(filtered_docs) >= target_count else filtered_docs
    
    def _measure_search_performance(self, index_name: str, test_documents: List[VectorDocument]) -> Dict[str, float]:
        """Measure search performance for an index."""
        search_times = []
        
        # Run multiple search queries
        num_queries = min(50, len(test_documents) // 10)  # 10% of documents or 50 max
        query_documents = np.random.choice(test_documents, num_queries, replace=False)
        
        for query_doc in query_documents:
            start_time = time.time()
            results = self.manager.search_index(index_name, query_doc.vector, k=10)
            search_time = (time.time() - start_time) * 1000  # Convert to ms
            search_times.append(search_time)
        
        avg_latency = np.mean(search_times) if search_times else 0.0
        throughput = 1000.0 / avg_latency if avg_latency > 0 else 0.0  # ops per second
        
        return {
            'avg_latency': avg_latency,
            'min_latency': np.min(search_times) if search_times else 0.0,
            'max_latency': np.max(search_times) if search_times else 0.0,
            'p95_latency': np.percentile(search_times, 95) if search_times else 0.0,
            'throughput': throughput
        }
    
    def _measure_search_quality(self, index_name: str, test_documents: List[VectorDocument]) -> Dict[str, Any]:
        """Measure search quality for an index."""
        accuracies = []
        consistencies = []
        recall_scores = {k: [] for k in self.config.search_k_values}
        
        # Test with multiple query documents
        num_test_queries = min(20, len(test_documents) // 20)
        test_queries = np.random.choice(test_documents, num_test_queries, replace=False)
        
        for query_doc in test_queries:
            # First search
            results1 = self.manager.search_index(index_name, query_doc.vector, k=20)
            
            # Second search (for consistency)
            results2 = self.manager.search_index(index_name, query_doc.vector, k=20)
            
            # Calculate consistency
            ids1 = set([r[0] for r in results1])
            ids2 = set([r[0] for r in results2])
            consistency = len(ids1 & ids2) / len(ids1 | ids2) if ids1 or ids2 else 0.0
            consistencies.append(consistency)
            
            # Calculate recall at different k values
            for k in self.config.search_k_values:
                if len(results1) >= k:
                    # For recall, we check if the query document itself is in top-k
                    # (it should be since we're searching for it)
                    top_k_ids = [r[0] for r in results1[:k]]
                    recall = 1.0 if query_doc.id in top_k_ids else 0.0
                    recall_scores[k].append(recall)
        
        # Calculate average accuracy (based on self-retrieval success)
        avg_accuracy = np.mean([np.mean(scores) for scores in recall_scores.values()]) if recall_scores else 0.0
        avg_consistency = np.mean(consistencies) if consistencies else 0.0
        
        recall_at_k = {k: np.mean(scores) if scores else 0.0 for k, scores in recall_scores.items()}
        
        return {
            'accuracy': avg_accuracy,
            'consistency': avg_consistency,
            'recall_at_k': recall_at_k
        }
    
    def _estimate_memory_usage(self, index_name: str) -> float:
        """Estimate memory usage for an index."""
        try:
            stats = self.manager.get_index_stats(index_name)
            
            # Rough estimation based on vector count and dimension
            vector_count = stats.get('total_vectors', 0)
            dimension = stats.get('configuration', {}).get('dimension', 0)
            
            if vector_count and dimension:
                # Estimate: 4 bytes per float * dimension * vectors + overhead
                base_memory_mb = (vector_count * dimension * 4) / (1024 * 1024)
                
                # Add overhead based on technology
                tech = stats.get('technology', 'unknown')
                if tech == 'FAISS':
                    overhead_factor = 1.5  # HNSW has significant overhead
                elif tech == 'ChromaDB':
                    overhead_factor = 1.2  # Moderate overhead
                else:
                    overhead_factor = 1.3  # Default overhead
                
                return base_memory_mb * overhead_factor
            
            return 0.0
            
        except Exception as e:
            logger.warning(f"Could not estimate memory usage: {e}")
            return 0.0
    
    def _calculate_scalability_score(self, 
                                   technology: VectorIndexingTechnology,
                                   vector_count: int,
                                   indexing_time: float,
                                   search_latency: float) -> float:
        """Calculate scalability score based on performance vs. data size."""
        try:
            # Normalize metrics based on vector count
            normalized_indexing = indexing_time / vector_count if vector_count > 0 else float('inf')
            normalized_search = search_latency / np.log(vector_count) if vector_count > 1 else search_latency
            
            # Technology-specific scaling expectations
            expected_scaling = {
                VectorIndexingTechnology.FAISS: 0.8,      # Good scaling
                VectorIndexingTechnology.CHROMADB: 0.7,   # Moderate scaling  
                VectorIndexingTechnology.QDRANT: 0.9,     # Excellent scaling
                VectorIndexingTechnology.WEAVIATE: 0.75,  # Good scaling
                VectorIndexingTechnology.MILVUS: 0.85     # Very good scaling
            }
            
            expected = expected_scaling.get(technology, 0.7)
            
            # Calculate score (higher is better)
            indexing_score = max(0.0, 1.0 - (normalized_indexing / 0.001))  # Good if < 1ms per vector
            search_score = max(0.0, 1.0 - (normalized_search / 10.0))       # Good if < 10ms/log(n)
            
            scalability_score = (indexing_score * 0.4 + search_score * 0.6) * expected
            return min(1.0, max(0.0, scalability_score))
            
        except Exception as e:
            logger.warning(f"Could not calculate scalability score: {e}")
            return 0.5
    
    def _calculate_overall_score(self,
                               indexing_time: float,
                               search_latency: float,
                               accuracy: float,
                               memory_usage: float,
                               scalability_score: float) -> float:
        """Calculate overall score for a technology configuration."""
        try:
            # Normalize individual scores (0-1 scale, higher is better)
            
            # Speed scores (lower time is better)
            indexing_score = max(0.0, 1.0 - min(1.0, indexing_time / 60.0))  # Good if < 60 seconds
            search_score = max(0.0, 1.0 - min(1.0, search_latency / 100.0))  # Good if < 100ms
            
            # Memory score (lower usage is better, but cap at reasonable level)
            memory_score = max(0.0, 1.0 - min(1.0, memory_usage / 1000.0))  # Good if < 1GB
            
            # Accuracy score (higher is better)
            accuracy_score = accuracy
            
            # Weighted combination
            weights = {
                'indexing': 0.2,
                'search': 0.3,
                'accuracy': 0.3,
                'memory': 0.1,
                'scalability': 0.1
            }
            
            overall_score = (
                weights['indexing'] * indexing_score +
                weights['search'] * search_score +
                weights['accuracy'] * accuracy_score +
                weights['memory'] * memory_score +
                weights['scalability'] * scalability_score
            )
            
            return min(1.0, max(0.0, overall_score))
            
        except Exception as e:
            logger.warning(f"Could not calculate overall score: {e}")
            return 0.5
    
    def _analyze_evaluation_results(self) -> Dict[str, Any]:
        """Analyze all evaluation results and generate insights."""
        if not self.evaluation_results:
            return {"error": "No evaluation results available"}
        
        analysis = {
            "summary": {
                "total_evaluations": len(self.evaluation_results),
                "technologies_tested": list(set(r.technology for r in self.evaluation_results)),
                "evaluation_timestamp": datetime.now().isoformat()
            },
            "performance_comparison": {},
            "quality_comparison": {},
            "scalability_comparison": {},
            "recommendations": {},
            "best_performers": {}
        }
        
        # Group results by technology
        tech_results = {}
        for result in self.evaluation_results:
            if result.technology not in tech_results:
                tech_results[result.technology] = []
            tech_results[result.technology].append(result)
        
        # Analyze each technology
        for tech, results in tech_results.items():
            analysis["performance_comparison"][tech] = {
                "avg_indexing_time": np.mean([r.indexing_time_seconds for r in results]),
                "avg_search_latency": np.mean([r.search_latency_ms for r in results]),
                "avg_throughput": np.mean([r.throughput_ops_per_second for r in results]),
                "avg_memory_usage": np.mean([r.memory_usage_mb for r in results])
            }
            
            analysis["quality_comparison"][tech] = {
                "avg_accuracy": np.mean([r.search_accuracy for r in results]),
                "avg_consistency": np.mean([r.consistency_score for r in results]),
                "avg_recall_at_5": np.mean([r.recall_at_k.get(5, 0.0) for r in results]),
                "avg_recall_at_10": np.mean([r.recall_at_k.get(10, 0.0) for r in results])
            }
            
            analysis["scalability_comparison"][tech] = {
                "avg_scalability_score": np.mean([r.scalability_score for r in results]),
                "performance_degradation": np.mean([r.performance_degradation for r in results])
            }
        
        # Find best performers
        all_scores = [(r.technology, r.overall_score) for r in self.evaluation_results]
        if all_scores:
            best_overall = max(all_scores, key=lambda x: x[1])
            analysis["best_performers"]["overall"] = {
                "technology": best_overall[0],
                "score": best_overall[1]
            }
        
        # Generate recommendations
        analysis["recommendations"] = self._generate_recommendations(tech_results)
        
        return analysis
    
    def _generate_recommendations(self, tech_results: Dict[str, List[VectorIndexingBenchmark]]) -> Dict[str, str]:
        """Generate technology recommendations based on evaluation results."""
        recommendations = {}
        
        if not tech_results:
            return recommendations
        
        # Analyze performance characteristics
        for tech, results in tech_results.items():
            if not results:
                continue
            
            avg_indexing = np.mean([r.indexing_time_seconds for r in results])
            avg_search = np.mean([r.search_latency_ms for r in results])
            avg_accuracy = np.mean([r.search_accuracy for r in results])
            avg_memory = np.mean([r.memory_usage_mb for r in results])
            avg_scalability = np.mean([r.scalability_score for r in results])
            
            # Generate recommendation based on strengths
            if avg_search < 20 and avg_accuracy > 0.9:
                recommendations[tech] = "Excellent for real-time applications requiring fast, accurate search"
            elif avg_indexing < 30 and avg_scalability > 0.8:
                recommendations[tech] = "Great for frequent updates and large-scale deployments"
            elif avg_memory < 500 and avg_accuracy > 0.85:
                recommendations[tech] = "Ideal for memory-constrained environments with good quality requirements"
            elif avg_scalability > 0.85:
                recommendations[tech] = "Best choice for applications expecting significant growth"
            elif avg_accuracy > 0.95:
                recommendations[tech] = "Optimal for applications where search quality is paramount"
            else:
                recommendations[tech] = "Balanced performance suitable for general-purpose applications"
        
        return recommendations
    
    def _save_evaluation_results(self, analysis: Dict[str, Any]) -> None:
        """Save evaluation results and analysis to files."""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Save detailed results
            results_file = self.output_dir / f"vector_indexing_evaluation_{timestamp}.json"
            detailed_results = {
                "analysis": analysis,
                "detailed_benchmarks": [asdict(r) for r in self.evaluation_results],
                "configuration": self.config.dict() if hasattr(self.config, 'dict') else asdict(self.config)
            }
            
            with open(results_file, 'w') as f:
                json.dump(detailed_results, f, indent=2, default=str)
            
            # Save CSV summary for easy analysis
            summary_file = self.output_dir / f"vector_indexing_summary_{timestamp}.csv"
            self._save_csv_summary(summary_file)
            
            # Generate markdown report
            report_file = self.output_dir / f"vector_indexing_report_{timestamp}.md"
            self._generate_markdown_report(report_file, analysis)
            
            logger.info(f"Evaluation results saved to {self.output_dir}")
            
        except Exception as e:
            logger.error(f"Failed to save evaluation results: {e}")
    
    def _save_csv_summary(self, filepath: Path) -> None:
        """Save evaluation results as CSV for easy analysis."""
        try:
            import pandas as pd
            
            # Convert benchmarks to flat dictionary format
            data = []
            for benchmark in self.evaluation_results:
                row = {
                    'technology': benchmark.technology,
                    'vector_count': benchmark.test_parameters.get('vector_count'),
                    'dimension': benchmark.test_parameters.get('dimension'),
                    'indexing_time_seconds': benchmark.indexing_time_seconds,
                    'search_latency_ms': benchmark.search_latency_ms,
                    'throughput_ops_per_second': benchmark.throughput_ops_per_second,
                    'memory_usage_mb': benchmark.memory_usage_mb,
                    'search_accuracy': benchmark.search_accuracy,
                    'consistency_score': benchmark.consistency_score,
                    'scalability_score': benchmark.scalability_score,
                    'overall_score': benchmark.overall_score,
                    'recall_at_5': benchmark.recall_at_k.get(5, 0.0),
                    'recall_at_10': benchmark.recall_at_k.get(10, 0.0),
                    'recall_at_20': benchmark.recall_at_k.get(20, 0.0)
                }
                data.append(row)
            
            df = pd.DataFrame(data)
            df.to_csv(filepath, index=False)
            
        except ImportError:
            logger.warning("pandas not available, skipping CSV export")
        except Exception as e:
            logger.error(f"Failed to save CSV summary: {e}")
    
    def _generate_markdown_report(self, filepath: Path, analysis: Dict[str, Any]) -> None:
        """Generate a comprehensive markdown report."""
        try:
            report_lines = [
                "# Vector Indexing Technology Evaluation Report",
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                "",
                "## Executive Summary",
                f"- **Technologies Evaluated**: {len(analysis['summary']['technologies_tested'])}",
                f"- **Total Benchmarks**: {analysis['summary']['total_evaluations']}",
                ""
            ]
            
            # Best performers section
            if analysis.get("best_performers", {}).get("overall"):
                best = analysis["best_performers"]["overall"]
                report_lines.extend([
                    "## Best Performer",
                    f"**{best['technology']}** achieved the highest overall score of {best['score']:.3f}",
                    ""
                ])
            
            # Performance comparison
            if analysis.get("performance_comparison"):
                report_lines.extend([
                    "## Performance Comparison",
                    "| Technology | Avg Indexing Time (s) | Avg Search Latency (ms) | Avg Throughput (ops/s) | Avg Memory (MB) |",
                    "|------------|----------------------|------------------------|----------------------|-----------------|"
                ])
                
                for tech, metrics in analysis["performance_comparison"].items():
                    report_lines.append(
                        f"| {tech} | {metrics['avg_indexing_time']:.2f} | "
                        f"{metrics['avg_search_latency']:.2f} | {metrics['avg_throughput']:.2f} | "
                        f"{metrics['avg_memory_usage']:.1f} |"
                    )
                
                report_lines.append("")
            
            # Quality comparison
            if analysis.get("quality_comparison"):
                report_lines.extend([
                    "## Quality Comparison",
                    "| Technology | Avg Accuracy | Avg Consistency | Recall@5 | Recall@10 |",
                    "|------------|--------------|-----------------|----------|-----------|"
                ])
                
                for tech, metrics in analysis["quality_comparison"].items():
                    report_lines.append(
                        f"| {tech} | {metrics['avg_accuracy']:.3f} | "
                        f"{metrics['avg_consistency']:.3f} | {metrics['avg_recall_at_5']:.3f} | "
                        f"{metrics['avg_recall_at_10']:.3f} |"
                    )
                
                report_lines.append("")
            
            # Recommendations
            if analysis.get("recommendations"):
                report_lines.extend([
                    "## Recommendations",
                    ""
                ])
                
                for tech, recommendation in analysis["recommendations"].items():
                    report_lines.extend([
                        f"### {tech}",
                        recommendation,
                        ""
                    ])
            
            # Write report
            with open(filepath, 'w') as f:
                f.write('\n'.join(report_lines))
            
        except Exception as e:
            logger.error(f"Failed to generate markdown report: {e}")

# Convenience function for quick evaluation
def run_vector_indexing_evaluation(test_documents: List[VectorDocument], 
                                 technologies: Optional[List[VectorIndexingTechnology]] = None,
                                 output_dir: str = "./vector_indexing_evaluation") -> Dict[str, Any]:
    """
    Quick function to run vector indexing evaluation.
    
    Args:
        test_documents: Documents to use for testing
        technologies: Technologies to evaluate (default: all configured)
        output_dir: Output directory for results
        
    Returns:
        Evaluation results
    """
    config = default_config_manager.load_evaluation_config()
    if technologies:
        config.technologies_to_evaluate = technologies
    
    evaluator = VectorIndexingEvaluator(config, output_dir)
    return evaluator.run_comprehensive_evaluation(test_documents)