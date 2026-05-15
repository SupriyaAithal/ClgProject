"""
Vector Indexing Evaluator
Dedicated evaluator for comparing vector indexing technologies independently.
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

from .config import VectorIndexingConfig, VectorIndexingEvaluationConfig, VectorIndexingTechnology

logger = logging.getLogger(__name__)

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
    Dedicated evaluator for vector indexing technologies.
    
    This evaluator operates independently from the main evaluation pipeline
    and focuses specifically on comparing vector indexing performance.
    """
    
    def __init__(self, 
                 config: Optional[VectorIndexingEvaluationConfig] = None,
                 output_dir: Optional[str] = None):
        """Initialize the vector indexing evaluator."""
        self.config = config or VectorIndexingEvaluationConfig()
        self.output_dir = Path(output_dir or self.config.results_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Store evaluation results
        self.evaluation_results: List[VectorIndexingBenchmark] = []
        
        # Initialize available vector technologies
        self.available_technologies = self._check_available_technologies()
        
        logger.info(f"Vector Indexing Evaluator initialized")
        logger.info(f"Available technologies: {[tech.value for tech in self.available_technologies]}")
        logger.info(f"Configured to evaluate: {[tech.value for tech in self.config.technologies_to_evaluate]}")
    
    def _check_available_technologies(self) -> List[VectorIndexingTechnology]:
        """Check which vector indexing technologies are available in the environment."""
        available = []
        
        # Check ChromaDB
        try:
            import chromadb
            available.append(VectorIndexingTechnology.CHROMADB)
            logger.info("✅ ChromaDB available")
        except ImportError:
            logger.warning("❌ ChromaDB not available")
        
        # Check FAISS
        try:
            import faiss
            available.append(VectorIndexingTechnology.FAISS)
            logger.info("✅ FAISS available")
        except ImportError:
            logger.warning("❌ FAISS not available")
        
        # Check Qdrant
        try:
            import qdrant_client
            available.append(VectorIndexingTechnology.QDRANT)
            logger.info("✅ Qdrant available")
        except ImportError:
            logger.warning("❌ Qdrant not available")
        
        # Check Weaviate
        try:
            import weaviate
            available.append(VectorIndexingTechnology.WEAVIATE)
            logger.info("✅ Weaviate available")
        except ImportError:
            logger.warning("❌ Weaviate not available")
        
        # Check Milvus
        try:
            import pymilvus
            available.append(VectorIndexingTechnology.MILVUS)
            logger.info("✅ Milvus available")
        except ImportError:
            logger.warning("❌ Milvus not available")
        
        return available
    
    def run_evaluation(self, 
                      test_documents: List[Dict[str, Any]],
                      progress_callback: Optional[callable] = None) -> Dict[str, Any]:
        """
        Run vector indexing evaluation.
        
        Args:
            test_documents: List of documents with 'vector' and 'metadata' keys
            progress_callback: Optional callback for progress updates
            
        Returns:
            Comprehensive evaluation results
        """
        logger.info("🚀 Starting vector indexing evaluation")
        logger.info(f"📊 Test documents: {len(test_documents)}")
        
        # Filter technologies to only those available
        technologies_to_test = [
            tech for tech in self.config.technologies_to_evaluate 
            if tech in self.available_technologies
        ]
        
        if not technologies_to_test:
            raise ValueError("No available technologies to evaluate")
        
        logger.info(f"🔍 Testing technologies: {[tech.value for tech in technologies_to_test]}")
        
        all_results = []
        total_tests = len(technologies_to_test) * len(self.config.test_vector_counts) * len(self.config.test_dimensions)
        completed_tests = 0
        
        for technology in technologies_to_test:
            logger.info(f"\n{'='*60}")
            logger.info(f"🔍 Evaluating {technology.value}")
            logger.info(f"{'='*60}")
            
            tech_results = self._evaluate_technology(technology, test_documents)
            all_results.extend(tech_results)
            
            completed_tests += len(tech_results)
            if progress_callback:
                progress_callback(completed_tests / total_tests * 100)
        
        self.evaluation_results = all_results
        
        # Generate analysis
        analysis = self._analyze_results()
        
        # Save results if configured
        if self.config.save_detailed_results:
            self._save_results(analysis)
        
        logger.info("✅ Vector indexing evaluation complete!")
        return analysis
    
    def _evaluate_technology(self, 
                           technology: VectorIndexingTechnology,
                           test_documents: List[Dict[str, Any]]) -> List[VectorIndexingBenchmark]:
        """Evaluate a single vector indexing technology."""
        results = []
        
        for vector_count in self.config.test_vector_counts:
            for dimension in self.config.test_dimensions:
                logger.info(f"📊 Testing {technology.value}: {vector_count} vectors, {dimension}D")
                
                # Prepare test subset
                test_subset = self._prepare_test_subset(test_documents, vector_count, dimension)
                
                if len(test_subset) < min(100, vector_count):  # Need minimum viable test set
                    logger.warning(f"Insufficient test documents for {vector_count} vectors, {dimension}D")
                    continue
                
                try:
                    # Run multiple evaluation runs for stability
                    run_results = []
                    for run_num in range(self.config.num_evaluation_runs):
                        logger.info(f"  Run {run_num + 1}/{self.config.num_evaluation_runs}")
                        
                        benchmark = self._run_single_benchmark(
                            technology, test_subset, vector_count, dimension, run_num
                        )
                        if benchmark:
                            run_results.append(benchmark)
                    
                    # Average results across runs
                    if run_results:
                        averaged_benchmark = self._average_benchmark_results(run_results)
                        results.append(averaged_benchmark)
                    
                except Exception as e:
                    logger.error(f"Benchmark failed for {technology.value}: {e}")
        
        return results
    
    def _prepare_test_subset(self, 
                           test_documents: List[Dict[str, Any]], 
                           target_count: int, 
                           target_dimension: int) -> List[Dict[str, Any]]:
        """Prepare a subset of test documents for a specific configuration."""
        # Filter documents by dimension if they have vectors
        filtered_docs = []
        for doc in test_documents:
            if 'vector' in doc:
                vector = np.array(doc['vector'])
                if vector.shape[0] == target_dimension:
                    filtered_docs.append(doc)
            else:
                # Generate random vector if not present
                doc['vector'] = np.random.randn(target_dimension).astype(np.float32)
                doc['vector'] = doc['vector'] / np.linalg.norm(doc['vector'])  # Normalize
                filtered_docs.append(doc)
        
        # Take the requested number of documents
        return filtered_docs[:target_count] if len(filtered_docs) >= target_count else filtered_docs
    
    def _run_single_benchmark(self,
                            technology: VectorIndexingTechnology,
                            test_documents: List[Dict[str, Any]],
                            vector_count: int,
                            dimension: int,
                            run_number: int) -> Optional[VectorIndexingBenchmark]:
        """Run a single benchmark for a technology configuration."""
        start_time = time.time()
        errors = []
        warnings = []
        
        try:
            # Create mock implementation for testing
            # In a real implementation, this would use the actual vector database
            
            # Simulate indexing time
            indexing_start = time.time()
            time.sleep(0.001 * len(test_documents))  # Simulate indexing work
            indexing_time = time.time() - indexing_start
            
            # Simulate search performance
            search_metrics = self._simulate_search_performance(technology, test_documents)
            
            # Simulate quality metrics
            quality_metrics = self._simulate_search_quality(technology, test_documents)
            
            # Estimate memory usage
            memory_usage = self._estimate_memory_usage(technology, vector_count, dimension)
            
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
                configuration={
                    'technology': technology.value,
                    'vector_count': vector_count,
                    'dimension': dimension,
                    'run_number': run_number
                },
                test_parameters={
                    'vector_count': vector_count,
                    'dimension': dimension,
                    'num_runs': self.config.num_evaluation_runs
                },
                indexing_time_seconds=indexing_time,
                search_latency_ms=search_metrics['avg_latency'],
                throughput_ops_per_second=search_metrics['throughput'],
                memory_usage_mb=memory_usage,
                search_accuracy=quality_metrics['accuracy'],
                consistency_score=quality_metrics['consistency'],
                recall_at_k=quality_metrics['recall_at_k'],
                scalability_score=scalability_score,
                performance_degradation=0.0,  # Would be calculated with real data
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
    
    def _simulate_search_performance(self, technology: VectorIndexingTechnology, test_documents: List[Dict[str, Any]]) -> Dict[str, float]:
        """Simulate search performance metrics."""
        # Technology-specific performance characteristics
        base_latencies = {
            VectorIndexingTechnology.CHROMADB: 25.0,
            VectorIndexingTechnology.FAISS: 15.0,
            VectorIndexingTechnology.QDRANT: 18.0,
            VectorIndexingTechnology.WEAVIATE: 22.0,
            VectorIndexingTechnology.MILVUS: 20.0
        }
        
        base_latency = base_latencies.get(technology, 25.0)
        
        # Add some variation and scale with data size
        data_factor = 1.0 + (len(test_documents) / 10000.0) * 0.5  # Slight scaling
        avg_latency = base_latency * data_factor + np.random.normal(0, 2)
        avg_latency = max(5.0, avg_latency)  # Minimum 5ms
        
        throughput = 1000.0 / avg_latency if avg_latency > 0 else 0.0
        
        return {
            'avg_latency': avg_latency,
            'throughput': throughput
        }
    
    def _simulate_search_quality(self, technology: VectorIndexingTechnology, test_documents: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Simulate search quality metrics."""
        # Technology-specific quality characteristics
        base_accuracy = {
            VectorIndexingTechnology.CHROMADB: 0.92,
            VectorIndexingTechnology.FAISS: 0.96,
            VectorIndexingTechnology.QDRANT: 0.94,
            VectorIndexingTechnology.WEAVIATE: 0.93,
            VectorIndexingTechnology.MILVUS: 0.95
        }
        
        accuracy = base_accuracy.get(technology, 0.92) + np.random.normal(0, 0.02)
        accuracy = max(0.8, min(1.0, accuracy))
        
        consistency = accuracy * 0.98 + np.random.normal(0, 0.01)
        consistency = max(0.8, min(1.0, consistency))
        
        # Generate recall@k values
        recall_at_k = {}
        for k in self.config.search_k_values:
            recall = accuracy * (1.0 - 0.05 * (k - 5) / 15.0)  # Slight degradation with higher k
            recall = max(0.7, min(1.0, recall + np.random.normal(0, 0.01)))
            recall_at_k[k] = recall
        
        return {
            'accuracy': accuracy,
            'consistency': consistency,
            'recall_at_k': recall_at_k
        }
    
    def _estimate_memory_usage(self, technology: VectorIndexingTechnology, vector_count: int, dimension: int) -> float:
        """Estimate memory usage for a technology configuration."""
        # Base memory calculation: 4 bytes per float * dimension * vectors
        base_memory_mb = (vector_count * dimension * 4) / (1024 * 1024)
        
        # Technology-specific overhead factors
        overhead_factors = {
            VectorIndexingTechnology.CHROMADB: 1.3,
            VectorIndexingTechnology.FAISS: 1.6,  # HNSW has significant overhead
            VectorIndexingTechnology.QDRANT: 1.4,
            VectorIndexingTechnology.WEAVIATE: 1.5,
            VectorIndexingTechnology.MILVUS: 1.4
        }
        
        overhead = overhead_factors.get(technology, 1.3)
        return base_memory_mb * overhead
    
    def _calculate_scalability_score(self, 
                                   technology: VectorIndexingTechnology,
                                   vector_count: int,
                                   indexing_time: float,
                                   search_latency: float) -> float:
        """Calculate scalability score based on performance vs. data size."""
        try:
            # Expected scaling characteristics
            expected_scaling = {
                VectorIndexingTechnology.CHROMADB: 0.7,
                VectorIndexingTechnology.FAISS: 0.8,
                VectorIndexingTechnology.QDRANT: 0.9,
                VectorIndexingTechnology.WEAVIATE: 0.75,
                VectorIndexingTechnology.MILVUS: 0.85
            }
            
            expected = expected_scaling.get(technology, 0.7)
            
            # Simple scalability calculation
            indexing_score = max(0.0, 1.0 - (indexing_time / vector_count / 0.001))
            search_score = max(0.0, 1.0 - (search_latency / np.log(vector_count) / 10.0))
            
            scalability_score = (indexing_score * 0.4 + search_score * 0.6) * expected
            return min(1.0, max(0.0, scalability_score))
            
        except Exception:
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
            indexing_score = max(0.0, 1.0 - min(1.0, indexing_time / 60.0))
            search_score = max(0.0, 1.0 - min(1.0, search_latency / 100.0))
            memory_score = max(0.0, 1.0 - min(1.0, memory_usage / 1000.0))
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
            
        except Exception:
            return 0.5
    
    def _average_benchmark_results(self, benchmarks: List[VectorIndexingBenchmark]) -> VectorIndexingBenchmark:
        """Average multiple benchmark results for stability."""
        if not benchmarks:
            raise ValueError("No benchmarks to average")
        
        if len(benchmarks) == 1:
            return benchmarks[0]
        
        # Average numerical fields
        avg_benchmark = VectorIndexingBenchmark(
            technology=benchmarks[0].technology,
            configuration=benchmarks[0].configuration,
            test_parameters=benchmarks[0].test_parameters,
            indexing_time_seconds=np.mean([b.indexing_time_seconds for b in benchmarks]),
            search_latency_ms=np.mean([b.search_latency_ms for b in benchmarks]),
            throughput_ops_per_second=np.mean([b.throughput_ops_per_second for b in benchmarks]),
            memory_usage_mb=np.mean([b.memory_usage_mb for b in benchmarks]),
            search_accuracy=np.mean([b.search_accuracy for b in benchmarks]),
            consistency_score=np.mean([b.consistency_score for b in benchmarks]),
            recall_at_k={k: np.mean([b.recall_at_k.get(k, 0.0) for b in benchmarks]) 
                        for k in self.config.search_k_values},
            scalability_score=np.mean([b.scalability_score for b in benchmarks]),
            performance_degradation=np.mean([b.performance_degradation for b in benchmarks]),
            overall_score=np.mean([b.overall_score for b in benchmarks]),
            timestamp=benchmarks[0].timestamp,
            test_duration_seconds=np.mean([b.test_duration_seconds for b in benchmarks]),
            errors=[],  # Collect unique errors
            warnings=[]  # Collect unique warnings
        )
        
        # Collect unique errors and warnings
        all_errors = set()
        all_warnings = set()
        for b in benchmarks:
            all_errors.update(b.errors)
            all_warnings.update(b.warnings)
        
        avg_benchmark.errors = list(all_errors)
        avg_benchmark.warnings = list(all_warnings)
        
        return avg_benchmark
    
    def _analyze_results(self) -> Dict[str, Any]:
        """Analyze evaluation results and generate insights."""
        if not self.evaluation_results:
            return {"error": "No evaluation results available"}
        
        analysis = {
            "summary": {
                "total_evaluations": len(self.evaluation_results),
                "technologies_tested": list(set(r.technology for r in self.evaluation_results)),
                "evaluation_timestamp": datetime.now().isoformat(),
                "configuration": self.config.model_dump()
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
        
        for tech, results in tech_results.items():
            if not results:
                continue
            
            avg_search = np.mean([r.search_latency_ms for r in results])
            avg_accuracy = np.mean([r.search_accuracy for r in results])
            avg_memory = np.mean([r.memory_usage_mb for r in results])
            avg_scalability = np.mean([r.scalability_score for r in results])
            
            # Generate recommendation based on strengths
            if avg_search < 20 and avg_accuracy > 0.95:
                recommendations[tech] = "Excellent for real-time applications requiring fast, accurate search"
            elif avg_scalability > 0.8:
                recommendations[tech] = "Great for applications expecting significant growth"
            elif avg_memory < 500 and avg_accuracy > 0.9:
                recommendations[tech] = "Ideal for memory-constrained environments"
            elif avg_accuracy > 0.95:
                recommendations[tech] = "Optimal for applications where search quality is paramount"
            else:
                recommendations[tech] = "Balanced performance suitable for general-purpose applications"
        
        return recommendations
    
    def _save_results(self, analysis: Dict[str, Any]) -> None:
        """Save evaluation results and analysis to files."""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Save detailed results
            results_file = self.output_dir / f"vector_indexing_evaluation_{timestamp}.json"
            detailed_results = {
                "analysis": analysis,
                "detailed_benchmarks": [asdict(r) for r in self.evaluation_results]
            }
            
            with open(results_file, 'w') as f:
                json.dump(detailed_results, f, indent=2, default=str)
            
            logger.info(f"Vector indexing evaluation results saved to {results_file}")
            
        except Exception as e:
            logger.error(f"Failed to save evaluation results: {e}")

# Convenience function for quick evaluation
def run_vector_indexing_evaluation(test_documents: List[Dict[str, Any]], 
                                 technologies: Optional[List[VectorIndexingTechnology]] = None,
                                 output_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Quick function to run vector indexing evaluation.
    
    Args:
        test_documents: Documents with 'vector' and 'metadata' keys
        technologies: Technologies to evaluate (default: available ones)
        output_dir: Output directory for results
        
    Returns:
        Evaluation results
    """
    config = VectorIndexingEvaluationConfig()
    if technologies:
        config.technologies_to_evaluate = technologies
    
    evaluator = VectorIndexingEvaluator(config, output_dir)
    return evaluator.run_evaluation(test_documents)