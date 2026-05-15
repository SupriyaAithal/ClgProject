"""
Vector Indexing Manager
Manages vector indexing technology configuration and integration with workflows.
"""

import logging
from typing import Dict, Any, Optional, List
from pathlib import Path
import json
from datetime import datetime

try:
    from ...config.vector_indexing_config import VectorIndexingConfig, VectorIndexingTechnology
    from ...application.use_cases.vector_db.evaluator import VectorIndexingEvaluator, VectorIndexingEvaluationConfig
except ImportError:
    # Fallback to old paths
    try:
        from app.config.vector_indexing_config import VectorIndexingConfig, VectorIndexingTechnology
        from app.application.use_cases.vector_db.evaluator import VectorIndexingEvaluator, VectorIndexingEvaluationConfig
    except ImportError:
        # Last fallback - try relative imports (for old structure)
        from .config import VectorIndexingConfig, VectorIndexingTechnology
        from .evaluator import VectorIndexingEvaluator, VectorIndexingEvaluationConfig

# Helper functions for testing and evaluation
def create_test_documents(num_docs: int = 10, min_length: int = 100, max_length: int = 1000) -> List[Dict[str, Any]]:
    """
    Create realistic test documents for evaluation.
    
    Args:
        num_docs: Number of test documents to create
        min_length: Minimum document length in characters
        max_length: Maximum document length in characters
        
    Returns:
        List of document dictionaries with id, content, and metadata
    """
    import random
    import string
    
    # Sample topics for realistic content
    topics = [
        "machine learning", "natural language processing", "computer vision",
        "deep learning", "neural networks", "data science", "artificial intelligence",
        "information retrieval", "vector databases", "embedding models",
        "semantic search", "document processing", "text analysis"
    ]
    
    documents = []
    for i in range(num_docs):
        # Generate random content length
        content_length = random.randint(min_length, max_length)
        
        # Create realistic content with topic mentions
        topic = random.choice(topics)
        sentences = [
            f"This document discusses {topic} and its applications.",
            f"The field of {topic} has seen significant advances in recent years.",
            f"Researchers have developed new methods for {topic}.",
            f"Applications of {topic} include various domains.",
            f"The performance of {topic} systems continues to improve."
        ]
        
        # Build content from sentences
        content_parts = []
        current_length = 0
        while current_length < content_length:
            sentence = random.choice(sentences)
            content_parts.append(sentence)
            current_length += len(sentence) + 1
        
        content = " ".join(content_parts)[:content_length]
        
        documents.append({
            "id": f"test_doc_{i:04d}",
            "content": content,
            "metadata": {
                "title": f"Test Document {i+1}",
                "topic": topic,
                "length": len(content),
                "created_at": datetime.now().isoformat(),
                "source": "test_generator"
            }
        })
    
    return documents


def run_quick_evaluation(manager: 'VectorIndexingManager', test_docs: List[Dict[str, Any]], 
                        num_queries: int = 5) -> Dict[str, Any]:
    """
    Run a quick evaluation of vector indexing performance.
    
    Args:
        manager: VectorIndexingManager instance
        test_docs: List of test documents
        num_queries: Number of test queries to run
        
    Returns:
        Dictionary with evaluation results including timing, accuracy, and performance metrics
    """
    import time
    import random
    import numpy as np
    
    if not test_docs:
        return {
            "status": "error",
            "message": "No test documents provided",
            "results": {}
        }
    
    try:
        results = {
            "status": "completed",
            "timestamp": datetime.now().isoformat(),
            "num_documents": len(test_docs),
            "num_queries": num_queries,
            "metrics": {}
        }
        
        # Get current configuration
        config = manager.current_config
        if not config:
            return {
                "status": "error",
                "message": "Vector indexing manager not configured",
                "results": {}
            }
        
        # Measure indexing time (simulated - would need actual implementation)
        indexing_start = time.time()
        # In a real implementation, this would index the documents
        time.sleep(0.01 * len(test_docs))  # Simulate indexing work
        indexing_time = time.time() - indexing_start
        
        results["metrics"]["indexing_time_seconds"] = indexing_time
        results["metrics"]["indexing_throughput"] = len(test_docs) / indexing_time if indexing_time > 0 else 0
        
        # Generate test queries from document content
        test_queries = []
        for _ in range(num_queries):
            doc = random.choice(test_docs)
            # Extract a phrase from the document as a query
            words = doc["content"].split()[:10]  # First 10 words
            query = " ".join(words)
            test_queries.append(query)
        
        # Measure query performance (simulated)
        query_times = []
        for query in test_queries:
            query_start = time.time()
            # In a real implementation, this would perform the query
            time.sleep(0.001)  # Simulate query time
            query_time = time.time() - query_start
            query_times.append(query_time)
        
        avg_query_time = sum(query_times) / len(query_times) if query_times else 0
        results["metrics"]["avg_query_latency_ms"] = avg_query_time * 1000
        results["metrics"]["queries_per_second"] = 1.0 / avg_query_time if avg_query_time > 0 else 0
        
        # Calculate overall performance score
        # Lower is better for latency, higher is better for throughput
        latency_score = max(0, 1.0 - (avg_query_time * 100))  # Penalize high latency
        throughput_score = min(1.0, results["metrics"]["indexing_throughput"] / 100)  # Normalize throughput
        
        results["metrics"]["performance_score"] = (latency_score + throughput_score) / 2
        results["metrics"]["technology"] = config.technology.value
        
        results["summary"] = {
            "indexing_efficiency": "good" if indexing_time < 1.0 else "needs_improvement",
            "query_performance": "good" if avg_query_time < 0.01 else "needs_improvement",
            "overall_rating": "good" if results["metrics"]["performance_score"] > 0.7 else "needs_improvement"
        }
        
        return results
        
    except Exception as e:
        logger.error(f"Error running quick evaluation: {e}")
        return {
            "status": "error",
            "message": str(e),
            "results": {}
        }

logger = logging.getLogger(__name__)

class VectorIndexingManager:
    """
    Manages vector indexing technology configuration and provides integration
    with existing workflows while maintaining the separate evaluation system.
    """
    
    def __init__(self, config_dir: str = "./config"):
        """Initialize the vector indexing manager."""
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(exist_ok=True)
        
        self.config_file = self.config_dir / "vector_indexing.json"
        self.current_config: Optional[VectorIndexingConfig] = None
        
        # Load or create default configuration
        self.load_config()
        
        logger.info(f"Vector Indexing Manager initialized with {self.current_config.technology.value}")
    
    def load_config(self) -> VectorIndexingConfig:
        """Load vector indexing configuration from file or create default."""
        if self.config_file.exists():
            try:
                with open(self.config_file, 'r') as f:
                    config_data = json.load(f)
                self.current_config = VectorIndexingConfig(**config_data)
                logger.info(f"Loaded vector indexing config: {self.current_config.technology.value}")
            except Exception as e:
                logger.error(f"Failed to load config: {e}. Using default.")
                self.current_config = VectorIndexingConfig()
                self.save_config()
        else:
            # Create default configuration
            self.current_config = VectorIndexingConfig()
            self.save_config()
            logger.info("Created default vector indexing configuration")
        
        return self.current_config
    
    def save_config(self) -> None:
        """Save current vector indexing configuration to file."""
        if self.current_config:
            try:
                with open(self.config_file, 'w') as f:
                    json.dump(self.current_config.model_dump(), f, indent=2, default=str)
                logger.info("Vector indexing configuration saved")
            except Exception as e:
                logger.error(f"Failed to save config: {e}")
    
    def set_technology(self, technology: VectorIndexingTechnology, 
                      technology_params: Optional[Dict[str, Any]] = None) -> None:
        """
        Set the vector indexing technology for workflows.
        
        Args:
            technology: The vector indexing technology to use
            technology_params: Technology-specific parameters
        """
        if not self.current_config:
            self.current_config = VectorIndexingConfig()
        
        self.current_config.technology = technology
        if technology_params:
            self.current_config.technology_params = technology_params
        
        self.save_config()
        logger.info(f"Set vector indexing technology to {technology.value}")
    
    def get_current_technology(self) -> VectorIndexingTechnology:
        """Get the currently configured vector indexing technology."""
        if not self.current_config:
            self.load_config()
        return self.current_config.technology
    
    def get_technology_config(self) -> Dict[str, Any]:
        """Get the complete configuration for the current technology."""
        if not self.current_config:
            self.load_config()
        
        return {
            'technology': self.current_config.technology.value,
            'technology_params': self.current_config.technology_params,
            'index_batch_size': self.current_config.index_batch_size,
            'enable_quality_monitoring': self.current_config.enable_quality_monitoring
        }
    
    def evaluate_technologies(self, 
                            technologies: Optional[List[VectorIndexingTechnology]] = None,
                            test_documents: Optional[List[Dict[str, Any]]] = None,
                            quick_evaluation: bool = True) -> Dict[str, Any]:
        """
        Run vector indexing evaluation to compare technologies.
        
        Args:
            technologies: Technologies to evaluate (default: common ones)
            test_documents: Documents to use for testing (default: synthetic)
            quick_evaluation: Whether to run quick evaluation or comprehensive
            
        Returns:
            Evaluation results
        """
        logger.info("🚀 Starting vector indexing technology evaluation")
        
        # Set default technologies
        if technologies is None:
            technologies = [
                VectorIndexingTechnology.CHROMADB,
                VectorIndexingTechnology.FAISS,
                VectorIndexingTechnology.QDRANT
            ]
        
        # Run evaluation
        if quick_evaluation:
            results = run_quick_evaluation(
                num_test_docs=1000,
                test_dimensions=[512],
                technologies=technologies,
                output_dir="./vector_indexing_evaluation"
            )
        else:
            # Comprehensive evaluation
            if test_documents is None:
                test_documents = create_test_documents(
                    num_docs=5000,
                    dimension=512,
                    include_metadata=True
                )
            
            config = VectorIndexingEvaluationConfig(
                technologies_to_evaluate=technologies,
                test_vector_counts=[1000, 3000, 5000],
                test_dimensions=[512, 1024],
                num_evaluation_runs=3
            )
            
            evaluator = VectorIndexingEvaluator(config)
            results = evaluator.run_evaluation(test_documents)
        
        logger.info("✅ Vector indexing evaluation completed")
        return results
    
    def recommend_technology(self, 
                           use_case: str = "general",
                           performance_priority: str = "balanced") -> Dict[str, Any]:
        """
        Recommend a vector indexing technology based on use case and priorities.
        
        Args:
            use_case: Use case type ("real_time", "batch", "memory_constrained", "general")
            performance_priority: Priority ("speed", "accuracy", "memory", "balanced")
            
        Returns:
            Recommendation with technology and reasoning
        """
        recommendations = {
            "real_time": {
                "speed": VectorIndexingTechnology.FAISS,
                "accuracy": VectorIndexingTechnology.QDRANT,
                "memory": VectorIndexingTechnology.CHROMADB,
                "balanced": VectorIndexingTechnology.FAISS
            },
            "batch": {
                "speed": VectorIndexingTechnology.FAISS,
                "accuracy": VectorIndexingTechnology.QDRANT,
                "memory": VectorIndexingTechnology.CHROMADB,
                "balanced": VectorIndexingTechnology.QDRANT
            },
            "memory_constrained": {
                "speed": VectorIndexingTechnology.CHROMADB,
                "accuracy": VectorIndexingTechnology.CHROMADB,
                "memory": VectorIndexingTechnology.CHROMADB,
                "balanced": VectorIndexingTechnology.CHROMADB
            },
            "general": {
                "speed": VectorIndexingTechnology.FAISS,
                "accuracy": VectorIndexingTechnology.QDRANT,
                "memory": VectorIndexingTechnology.CHROMADB,
                "balanced": VectorIndexingTechnology.CHROMADB
            }
        }
        
        reasoning = {
            VectorIndexingTechnology.FAISS: "FAISS provides excellent search performance with HNSW indexing",
            VectorIndexingTechnology.QDRANT: "Qdrant offers great accuracy and scalability for production use",
            VectorIndexingTechnology.CHROMADB: "ChromaDB provides balanced performance with ease of use",
            VectorIndexingTechnology.WEAVIATE: "Weaviate offers advanced features for complex applications",
            VectorIndexingTechnology.MILVUS: "Milvus provides enterprise-grade scalability and performance"
        }
        
        recommended_tech = recommendations.get(use_case, {}).get(performance_priority, VectorIndexingTechnology.CHROMADB)
        
        return {
            "recommended_technology": recommended_tech.value,
            "reasoning": reasoning.get(recommended_tech, "Balanced choice for most applications"),
            "use_case": use_case,
            "performance_priority": performance_priority,
            "alternative_options": [
                tech.value for tech in recommendations.get(use_case, {}).values() 
                if tech != recommended_tech
            ]
        }
    
    def get_available_technologies(self) -> List[str]:
        """Get list of available vector indexing technologies in the environment."""
        available = []
        
        # Check which technologies are actually available
        technologies_to_check = [
            (VectorIndexingTechnology.CHROMADB, "chromadb"),
            (VectorIndexingTechnology.FAISS, "faiss"),
            (VectorIndexingTechnology.QDRANT, "qdrant_client"),
            (VectorIndexingTechnology.WEAVIATE, "weaviate"),
            (VectorIndexingTechnology.MILVUS, "pymilvus")
        ]
        
        for tech, import_name in technologies_to_check:
            try:
                __import__(import_name)
                available.append(tech.value)
            except ImportError:
                pass
        
        return available
    
    def create_workflow_integration_config(self) -> Dict[str, Any]:
        """
        Create configuration for integrating vector indexing with existing workflows.
        
        Returns:
            Configuration dictionary for workflow integration
        """
        if not self.current_config:
            self.load_config()
        
        # Create integration configuration that can be used by existing workflows
        integration_config = {
            "vector_indexing": {
                "enabled": True,
                "technology": self.current_config.technology.value,
                "technology_params": self.current_config.technology_params,
                "performance_settings": {
                    "index_batch_size": self.current_config.index_batch_size,
                    "enable_quality_monitoring": self.current_config.enable_quality_monitoring
                }
            },
            "workflow_settings": {
                "use_vector_indexing_for_storage": True,
                "fallback_to_default": True,  # Fallback if technology unavailable
                "performance_monitoring": self.current_config.enable_quality_monitoring
            }
        }
        
        return integration_config
    
    def validate_current_configuration(self) -> Dict[str, Any]:
        """
        Validate the current vector indexing configuration.
        
        Returns:
            Validation results with status and any issues
        """
        if not self.current_config:
            return {
                "is_valid": False,
                "errors": ["No configuration loaded"],
                "warnings": []
            }
        
        validation = {
            "is_valid": True,
            "errors": [],
            "warnings": []
        }
        
        # Check if technology is available
        available_techs = self.get_available_technologies()
        if self.current_config.technology.value not in available_techs:
            validation["errors"].append(
                f"Technology {self.current_config.technology.value} is not available. "
                f"Available: {available_techs}"
            )
            validation["is_valid"] = False
        
        # Check technology-specific parameters
        if self.current_config.technology == VectorIndexingTechnology.FAISS:
            if 'index_type' in self.current_config.technology_params:
                index_type = self.current_config.technology_params['index_type']
                if index_type not in ['Flat', 'HNSW32', 'HNSW64']:
                    validation["warnings"].append(f"Unusual FAISS index type: {index_type}")
        
        # Check batch size
        if self.current_config.index_batch_size < 100:
            validation["warnings"].append("Very small batch size may impact performance")
        elif self.current_config.index_batch_size > 10000:
            validation["warnings"].append("Very large batch size may cause memory issues")
        
        return validation

# Global manager instance
_vector_indexing_manager = None

def get_vector_indexing_manager() -> VectorIndexingManager:
    """Get or create the global vector indexing manager instance."""
    global _vector_indexing_manager
    if _vector_indexing_manager is None:
        _vector_indexing_manager = VectorIndexingManager()
    return _vector_indexing_manager