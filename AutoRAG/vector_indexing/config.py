"""
Vector Indexing Configuration
Separate configuration system specifically for vector indexing evaluation.
"""

from typing import List, Optional, Dict, Any
from enum import Enum
from pydantic import BaseModel, Field

class VectorIndexingTechnology(str, Enum):
    """Supported vector indexing technologies for evaluation."""
    CHROMADB = "chromadb"
    FAISS = "faiss" 
    QDRANT = "qdrant"
    WEAVIATE = "weaviate"
    MILVUS = "milvus"

class VectorIndexingConfig(BaseModel):
    """Configuration for vector indexing technology selection in workflows."""
    
    # Primary technology selection
    technology: VectorIndexingTechnology = Field(
        default=VectorIndexingTechnology.CHROMADB,
        description="Vector indexing technology to use in workflows"
    )
    
    # Technology-specific parameters
    technology_params: Dict[str, Any] = Field(
        default_factory=dict,
        description="Technology-specific configuration parameters"
    )
    
    # Performance settings
    index_batch_size: int = Field(
        default=1000,
        description="Batch size for indexing operations"
    )
    
    enable_quality_monitoring: bool = Field(
        default=True,
        description="Enable quality monitoring and performance tracking"
    )

class VectorIndexingEvaluationConfig(BaseModel):
    """Configuration for vector indexing evaluation and comparison."""
    
    # Technologies to evaluate
    technologies_to_evaluate: List[VectorIndexingTechnology] = Field(
        default=[
            VectorIndexingTechnology.CHROMADB,
            VectorIndexingTechnology.FAISS,
            VectorIndexingTechnology.QDRANT
        ],
        description="List of vector indexing technologies to evaluate"
    )
    
    # Evaluation metrics focused on vector indexing performance
    evaluation_metrics: List[str] = Field(
        default=[
            "indexing_speed",           # Time to index documents
            "search_latency",           # Search response time
            "search_accuracy",          # Accuracy of results
            "memory_usage",             # Memory consumption
            "throughput",               # Operations per second
            "scalability_score"         # Performance with increasing data
        ],
        description="Metrics to evaluate for vector indexing performance"
    )
    
    # Test configurations for scalability testing
    test_vector_counts: List[int] = Field(
        default=[1000, 5000, 10000],
        description="Different vector counts to test scalability"
    )
    
    test_dimensions: List[int] = Field(
        default=[512, 1024],
        description="Different vector dimensions to test"
    )
    
    search_k_values: List[int] = Field(
        default=[5, 10, 20],
        description="Different k values for search testing"
    )
    
    # Evaluation settings
    num_evaluation_runs: int = Field(
        default=3,
        ge=1,
        description="Number of runs for each evaluation to get stable results"
    )
    
    evaluation_timeout_minutes: int = Field(
        default=30,
        ge=5,
        description="Timeout for each evaluation run in minutes"
    )
    
    # Output settings
    results_dir: str = Field(
        default="./vector_indexing_evaluation",
        description="Directory to store vector indexing evaluation results"
    )
    
    generate_reports: bool = Field(
        default=True,
        description="Generate comprehensive evaluation reports"
    )
    
    save_detailed_results: bool = Field(
        default=True,
        description="Save detailed benchmark results for analysis"
    )