"""
Vector Indexing Configuration System
Provides user-configurable options for vector indexing technology selection.
"""

from typing import Dict, List, Any, Optional, Union
from enum import Enum
from pydantic import BaseModel, Field, validator
from pathlib import Path
import json

class VectorIndexingTechnology(str, Enum):
    """Supported vector indexing technologies."""
    CHROMADB = "chromadb"
    FAISS = "faiss" 
    QDRANT = "qdrant"
    WEAVIATE = "weaviate"
    MILVUS = "milvus"

class FAISSIndexType(str, Enum):
    """FAISS index types."""
    FLAT = "Flat"
    HNSW32 = "HNSW32"
    HNSW64 = "HNSW64"
    IVF1024_FLAT = "IVF1024,Flat"
    IVF4096_FLAT = "IVF4096,Flat"

class DistanceMetric(str, Enum):
    """Distance metrics for vector similarity."""
    COSINE = "cosine"
    L2 = "l2"
    INNER_PRODUCT = "inner_product"
    MANHATTAN = "manhattan"

class VectorIndexingConfig(BaseModel):
    """Configuration for vector indexing technology and parameters."""
    
    # Primary technology selection
    technology: VectorIndexingTechnology = Field(
        default=VectorIndexingTechnology.CHROMADB,
        description="Primary vector indexing technology to use"
    )
    
    # Distance metric
    distance_metric: DistanceMetric = Field(
        default=DistanceMetric.COSINE,
        description="Distance metric for vector similarity calculations"
    )
    
    # Technology-specific parameters
    technology_params: Dict[str, Any] = Field(
        default_factory=dict,
        description="Technology-specific configuration parameters"
    )
    
    # Performance settings
    enable_parallel_indexing: bool = Field(
        default=True,
        description="Enable parallel indexing for better performance"
    )
    
    index_batch_size: int = Field(
        default=1000,
        description="Batch size for indexing operations"
    )
    
    search_timeout_seconds: int = Field(
        default=30,
        description="Timeout for search operations in seconds"
    )
    
    auto_rebuild_threshold: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description="Fraction of index changes that triggers auto-rebuild (0.1 = 10%)"
    )
    
    # Backup and recovery
    enable_backup: bool = Field(
        default=True,
        description="Enable automatic backup of vector indexes"
    )
    
    backup_frequency_hours: int = Field(
        default=24,
        ge=1,
        description="Frequency of automatic backups in hours"
    )
    
    @validator('technology_params')
    def validate_technology_params(cls, v, values):
        """Validate technology-specific parameters."""
        technology = values.get('technology')
        if not technology:
            return v
            
        # Validate FAISS parameters
        if technology == VectorIndexingTechnology.FAISS:
            index_type = v.get('index_type', 'HNSW32')
            if index_type not in [t.value for t in FAISSIndexType]:
                raise ValueError(f"Invalid FAISS index type: {index_type}")
        
        # Validate Qdrant parameters
        elif technology == VectorIndexingTechnology.QDRANT:
            collection_name = v.get('collection_name', 'default_collection')
            if not isinstance(collection_name, str) or len(collection_name) == 0:
                raise ValueError("Qdrant collection_name must be a non-empty string")
        
        return v
    
    @property
    def faiss_config(self) -> Dict[str, Any]:
        """Get FAISS-specific configuration."""
        if self.technology != VectorIndexingTechnology.FAISS:
            return {}
        
        return {
            'index_type': self.technology_params.get('index_type', FAISSIndexType.HNSW32),
            'distance_metric': self.distance_metric,
            'enable_gpu': self.technology_params.get('enable_gpu', False),
            'nprobe': self.technology_params.get('nprobe', 10),  # For IVF indexes
            **self.technology_params
        }
    
    @property
    def qdrant_config(self) -> Dict[str, Any]:
        """Get Qdrant-specific configuration."""
        if self.technology != VectorIndexingTechnology.QDRANT:
            return {}
        
        return {
            'collection_name': self.technology_params.get('collection_name', 'vector_collection'),
            'host': self.technology_params.get('host', 'localhost'),
            'port': self.technology_params.get('port', 6333),
            'distance_metric': self.distance_metric,
            'hnsw_config': self.technology_params.get('hnsw_config', {'m': 16, 'ef_construct': 100}),
            **self.technology_params
        }
    
    @property
    def chromadb_config(self) -> Dict[str, Any]:
        """Get ChromaDB-specific configuration."""
        if self.technology != VectorIndexingTechnology.CHROMADB:
            return {}
        
        return {
            'distance_metric': self.distance_metric,
            'persist_directory': self.technology_params.get('persist_directory', './chromadb'),
            'collection_metadata': self.technology_params.get('collection_metadata', {}),
            **self.technology_params
        }
    
    @property
    def weaviate_config(self) -> Dict[str, Any]:
        """Get Weaviate-specific configuration."""
        if self.technology != VectorIndexingTechnology.WEAVIATE:
            return {}
        
        return {
            'url': self.technology_params.get('url', 'http://localhost:8080'),
            'class_name': self.technology_params.get('class_name', 'VectorDocument'),
            'distance_metric': self.distance_metric,
            'vectorizer': self.technology_params.get('vectorizer', 'none'),
            **self.technology_params
        }
    
    @property
    def milvus_config(self) -> Dict[str, Any]:
        """Get Milvus-specific configuration."""
        if self.technology != VectorIndexingTechnology.MILVUS:
            return {}
        
        return {
            'host': self.technology_params.get('host', 'localhost'),
            'port': self.technology_params.get('port', 19530),
            'collection_name': self.technology_params.get('collection_name', 'vector_collection'),
            'distance_metric': self.distance_metric,
            'index_params': self.technology_params.get('index_params', {
                'metric_type': 'COSINE',
                'index_type': 'HNSW',
                'params': {'M': 16, 'efConstruction': 200}
            }),
            **self.technology_params
        }

class WorkflowConfig(BaseModel):
    """Configuration for workflow-level settings (chunking, embedding, features)."""
    
    # Embedding model configuration
    default_embedding_model: str = Field(
        default="BAAI/bge-large-en-v1.5",
        description="Default embedding model for workflows"
    )
    
    available_embedding_models: List[str] = Field(
        default=[
            "neuml/pubmedbert-base-embeddings",  # PubMedBERT fine-tuned for embeddings
            "BAAI/bge-large-en-v1.5",
            "Alibaba-NLP/gte-large-en-v1.5"
        ],
        description="List of available embedding models"
    )
    
    # Chunking configuration
    default_chunking_method: str = Field(
        default="recursive",
        description="Default chunking method for workflows"
    )
    
    available_chunking_methods: List[str] = Field(
        default=["recursive", "semantic", "propositional"],
        description="List of available chunking methods"
    )
    
    chunk_size: int = Field(
        default=512,
        ge=100,
        le=2048,
        description="Default chunk size for text splitting"
    )
    
    chunk_overlap: int = Field(
        default=100,
        ge=0,
        le=500,
        description="Default chunk overlap for text splitting"
    )
    
    # RAG features configuration
    default_rag_features: List[str] = Field(
        default=["reranker"],
        description="Default RAG features to enable"
    )
    
    available_rag_features: List[str] = Field(
        default=["q_expansion", "q_hyde", "reranker"],
        description="List of available RAG features"
    )
    
    # LLM configuration
    default_llm_model: str = Field(
        default="gpt-4o-mini",
        description="Default LLM model for answer generation"
    )
    
    @validator('default_embedding_model')
    def validate_default_embedding_model(cls, v, values):
        """Ensure default embedding model is in available models."""
        available = values.get('available_embedding_models', [])
        if available and v not in available:
            raise ValueError(f"Default embedding model '{v}' not in available models: {available}")
        return v
    
    @validator('default_chunking_method')
    def validate_default_chunking_method(cls, v, values):
        """Ensure default chunking method is in available methods."""
        available = values.get('available_chunking_methods', [])
        if available and v not in available:
            raise ValueError(f"Default chunking method '{v}' not in available methods: {available}")
        return v

class VectorIndexingEvaluationConfig(BaseModel):
    """Configuration for vector indexing evaluation and comparison."""
    
    # Technologies to evaluate (subset or all)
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
    
    # Test configurations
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
    
    enable_parallel_evaluation: bool = Field(
        default=True,
        description="Run evaluations in parallel when possible"
    )
    
    evaluation_timeout_minutes: int = Field(
        default=60,
        ge=5,
        description="Timeout for each evaluation run in minutes"
    )


class ConfigurationManager:
    """Manages vector indexing and workflow configurations."""
    
    def __init__(self, config_dir: str = "./config"):
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(exist_ok=True)
        
        # Default configuration files
        self.vector_config_file = self.config_dir / "vector_indexing.json"
        self.workflow_config_file = self.config_dir / "workflow.json"
        self.evaluation_config_file = self.config_dir / "evaluation.json"
    
    def load_vector_indexing_config(self) -> VectorIndexingConfig:
        """Load vector indexing configuration from file or create default."""
        if self.vector_config_file.exists():
            with open(self.vector_config_file, 'r') as f:
                config_data = json.load(f)
            return VectorIndexingConfig(**config_data)
        else:
            # Create default configuration
            config = VectorIndexingConfig()
            self.save_vector_indexing_config(config)
            return config
    
    def save_vector_indexing_config(self, config: VectorIndexingConfig) -> None:
        """Save vector indexing configuration to file."""
        with open(self.vector_config_file, 'w') as f:
            json.dump(config.dict(), f, indent=2)
    
    def load_workflow_config(self) -> WorkflowConfig:
        """Load workflow configuration from file or create default."""
        if self.workflow_config_file.exists():
            with open(self.workflow_config_file, 'r') as f:
                config_data = json.load(f)
            return WorkflowConfig(**config_data)
        else:
            # Create default configuration
            config = WorkflowConfig()
            self.save_workflow_config(config)
            return config
    
    def save_workflow_config(self, config: WorkflowConfig) -> None:
        """Save workflow configuration to file."""
        with open(self.workflow_config_file, 'w') as f:
            json.dump(config.dict(), f, indent=2)
    
    def load_evaluation_config(self) -> VectorIndexingEvaluationConfig:
        """Load evaluation configuration from file or create default."""
        if self.evaluation_config_file.exists():
            with open(self.evaluation_config_file, 'r') as f:
                config_data = json.load(f)
            return VectorIndexingEvaluationConfig(**config_data)
        else:
            # Create default configuration
            config = VectorIndexingEvaluationConfig()
            self.save_evaluation_config(config)
            return config
    
    def save_evaluation_config(self, config: VectorIndexingEvaluationConfig) -> None:
        """Save evaluation configuration to file."""
        with open(self.evaluation_config_file, 'w') as f:
            json.dump(config.dict(), f, indent=2)

    def create_preset_configs(self) -> Dict[str, VectorIndexingConfig]:
        """Create preset configurations for different use cases."""
        presets = {}
        
        # High Performance Preset (FAISS HNSW)
        presets['high_performance'] = VectorIndexingConfig(
            technology=VectorIndexingTechnology.FAISS,
            distance_metric=DistanceMetric.COSINE,
            technology_params={
                'index_type': FAISSIndexType.HNSW32,
                'enable_gpu': True
            },
            enable_parallel_indexing=True,
            index_batch_size=2000,
            auto_rebuild_threshold=0.15
        )
        
        # Balanced Preset (ChromaDB)
        presets['balanced'] = VectorIndexingConfig(
            technology=VectorIndexingTechnology.CHROMADB,
            distance_metric=DistanceMetric.COSINE,
            technology_params={
                'persist_directory': './chromadb_balanced'
            },
            enable_parallel_indexing=True,
            index_batch_size=1000,
            auto_rebuild_threshold=0.1
        )
        
        # Memory Optimized Preset (FAISS Flat)
        presets['memory_optimized'] = VectorIndexingConfig(
            technology=VectorIndexingTechnology.FAISS,
            distance_metric=DistanceMetric.COSINE,
            technology_params={
                'index_type': FAISSIndexType.FLAT
            },
            enable_parallel_indexing=False,
            index_batch_size=500,
            auto_rebuild_threshold=0.05
        )
        
        # Cloud/Production Preset (Qdrant)
        presets['production'] = VectorIndexingConfig(
            technology=VectorIndexingTechnology.QDRANT,
            distance_metric=DistanceMetric.COSINE,
            technology_params={
                'collection_name': 'production_vectors',
                'host': 'localhost',
                'port': 6333,
                'hnsw_config': {'m': 32, 'ef_construct': 200}
            },
            enable_parallel_indexing=True,
            index_batch_size=1500,
            enable_backup=True,
            backup_frequency_hours=12
        )
        
        # Save presets to files
        presets_dir = self.config_dir / "presets"
        presets_dir.mkdir(exist_ok=True)
        
        for preset_name, config in presets.items():
            preset_file = presets_dir / f"{preset_name}.json"
            with open(preset_file, 'w') as f:
                json.dump(config.dict(), f, indent=2)
        
        return presets
    
    def get_available_presets(self) -> List[str]:
        """Get list of available configuration presets."""
        presets_dir = self.config_dir / "presets"
        if not presets_dir.exists():
            return []
        
        return [f.stem for f in presets_dir.glob("*.json")]
    
    def load_preset_config(self, preset_name: str) -> VectorIndexingConfig:
        """Load a specific preset configuration."""
        preset_file = self.config_dir / "presets" / f"{preset_name}.json"
        if not preset_file.exists():
            raise ValueError(f"Preset '{preset_name}' not found")
        
        with open(preset_file, 'r') as f:
            config_data = json.load(f)
        return VectorIndexingConfig(**config_data)

# Create default configuration manager instance
default_config_manager = ConfigurationManager()