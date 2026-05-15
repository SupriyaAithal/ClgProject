from typing import Dict, List, Optional
from pydantic import BaseModel, Field

class EvaluationConfig(BaseModel):
    """Configuration for the automated evaluation pipeline"""
    
    # LLM Settings
    llm_model_generation: str = Field(
        default="llama-3.3-70b-versatile",
        description="Model to use for answer generation (Llama-3.3-70B via Groq)"
    )
    llm_model_evaluation: str = Field(
        default="llama3-70b-8192",
        description="Model to use for evaluation tasks (Llama3-70B via Groq)"
    )
    llm_temperature: float = Field(
        default=0.0,
        description="Temperature for LLM generation"
    )
    
    # Evaluation Settings - Focus on the 4 key metrics for heatmap
    metrics: List[str] = Field(
        default=[
            "hit_rate_5",
            "answer_relevancy", 
            "faithfulness",
            "average_score"
        ],
        description="List of metrics to evaluate (focused on heatmap requirements)"
    )
    
    # All chunking methods for complete evaluation
    chunking_methods: List[str] = Field(
        default=["recursive", "semantic", "propositional"],
        description="All chunking methods to evaluate"
    )
    
    # All embedding models for complete evaluation
    embedding_models: List[str] = Field(
        default=[
            "Alibaba-NLP/gte-large-en-v1.5",                         # GTE Large
            "BAAI/bge-large-en-v1.5",                                # BGE Large
            "neuml/pubmedbert-base-embeddings",                      # PubMed-BERT
        ],
        description="Base embedding models to evaluate (fine-tuned versions added automatically)"
    )

    # Fine-tuning settings
    include_fine_tuned_models: bool = Field(
        default=True,
        description="Whether to include fine-tuned versions of embedding models in evaluation"
    )
    
    # Retrieval Settings
    top_k_retrieval: int = Field(
        default=10,
        description="Number of chunks to retrieve for evaluation"
    )
    allow_unscoped_retrieval: bool = Field(
        default=False,
        description="If True, allow retrieval without workflow scoping when registry has no docs for workflow_id. If False, raise when workflow_id is set but no documents are found (prevents wrong-collection retrieval)."
    )
    
    # Feature Settings
    enable_reranking: bool = Field(
        default=True,
        description="Whether to use reranking in retrieval"
    )
    reranker_device: str = Field(
        default="auto",
        description="Device for reranker models: auto, cuda, or cpu"
    )
    reranker_model_map: Dict[str, str] = Field(
        default={
            "gte": "Alibaba-NLP/gte-multilingual-reranker-base",
            "bge": "BAAI/bge-reranker-large",
        },
        description="Mapping from embedding family to reranker model"
    )
    reranker_default_model: str = Field(
        default="Alibaba-NLP/gte-multilingual-reranker-base",
        description="Fallback reranker model when embedding family is unknown"
    )
    # Note: Caching is always enabled - it's transparent, safe, and has no downside
    enable_query_expansion: bool = Field(
        default=True,
        description="Whether to use query expansion (q_expansion feature)"
    )
    enable_hyde: bool = Field(
        default=True,
        description="Whether to use hypothetical document embeddings (q_hyde feature)"
    )
    
    # RAG Features Settings (Phase 1 Implementation)
    rag_features: List[str] = Field(
        default=["q_expansion", "q_hyde", "reranker"],
        description="List of advanced RAG features to enable"
    )
    
    # Feature combinations for complete evaluation - matching notebook exactly
    feature_combinations: List[List[str]] = Field(
        default=[
            [],  # baseline RAG (empty string "" in notebook)
            ["baseline"],  # special baseline model (string "baseline" in notebook, creates baseline_baseline entry)
            ["reranker"],
            ["q_expansion"],
            ["q_hyde"],
            ["q_hyde", "reranker"]
        ],
        description="Feature combinations to evaluate (6 total, matching notebook: baseline RAG, baseline, reranker, q_expansion, q_hyde, q_hyde+reranker). Note: 'baseline' creates special baseline_baseline model entry."
    )
    
    groq_model_generation: Optional[str] = Field(
        default="llama-3.3-70b-versatile",
        description="LLM model to use for generation (Llama-3.3-70B via Groq)"
    )
    groq_model_evaluation: Optional[str] = Field(
        default="llama3-70b-8192",
        description="LLM model to use for evaluation (Llama3-70B via Groq)"
    )
    llm_max_retries: int = Field(
        default=5,
        description="Maximum retries for LLM API calls"
    )
    
    # Storage Settings
    results_dir: str = Field(
        default="evaluation_results",
        description="Directory to store evaluation results"
    )
    
    # Visualization Settings - Focus on heatmap
    visualization_types: List[str] = Field(
        default=[
            "heatmap",
            "correlation",
            "metric_comparison"
        ],
        description="Types of visualizations to generate"
    )
    
    # Integration Settings
    auto_evaluate_after_workflow: bool = Field(
        default=True,
        description="Automatically run evaluation after workflow completion"
    )
    enable_progress_tracking: bool = Field(
        default=True,
        description="Enable real-time progress tracking during evaluation"
    )
    
    # Evaluation Quality Settings
    min_questions_required: int = Field(
        default=10,
        description="Minimum number of real questions required for evaluation"
    )
    target_questions: int = Field(
        default=60,
        description="Target number of questions for comprehensive evaluation"
    )
    
    # Development/testing settings - no query limiting
    max_test_queries: Optional[int] = Field(
        default=None,
        description="Maximum number of test queries to process (None = use all available questions)"
    )
    
    # Performance Optimization Settings
    use_gpu_optimization: bool = Field(
        default=True,
        description="Enable GPU optimizations for embedding operations"
    )
    max_concurrent_combinations: int = Field(
        default=1,
        description="Maximum number of model combinations to evaluate concurrently"
    )
    gpu_batch_size: int = Field(
        default=16,
        description="Batch size for GPU embedding operations"
    )
    query_batch_size: int = Field(
        default=16,
        description="Batch size for query embedding generation (process multiple queries together)"
    )
    enable_query_batching: bool = Field(
        default=True,
        description="Enable batch query processing for embedding generation"
    )
    gpu_memory_threshold: float = Field(
        default=0.85,
        description="GPU memory threshold (0.0-1.0) for automatic batch size reduction"
    )
    force_cuda_device: bool = Field(
        default=False,
        description="Force all embedding models to use CUDA device (only if GPU has enough memory for both embeddings and Ollama LLM)"
    )
    
    # Timeout Settings - Prevent infinite loops and hanging operations
    query_timeout_seconds: int = Field(
        default=300,
        description="Maximum time per query evaluation (5 minutes per query)"
    )
    llm_call_timeout_seconds: int = Field(
        default=120,
        description="Maximum time per LLM API call (2 minutes per call). Increase to 180-300 for slower local Ollama models."
    )
    class Config:
        arbitrary_types_allowed = True 