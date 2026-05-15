"""Input validation and error handling for evaluation components"""

from typing import Dict, List, Any, Optional, Tuple, Union
from pydantic import BaseModel, ConfigDict, Field, field_validator
import json

class EvaluationError(Exception):
    """Base class for evaluation errors"""
    pass

class ConfigurationError(EvaluationError):
    """Error in evaluation configuration"""
    pass

class InputValidationError(EvaluationError):
    """Error in input validation"""
    pass

class TestQuery(BaseModel):
    """Validation model for test queries"""
    model_config = ConfigDict(extra='ignore')

    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    context: Optional[List[Union[str, int]]] = None
    id: Optional[int] = None
    
    @field_validator('question')
    @classmethod
    def validate_question(cls, v):
        """Validate question format"""
        if not v.strip():
            raise ValueError("Question cannot be empty or whitespace")

        # Allow both interrogative questions (ending with ?) and imperative-form questions
        # Imperative forms are common in German academic contexts (e.g., "Erklären Sie...", "Vergleichen Sie...")
        # No strict requirement for question mark as both are valid question formats

        return v.strip()
    
    @field_validator('answer')
    @classmethod
    def validate_answer(cls, v):
        """Validate answer format"""
        if not v.strip():
            raise ValueError("Answer cannot be empty or whitespace")
        return v.strip()

class EvaluationRequest(BaseModel):
    """Validation model for evaluation requests"""
    workflow_id: str = Field(..., min_length=1)
    chunking_methods: List[str] = Field(..., min_length=1)
    embedding_models: List[str] = Field(..., min_length=1)
    test_queries: Optional[List[TestQuery]] = None
    
    @field_validator('workflow_id')
    @classmethod
    def validate_workflow_id(cls, v):
        """Validate workflow ID format"""
        if not v.strip():
            raise ValueError("Workflow ID cannot be empty or whitespace")
        return v.strip()
    
    @field_validator('chunking_methods')
    @classmethod
    def validate_chunking_methods(cls, v):
        """Validate chunking methods"""
        valid_methods = {"recursive", "semantic", "propositional", "late"}
        invalid = set(v) - valid_methods
        if invalid:
            raise ValueError(f"Invalid chunking methods: {invalid}")
        return v
    
    @field_validator('embedding_models')
    @classmethod
    def validate_embedding_models(cls, v):
        """Validate embedding models"""
        for model in v:
            if not model.strip():
                raise ValueError("Embedding model name cannot be empty")
        return v

def validate_evaluation_results(results: Dict[str, Any]) -> bool:
    """
    Validate evaluation results structure
    Returns True if valid, raises EvaluationError if invalid
    """
    required_fields = {
        "workflow_id",
        "config",
        "metrics"
    }
    
    # Check required fields
    missing = required_fields - set(results.keys())
    if missing:
        raise EvaluationError(f"Missing required fields: {missing}")
    
    # Check metrics structure
    for model_name, metrics in results["metrics"].items():
        required_metrics = {
            "precision",
            "answer_relevancy",
            "faithfulness",
            "answer_similarity",
            "exact_match",
            "hit_rates",
            "map"
        }
        
        missing = required_metrics - set(metrics.keys())
        if missing:
            raise EvaluationError(f"Missing metrics for {model_name}: {missing}")
            
    return True

def validate_visualization_data(data: Dict[str, Any]) -> bool:
    """
    Validate visualization data structure
    Returns True if valid, raises EvaluationError if invalid
    """
    try:
        # Validate basic structure
        if not isinstance(data, dict):
            raise EvaluationError("Visualization data must be a dictionary")
            
        # Check for required metrics
        required_metrics = {
            "precision_llm",
            "faithfulness",
            "answer_relevancy"
        }
        
        for metric in required_metrics:
            if not any(metric in key for key in data.keys()):
                raise EvaluationError(f"Missing required metric: {metric}")
                
        # Validate metric data
        for key, values in data.items():
            if not isinstance(values, (list, dict)):
                raise EvaluationError(f"Invalid data type for metric {key}")
                
            # Check numeric values
            if isinstance(values, list):
                for value in values:
                    if not isinstance(value, (int, float)):
                        raise EvaluationError(f"Non-numeric value in metric {key}")
                        
        return True
        
    except Exception as e:
        raise EvaluationError(f"Validation error: {str(e)}")

def safe_json_loads(data: str) -> Dict[str, Any]:
    """Safely parse JSON data"""
    try:
        return json.loads(data)
    except json.JSONDecodeError as e:
        raise InputValidationError(f"Invalid JSON data: {str(e)}")
    except Exception as e:
        raise InputValidationError(f"Error parsing data: {str(e)}")

def validate_file_path(path: str) -> bool:
    """
    Validate file path
    Returns True if valid, raises InputValidationError if invalid
    """
    try:
        from pathlib import Path
        path_obj = Path(path)
        
        # Check if path is absolute
        if not path_obj.is_absolute():
            raise InputValidationError("Path must be absolute")
            
        # Check if parent directory exists
        if not path_obj.parent.exists():
            raise InputValidationError("Parent directory does not exist")
            
        return True
        
    except Exception as e:
        raise InputValidationError(f"Invalid file path: {str(e)}")

def validate_model_name(model_name: str) -> bool:
    """
    Validate model name format
    Returns True if valid, raises InputValidationError if invalid
    """
    if not model_name:
        raise InputValidationError("Model name cannot be empty")
        
    # Check for common model name patterns
    valid_prefixes = [
        "microsoft/",
        "Alibaba-NLP/",
        "BAAI/",
        "sentence-transformers/",
        "huggingface/"
    ]
    
    if not any(model_name.startswith(prefix) for prefix in valid_prefixes):
        if not all(c.isalnum() or c in "-_/" for c in model_name):
            raise InputValidationError("Invalid model name format")
            
    return True


def validate_feature_combination(features: List[str]) -> Tuple[bool, Optional[str]]:
    """
    Validate feature combination for compatibility and dependencies.
    
    Implements validation logic exactly as used in the notebook workflow.
    
    Args:
        features: List of feature names to validate
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    try:
        if not isinstance(features, list):
            return False, "Features must be provided as a list"
        
        # Define valid features
        valid_features = {
            "q_expansion",
            "q_hyde", 
            "reranker",
            "agentic_rag",
            "baseline"
        }
        
        # Check for invalid features
        invalid_features = set(features) - valid_features
        if invalid_features:
            return False, f"Invalid features: {invalid_features}. Valid features: {valid_features}"
        
        # Check for empty list (baseline is allowed)
        if not features:
            return True, None  # Baseline case
        
        # Feature compatibility checks
        
        # 1. HyDE and Query Expansion together may cause conflicts
        if "q_hyde" in features and "q_expansion" in features:
            return True, "Warning: HyDE and query expansion may use different retrieval strategies"
        
        # 2. Reranker requires initial retrieval (but this is handled in implementation)
        if "reranker" in features:
            # Reranker can work with any retrieval method
            pass
        
        # 3. Future feature - agentic_rag not yet implemented
        if "agentic_rag" in features:
            return False, "Agentic RAG feature is not yet implemented"
        
        # 4. Baseline should not be combined with other features
        if "baseline" in features and len(features) > 1:
            return False, "Baseline feature should not be combined with other features"
        
        # 5. Check for reasonable combination size
        if len(features) > 4:
            return False, "Feature combination too large (max 4 features recommended)"
        
        # All checks passed
        return True, None
        
    except Exception as e:
        return False, f"Validation error: {e}"


class FeatureCombinationRequest(BaseModel):
    """Validation model for feature combination requests"""
    features: List[str] = Field(..., description="List of features to test")
    models: List[str] = Field(..., min_length=1, description="List of models to test")
    chunks: List[str] = Field(..., min_length=1, description="List of chunk methods to test")
    workflow_id: Optional[str] = Field(None, description="Optional workflow ID")
    test_queries: Optional[List[Dict[str, Any]]] = Field(None, description="Optional test queries")
    
    @field_validator('features')
    @classmethod
    def validate_features(cls, v):
        """Validate feature combination"""
        is_valid, error = validate_feature_combination(v)
        if not is_valid:
            raise ValueError(error)
        return v
    
    @field_validator('models')
    @classmethod
    def validate_models_list(cls, v):
        """Validate models list"""
        for model in v:
            validate_model_name(model)
        return v
    
    @field_validator('chunks')
    @classmethod
    def validate_chunks_list(cls, v):
        """Validate chunk methods list"""
        valid_methods = {"recursive", "semantic", "propositional", "semantical", "late"}  # Include notebook variant
        invalid = set(v) - valid_methods
        if invalid:
            raise ValueError(f"Invalid chunk methods: {invalid}")
        return v


class FeatureOrchestrationRequest(BaseModel):
    """Validation model for feature orchestration requests"""
    models: List[str] = Field(..., min_length=1, description="List of models to test")
    chunks: List[str] = Field(..., min_length=1, description="List of chunk methods to test")
    max_features: int = Field(default=3, ge=1, le=5, description="Maximum features per combination")
    include_baseline: bool = Field(default=True, description="Include baseline combination")
    test_queries: Optional[List[Dict[str, Any]]] = Field(None, description="Optional test queries")
    workflow_id: Optional[str] = Field(None, description="Optional workflow ID")
    
    @field_validator('models')
    @classmethod
    def validate_models_orchestration(cls, v):
        """Validate models list for orchestration"""
        for model in v:
            validate_model_name(model)
        return v
    
    @field_validator('chunks')
    @classmethod
    def validate_chunks_orchestration(cls, v):
        """Validate chunk methods for orchestration"""
        valid_methods = {"recursive", "semantic", "propositional", "semantical", "late"}
        invalid = set(v) - valid_methods
        if invalid:
            raise ValueError(f"Invalid chunk methods: {invalid}")
        return v