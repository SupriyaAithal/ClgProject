# Configure matplotlib to use non-interactive backend to avoid GUI issues
import matplotlib
matplotlib.use('Agg')

import os
from typing import Dict, List, Any, Optional
from pathlib import Path
import json
try:
    import json_repair  # Optional: best-effort JSON recovery
except ImportError:
    json_repair = None
import time
import logging
import random
from functools import wraps
from datetime import datetime, timedelta

# Using Groq API to match notebook implementation
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

# Import Ollama for local testing mode
try:
    from ...infrastructure.llm.langchain_ollama import OllamaChatModel
except ImportError:
    try:
        from app.infrastructure.llm.langchain_ollama import OllamaChatModel
    except ImportError:
        try:
            from app.backend.langchain_ollama import OllamaChatModel
        except ImportError:
            try:
                import sys
                from pathlib import Path
                backend_path = Path(__file__).resolve().parent.parent.parent.parent / "backend"
                sys.path.insert(0, str(backend_path))
                from langchain_ollama import OllamaChatModel
            except ImportError:
                OllamaChatModel = None

from .config import EvaluationConfig

# Create LLM config directly in this module
class LLMConfig:
    def __init__(self):
        # LLM backend selection: Ollama (local) is the default for notebook-aligned evaluation
        self.use_groq = os.getenv("USE_GROQ", "false").lower() == "true"
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        self.testing_mode = os.getenv("TESTING", "true").lower() == "true"

        # Groq models (used only when USE_GROQ=true and TESTING=false)
        self.groq_model_generation = os.getenv("GROQ_MODEL_GENERATION", "mixtral-8x7b-32768")
        self.groq_model_evaluation = os.getenv("GROQ_MODEL_EVALUATION", "llama3-70b-8192")

        # Ollama configuration — defaults: mixtral:8x7b for generation, llama3:70b for evaluation
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.ollama_model_generation = os.getenv("OLLAMA_MODEL_TESTING_GENERATION", "mixtral:8x7b-split")
        self.ollama_model_evaluation = os.getenv("OLLAMA_MODEL_TESTING_EVALUATION", "llama3:70b-split")
        # Precision judge for hit_rate_5_llm (Ollama local)
        self.ollama_model_precision_judge = os.getenv("OLLAMA_MODEL_PRECISION_JUDGE", "llama3:70b-split")
        
        self.openai_api_key = os.getenv("OPENAI_API_KEY")

        # Logging and validation
        if self.testing_mode:
            print(f"[INFO] TESTING mode enabled - will use local Ollama models")
            print(f"[INFO] Ollama models - Generation: {self.ollama_model_generation}, Evaluation: {self.ollama_model_evaluation}")
        else:
            if self.groq_api_key:
                print(f"[DEBUG] LLMConfig loaded Groq API key ending in: {self.groq_api_key[-10:]}")
            if self.use_groq:
                if not self.groq_api_key:
                    raise ValueError("GROQ_API_KEY must be set in environment when USE_GROQ=true")
                print(f"[INFO] Using Groq for LLM evaluation (PRODUCTION mode): generation={self.groq_model_generation}, evaluation={self.groq_model_evaluation}")
            else:
                if not self.openai_api_key:
                    raise ValueError("OPENAI_API_KEY must be set in environment when USE_GROQ=false")
                print(f"[INFO] Using OpenAI for LLM evaluation (fallback mode)")

# Create LLM config lazily
_llm_config = None

def get_llm_config():
    """Get LLM config, creating it if needed"""
    global _llm_config
    if _llm_config is None:
        _llm_config = LLMConfig()
    return _llm_config

def reset_llm_config():
    """Reset LLM config to force recreation with new environment variables"""
    global _llm_config
    _llm_config = None

# For backward compatibility
llm_config = get_llm_config()

import sys
import logging
sys.path.append('..')
try:
    from AutoRAG.utils.logging import get_logger
except ImportError:
    try:
        from utils.logging import get_logger
    except ImportError:
        # Fallback to standard logging if utils.logging is not available
        def get_logger(name):
            return logging.getLogger(name)

logger = get_logger(__name__)

class APIRateLimiter:
    """Intelligent API rate limiter to handle Groq API limits"""
    
    def __init__(self, requests_per_minute=50, burst_limit=10):
        self.requests_per_minute = requests_per_minute
        self.burst_limit = burst_limit
        self.request_times = []
        self.consecutive_429s = 0
        
    def wait_if_needed(self):
        """Wait if we're approaching rate limits"""
        now = datetime.now()
        
        # Remove requests older than 1 minute
        self.request_times = [t for t in self.request_times if now - t < timedelta(minutes=1)]
        
        # Check if we need to wait
        if len(self.request_times) >= self.requests_per_minute:
            oldest_request = min(self.request_times)
            wait_time = 60 - (now - oldest_request).total_seconds()
            if wait_time > 0:
                logger.info(f"Rate limiting: waiting {wait_time:.1f}s to stay within {self.requests_per_minute} requests/minute")
                time.sleep(wait_time)
        
        # Add exponential backoff after consecutive 429s
        if self.consecutive_429s > 0:
            backoff_time = min(60, (2 ** self.consecutive_429s) + random.uniform(0, 1))
            logger.info(f"Exponential backoff after {self.consecutive_429s} consecutive 429s: waiting {backoff_time:.1f}s")
            time.sleep(backoff_time)
        
        self.request_times.append(now)
    
    def handle_429_error(self):
        """Handle a 429 error by increasing backoff"""
        self.consecutive_429s += 1
        logger.warning(f"HTTP 429 received (consecutive: {self.consecutive_429s})")
    
    def reset_429_counter(self):
        """Reset 429 counter after successful request"""
        if self.consecutive_429s > 0:
            logger.info(f"Resetting 429 counter after successful request (was {self.consecutive_429s})")
            self.consecutive_429s = 0

# Global rate limiter instance
_rate_limiter = APIRateLimiter()

def retry_on_error(max_retries=5, delay=5):
    """Enhanced decorator for retrying LLM calls with intelligent rate limiting"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            global _rate_limiter
            
            for attempt in range(max_retries):
                try:
                    # Skip rate limiting when using local Ollama (TESTING + USE_LOCAL_MODELS)
                    use_local_ollama = (
                        os.getenv("TESTING", "false").lower() == "true"
                        and os.getenv("USE_LOCAL_MODELS", "false").lower() == "true"
                    )
                    if not use_local_ollama:
                        _rate_limiter.wait_if_needed()

                    result = func(*args, **kwargs)
                    
                    # Reset 429 counter on successful request
                    _rate_limiter.reset_429_counter()
                    return result
                    
                except json.JSONDecodeError as e:
                    # Don't retry on JSON parsing errors - these indicate the LLM
                    # returned a response but it's malformed. Retrying likely won't help.
                    logger.warning(f"JSON parsing error (not retrying): {e}")
                    raise ValueError("LLM returned malformed JSON response")
                    
                except Exception as e:
                    # Check if this is a rate limiting error
                    error_str = str(e).lower()
                    is_rate_limit_error = (
                        "429" in error_str or 
                        "too many requests" in error_str or
                        "rate limit" in error_str
                    )
                    
                    if is_rate_limit_error:
                        _rate_limiter.handle_429_error()
                        if attempt < max_retries - 1:
                            backoff_time = min(60, delay * (2 ** attempt) + random.uniform(0, 2))
                            logger.warning(f"Rate limit hit (attempt {attempt + 1}/{max_retries}), backing off {backoff_time:.1f}s: {e}")
                            time.sleep(backoff_time)
                            continue
                        else:
                            logger.error(f"Rate limit exceeded after {max_retries} attempts: {e}")
                            raise RuntimeError(f"Rate limit exceeded after {max_retries} attempts: {e}") from e
                    
                    elif any(err in error_str for err in ["connection", "timeout", "network"]):
                        # These are network/API errors that might benefit from retrying
                        if attempt == max_retries - 1:
                            logger.error(f"Network/API call failed after {max_retries} attempts: {e}")
                            raise RuntimeError(f"Network/API call failed after {max_retries} attempts: {e}") from e
                        logger.warning(f"Network/API attempt {attempt + 1} failed (retrying): {e}")
                        time.sleep(delay + random.uniform(0, 1))
                        continue
                    
                    else:
                        # For other exceptions, retry once but not repeatedly
                        if attempt == 0:  # Only retry once for general exceptions
                            logger.warning(f"General error on attempt {attempt + 1} (will retry once): {e}")
                            time.sleep(delay)
                            continue
                        else:
                            logger.error(f"General error after retry: {e}")
                            raise RuntimeError(f"LLM call failed after retries: {e}") from e
            
            # If we get here, all retries failed
            raise RuntimeError("LLM call failed after all retries")
        return wrapper
    return decorator

class BaseEvaluator:
    """Base class for evaluation functionality"""
    
    def __init__(self, config: EvaluationConfig):
        self.config = config
        self._setup_llm()
        self.llm_precision_judge = None  # Lazy-inited when use_precision_judge=True (Ollama for hit_rate_5_llm)
        self._setup_storage()
        # Initialize OllamaClient instances for async operations if in testing mode
        self._ollama_client_generation = None
        self._ollama_client_evaluation = None
        if get_llm_config().testing_mode:
            try:
                from backend.ollama_client import OllamaClient
                self._ollama_client_generation = OllamaClient(
                    base_url=get_llm_config().ollama_base_url,
                    model=get_llm_config().ollama_model_generation
                )
                self._ollama_client_evaluation = OllamaClient(
                    base_url=get_llm_config().ollama_base_url,
                    model=get_llm_config().ollama_model_evaluation
                )
            except Exception as e:
                logger.warning(f"Could not initialize OllamaClient for async operations: {e}")
        
    def _setup_llm(self):
        """Initialize LLM clients"""
        config = get_llm_config()
        
        # Use Ollama locally when TESTING mode is enabled
        if config.testing_mode:
            if OllamaChatModel is None:
                raise ValueError("OllamaChatModel not available. Please ensure backend/langchain_ollama.py is accessible.")
            
            try:
                # Setup separate generation and evaluation LLMs using Ollama locally
                # Use longer timeout for Ollama (local models can be slower)
                llm_timeout = getattr(self.config, 'llm_call_timeout_seconds', 120)
                # Increase timeout for Ollama if using default (local models are slower)
                if llm_timeout == 120:
                    llm_timeout = 180  # 3 minutes for Ollama by default
                    logger.info(f"Using extended timeout ({llm_timeout}s) for local Ollama models")
                
                self.llm_generation = OllamaChatModel(
                    model=config.ollama_model_generation,
                    base_url=config.ollama_base_url,
                    temperature=self.config.llm_temperature
                )
                self.llm_evaluation = OllamaChatModel(
                    model=config.ollama_model_evaluation,
                    base_url=config.ollama_base_url,
                    temperature=self.config.llm_temperature
                )
                logger.info(f"✅ Using Ollama locally (TESTING mode) - Generation: {config.ollama_model_generation}, Evaluation: {config.ollama_model_evaluation} (timeout: {llm_timeout}s)")
            except Exception as e:
                logger.error(f"Failed to initialize Ollama: {e}")
                raise ValueError(f"Failed to initialize Ollama for testing mode. Please ensure Ollama is running and models are available. Error: {e}")
        
        elif config.use_groq:
            # Setup separate generation and evaluation LLMs using Groq (production)
            # Use configurable timeout to prevent hanging (default: 120 seconds)
            llm_timeout = getattr(self.config, 'llm_call_timeout_seconds', 120)
            self.llm_generation = ChatGroq(
                model=config.groq_model_generation,
                temperature=self.config.llm_temperature,
                max_tokens=None,
                timeout=llm_timeout,
                max_retries=self.config.llm_max_retries,
                api_key=config.groq_api_key
            )
            self.llm_evaluation = ChatGroq(
                model=config.groq_model_evaluation,
                temperature=self.config.llm_temperature,
                max_tokens=None,
                timeout=llm_timeout,
                max_retries=self.config.llm_max_retries,
                api_key=config.groq_api_key
            )
            logger.info(f"✅ Using Groq API (PRODUCTION mode) - Generation: {config.groq_model_generation}, Evaluation: {config.groq_model_evaluation} (timeout: {llm_timeout}s)")
        else:
            # OpenAI fallback
            try:
                from openai import OpenAI
                # Create a simple wrapper for OpenAI client
                class OpenAIWrapper:
                    def __init__(self, model, api_key, temperature=0.1):
                        self.client = OpenAI(api_key=api_key)
                        self.model = model
                        self.temperature = temperature
                    
                    def invoke(self, prompt, **kwargs):
                        response = self.client.chat.completions.create(
                            model=self.model,
                            messages=[{"role": "user", "content": prompt}],
                            temperature=self.temperature,
                            **kwargs
                        )
                        return response.choices[0].message.content
                
                self.llm_generation = OpenAIWrapper("gpt-4o-mini", config.openai_api_key, 0.1)
                self.llm_evaluation = OpenAIWrapper("gpt-4o-mini", config.openai_api_key, 0.1)
                logger.info("✅ Using OpenAI GPT-4o-mini for evaluation")
            except Exception as e:
                logger.error(f"Failed to initialize OpenAI: {e}")
                raise ValueError("Failed to initialize LLM. Please check your OpenAI API key or Ollama configuration.")    
    def _setup_storage(self):
        """Setup storage directories"""
        self.results_dir = Path(self.config.results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories for different result types
        (self.results_dir / "precision").mkdir(exist_ok=True)
        (self.results_dir / "answer_relevancy").mkdir(exist_ok=True)
        (self.results_dir / "faithfulness").mkdir(exist_ok=True)
        (self.results_dir / "answer_similarity").mkdir(exist_ok=True)
        (self.results_dir / "visualizations").mkdir(exist_ok=True)

    def _parse_json_with_fallback(self, raw_content: str, context: str = "sync") -> Dict[str, Any]:
        """
        Parse an LLM response that should be JSON.
        Matches notebook approach exactly: uses json_repair.loads() directly on result.content.
        Notebook code: return json_repair.loads(result.content)
        Returns whatever json_repair parses (may be dict, list, etc.) - matching notebook behavior.
        
        If json_repair returns a string, attempts to extract JSON from the string or use text extraction.
        """
        if json_repair is None:
            raise ValueError("json_repair is required but not available. Install it with: pip install json-repair")
        
        # Notebook approach: use json_repair.loads() directly on content
        # No preprocessing, no fallbacks - exactly like notebook
        # Notebook code: return json_repair.loads(result.content)
        # #region agent log
        try:
            parsed = json_repair.loads(raw_content)
        except Exception as e:
            import time
            _log = dict(sessionId="debug-session", runId="run1", hypothesisId="H1", location="base.py:_parse_json_with_fallback", message="json_repair.loads exception", data={"exc_type": type(e).__name__, "exc_msg": str(e)[:200], "raw_preview": raw_content[:300] if isinstance(raw_content, str) else str(raw_content)[:300]}, timestamp=int(time.time() * 1000))
            with open("/home/bn-student/Dara/.cursor/debug.log", "a") as _f:
                _f.write(__import__("json").dumps(_log) + "\n")
            raise
        # #endregion
        
        # If json_repair returns a non-dict/non-list (e.g., string), try to extract JSON from it
        if not isinstance(parsed, (dict, list)):
            logger.warning(f"[{context}] json_repair.loads() returned non-dict/non-list: {type(parsed)}. Attempting fallback extraction.")
            
            # If it's a string, try to extract JSON from it
            if isinstance(parsed, str):
                parsed_str = parsed.strip()
                # Try to find JSON object/array in the string
                import re
                # Look for JSON object pattern
                json_obj_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', parsed_str, re.DOTALL)
                if json_obj_match:
                    try:
                        json_str = json_obj_match.group(0)
                        parsed = json_repair.loads(json_str)
                        if isinstance(parsed, (dict, list)):
                            logger.debug(f"[{context}] Successfully extracted JSON from string response")
                            return parsed
                    except Exception as e:
                        logger.debug(f"[{context}] Failed to parse extracted JSON: {e}")
                
                # If string extraction failed, try text-based extraction
                logger.debug(f"[{context}] Attempting text-based extraction for string response")
                extracted = self._extract_scores_from_text(parsed_str)
                if extracted:
                    logger.debug(f"[{context}] Text extraction found data: {list(extracted.keys())}")
                    return extracted
            
            # If all fallbacks fail, return empty dict
            logger.warning(f"[{context}] All parsing attempts failed. Returning empty dict. Original content type: {type(parsed)}")
            return {}
        
        return parsed
    
    @retry_on_error()
    def _query_llm(self, prompt: ChatPromptTemplate, parameters: Dict[str, Any], 
                  use_evaluation_model: bool = False, use_precision_judge: bool = False) -> Dict[str, Any]:
        """Query LLM with retry logic and robust error handling.
        use_precision_judge: use Ollama precision judge (llama3:70b by default) for hit_rate_5_llm; fallback to llm_evaluation if unavailable.
        """
        if use_precision_judge:
            if self.llm_precision_judge is None:
                config = get_llm_config()
                if OllamaChatModel is not None:
                    try:
                        self.llm_precision_judge = OllamaChatModel(
                            model=config.ollama_model_precision_judge,
                            base_url=config.ollama_base_url,
                            temperature=self.config.llm_temperature
                        )
                        logger.info(f"Initialized precision judge LLM (Ollama): {config.ollama_model_precision_judge}")
                    except Exception as e:
                        logger.warning(f"Precision judge (Ollama) init failed: {e}. hit_rate_5_llm will use evaluation model.")
                        self.llm_precision_judge = None
                else:
                    logger.warning("OllamaChatModel not available. hit_rate_5_llm will use evaluation model.")
            llm = self.llm_precision_judge if self.llm_precision_judge is not None else self.llm_evaluation
            if self.llm_precision_judge is None:
                logger.debug("Using evaluation model for hit_rate_5_llm (precision judge unavailable).")
        else:
            llm = self.llm_evaluation if use_evaluation_model else self.llm_generation
        
        # Use chain approach to match notebook: chain = prompt | llm; result = chain.invoke(parameters)
        # This properly passes system messages to the LLM (vs formatting to string which loses roles).
        chain = prompt | llm
        result = chain.invoke(parameters)

        # Handle different response types
        if hasattr(result, 'content'):
            result_content = result.content
        elif isinstance(result, str):
            result_content = result
        else:
            result_content = str(result)

        # Ensure result_content is a string
        if not isinstance(result_content, str):
            if hasattr(result_content, 'content'):
                result_content = result_content.content
            else:
                result_content = str(result_content)

        # #region agent log
        import time
        _content_preview = result_content[:400] if isinstance(result_content, str) else str(result_content)[:400]
        with open("/home/bn-student/Dara/.cursor/debug.log", "a") as _f:
            _f.write(__import__("json").dumps(dict(sessionId="debug-session", runId="run1", hypothesisId="H2", location="base.py:_query_llm", message="before _parse_json_with_fallback", data={"result_type": type(result_content).__name__, "len": len(result_content) if isinstance(result_content, str) else 0, "preview": _content_preview}, timestamp=int(time.time() * 1000))) + "\n")
        # #endregion
        # Robust parsing with fallbacks
        return self._parse_json_with_fallback(result_content, context="sync")
    
    def _extract_scores_from_text(self, content: str) -> Dict[str, Any]:
        """Extract scores from text response using multiple strategies"""
        import re
        
        logger.warning("🔧 Falling back to text extraction due to JSON parsing failure")
        logger.debug(f"Attempting to extract scores from content (length: {len(content)})")
        
        # Clean the content
        content_clean = content.strip()
        content_lower = content_clean.lower()
        
        # Strategy 1: Look for specific score patterns
        score_patterns = {
            "answer_relevancy_score": r'answer_relevancy_score["\s]*:?\s*(\d+)',
            "faithfulness_score": r'faithfulness_score["\s]*:?\s*(\d+)',
            "score": r'"score"["\s]*:?\s*(\d+)',
            "answer": r'"answer"["\s]*:?\s*"([^"]+)"',
            "question": r'"question"["\s]*:?\s*\[(.*?)\]'
        }
        
        extracted_data = {}
        
        for key, pattern in score_patterns.items():
            try:
                matches = re.findall(pattern, content_clean, re.IGNORECASE | re.DOTALL)
                if matches:
                    if key in ["answer_relevancy_score", "faithfulness_score", "score"]:
                        # Extract numeric score
                        try:
                            score = int(matches[0])
                            if 1 <= score <= 10:  # Valid score range
                                extracted_data[key] = score
                        except (ValueError, TypeError) as e:
                            logger.debug(f"Failed to parse score for {key}: {matches[0]} - {e}")
                            continue
                    elif key == "answer":
                        # Extract answer text
                        extracted_data[key] = matches[0]
                    elif key == "question":
                        # Extract question array
                        try:
                            # Try to parse the array content
                            questions_str = matches[0]
                            # Remove quotes and split by comma
                            questions = [q.strip().strip('"\'') for q in questions_str.split(',')]
                            extracted_data[key] = questions
                        except Exception as e:
                            logger.debug(f"Failed to parse questions for {key}: {e}")
                            pass
            except Exception as e:
                logger.debug(f"Pattern matching failed for {key}: {e}")
                continue
        
        # Strategy 2: Look for any numbers that could be scores
        if not extracted_data:
            try:
                numbers = re.findall(r'\b(\d+)\b', content_clean)
                if numbers:
                    for num_str in numbers:
                        try:
                            score = int(num_str)
                            if 1 <= score <= 10:  # Reasonable score range
                                extracted_data["score"] = score
                                break
                        except (ValueError, TypeError):
                            continue
            except Exception as e:
                logger.debug(f"Number extraction failed: {e}")
        
        # Strategy 3: Look for answer patterns in text
        if "answer" not in extracted_data:
            # Look for text that might be an answer
            answer_patterns = [
                r'answer["\s]*:?\s*"([^"]+)"',
                r'answer["\s]*:?\s*([^"]+)',
                r'([^"]{10,200})'  # Any reasonable length text
            ]
            
            for pattern in answer_patterns:
                matches = re.findall(pattern, content_clean, re.IGNORECASE)
                if matches:
                    potential_answer = matches[0].strip()
                    if len(potential_answer) > 10 and not potential_answer.lower().startswith('json'):
                        extracted_data["answer"] = potential_answer
                        break
        
        # Add reasoning
        if extracted_data:
            extracted_data["reasoning"] = "Extracted from text response using fallback parsing"
            logger.info(f"Successfully extracted data from text: {extracted_data}")
            return extracted_data
        
        # If no data extracted, raise exception instead of returning default score
        logger.error(f"Could not extract any meaningful data from response")
        logger.debug(f"Failed extraction content: {content_clean[:200]}...")
        raise ValueError(f"Failed to extract scores from text response. Content: {content_clean[:500]}...")
    
    def save_results(self, workflow_id: str, metric: str, results: Dict[str, Any]):
        """Save evaluation results"""
        result_path = self.results_dir / metric / f"{workflow_id}.json"
        with open(result_path, 'w') as f:
            json.dump(results, f, indent=2)
    
    def load_results(self, workflow_id: str, metric: str) -> Optional[Dict[str, Any]]:
        """Load evaluation results if they exist"""
        result_path = self.results_dir / metric / f"{workflow_id}.json"
        if result_path.exists():
            with open(result_path) as f:
                return json.load(f)
        return None
    
    def clear_results(self, workflow_id: str):
        """Clear all results for a workflow"""
        for metric_dir in self.results_dir.iterdir():
            if metric_dir.is_dir():
                result_path = metric_dir / f"{workflow_id}.json"
                if result_path.exists():
                    result_path.unlink() 