import os
from typing import Optional
from pathlib import Path

# Load environment variables from the consolidated .env file
try:
    from dotenv import load_dotenv
    current_file = Path(__file__).resolve()
    backend_dir = current_file.parent
    app_dir = backend_dir.parent
    project_root = app_dir.parent

    # Try to find .env in common locations
    env_locations = [
        project_root / 'AutoRAG' / '.env',  # AutoRAG/.env
        project_root / '.env',  # project root
        app_dir / '.env',  # app/.env
        backend_dir / '.env'  # app/backend/.env
    ]

    for env_file in env_locations:
        if env_file.exists():
            load_dotenv(str(env_file))
            break
except ImportError:
    pass

class LLMConfig:
    def __init__(self):
        # Support both Ollama and OpenAI
        self.use_local_models = os.getenv("USE_LOCAL_MODELS", "false").lower() == "true"
        use_ollama_env = os.getenv("USE_OLLAMA")
        if use_ollama_env is None:
            self.use_ollama = self.use_local_models
        else:
            self.use_ollama = use_ollama_env.lower() == "true"
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL")
        self.ollama_model = os.getenv("OLLAMA_MODEL")
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.synthetic_dataset_max_concurrent_requests = int(
            os.getenv("SYNTHETIC_DATASET_MAX_CONCURRENT_REQUESTS", "2")
        )
        self.synthetic_dataset_max_tokens_per_batch = int(
            os.getenv("SYNTHETIC_DATASET_MAX_TOKENS_PER_BATCH", "1500")
        )
        self.synthetic_dataset_retry_attempts = int(
            os.getenv("SYNTHETIC_DATASET_RETRY_ATTEMPTS", "3")
        )
        self.synthetic_dataset_request_timeout = int(
            os.getenv("SYNTHETIC_DATASET_REQUEST_TIMEOUT", "180")
        )
        self.synthetic_dataset_use_async = os.getenv(
            "SYNTHETIC_DATASET_USE_ASYNC", "true"
        ).lower() == "true"
        # TCP connect timeout for Ollama HTTP client (read timeout is per-call, often SYNTHETIC_DATASET_*)
        self.ollama_connect_timeout = float(
            os.getenv("OLLAMA_CONNECT_TIMEOUT", "30")
        )

        # Set defaults if not provided
        if not self.ollama_base_url:
            self.ollama_base_url = "http://localhost:11434"
            
        if not self.ollama_model:
            self.ollama_model = "llama3.1:8b"
        
        # Validate configuration based on selected provider
        if self.use_ollama or self.use_local_models:
            if not self.ollama_base_url:
                raise ValueError("OLLAMA_BASE_URL configuration failed")
            if not self.ollama_model:
                raise ValueError("OLLAMA_MODEL configuration failed")
        else:
            if not self.openai_api_key:
                raise ValueError("OPENAI_API_KEY configuration failed")

# Global config instance
llm_config = LLMConfig()