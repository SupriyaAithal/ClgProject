import requests
import os
import logging
import time
from typing import Dict, Any, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)


def _http_timeout(
    read_seconds: float,
    connect_seconds: Optional[float] = None,
) -> Union[float, Tuple[float, float]]:
    """Build requests timeout: short connect, long read (avoids hanging on dead host)."""
    if connect_seconds is None:
        connect_seconds = float(os.getenv("OLLAMA_CONNECT_TIMEOUT", "30"))
    return (connect_seconds, read_seconds)


class OllamaClient:
    def __init__(self, base_url: str = None, model: str = None, connect_timeout: float = None):
        # Read from environment if not provided
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL")
        self.model = model or os.getenv("OLLAMA_MODEL")
        self.connect_timeout = (
            connect_timeout
            if connect_timeout is not None
            else float(os.getenv("OLLAMA_CONNECT_TIMEOUT", "30"))
        )

        # Validate required parameters
        if not self.base_url:
            raise ValueError("OLLAMA_BASE_URL must be provided or set in environment")
        if not self.model:
            raise ValueError("OLLAMA_MODEL must be provided or set in environment")

        # Create compatible chat object (mimics OpenAI's client.chat.completions.create)
        self.chat = type('Chat', (), {
            'completions': type('Completions', (), {
                'create': self._chat_completions_create
            })()
        })()

    def chat_completions_create(self, messages: List[Dict[str, Any]], **kwargs) -> Any:
        """Direct method for compatibility."""
        return self._chat_completions_create(messages=messages, **kwargs)

    def _chat_completions_create(
        self,
        messages: List[Dict[str, Any]],
        model: Optional[str] = None,
        format: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Any:
        """Mimic OpenAI's chat.completions.create interface using Ollama /api/chat.

        Args:
            messages: List of chat messages (system / user / assistant).
            model: Override the default model for this request.
            format: Optional JSON schema dict.  When provided Ollama constrains
                the model output to match the schema (structured outputs).
            **kwargs: Extra options forwarded to Ollama (temperature, top_p,
                num_predict / max_tokens, timeout).
        """
        read_timeout = kwargs.pop('timeout', 120)
        req_timeout = _http_timeout(float(read_timeout), self.connect_timeout)

        # Build the Ollama /api/chat payload
        payload: Dict[str, Any] = {
            "model": model or self.model,
            "messages": self._normalize_messages(messages),
            "stream": False,
        }

        # Structured output: pass the JSON schema via the format key
        if format is not None:
            payload["format"] = format

        # Forward any explicit options
        options: Dict[str, Any] = {}
        if "temperature" in kwargs:
            options["temperature"] = kwargs.pop("temperature")
        if "top_p" in kwargs:
            options["top_p"] = kwargs.pop("top_p")
        max_tokens = kwargs.pop("max_tokens", kwargs.pop("num_predict", None))
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        if options:
            payload["options"] = options

        url = f"{self.base_url.rstrip('/')}/api/chat"
        t0 = time.perf_counter()
        try:
            response = requests.post(
                url,
                json=payload,
                timeout=req_timeout,
            )
        except requests.exceptions.ReadTimeout:
            logger.error(
                "Ollama read timeout after %.1fs (model=%s, connect=%ss, read=%ss). "
                "For large models (e.g. 70B) increase SYNTHETIC_DATASET_REQUEST_TIMEOUT or reduce SYNTHETIC_DATASET_MAX_CONCURRENT_REQUESTS.",
                time.perf_counter() - t0,
                payload.get("model"),
                self.connect_timeout,
                read_timeout,
            )
            raise
        except requests.exceptions.ConnectTimeout:
            logger.error(
                "Ollama connect timeout to %s (connect=%ss). Is Ollama running?",
                url,
                self.connect_timeout,
            )
            raise

        if response.status_code != 200:
            raise Exception(f"Ollama API error: {response.status_code} - {response.text}")

        result = response.json()
        content = result.get("message", {}).get("content", "")

        # Return an OpenAI-compatible response object
        return type('Response', (), {
            'choices': [type('Choice', (), {
                'message': type('Message', (), {
                    'content': content
                })()
            })()]
        })()

    @staticmethod
    def _normalize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        """Ensure each message has plain-string content (handles OpenAI list format)."""
        normalized = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    item.get("text", str(item)) for item in content
                )
            normalized.append({
                "role": msg.get("role", "user"),
                "content": content,
            })
        return normalized
