"""RAG feature implementations used by evaluation workflow."""

from __future__ import annotations
from typing import Dict, List, Tuple
import logging
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)


class RerankerManager:
    """Manages cross-encoder reranker models and notebook-compatible reranking."""

    def __init__(self, device: str = "auto") -> None:
        self.device = self._resolve_device(device)
        self._model_cache: Dict[str, Tuple[AutoModelForSequenceClassification, AutoTokenizer]] = {}

    def _resolve_device(self, device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("Reranker device set to cuda but CUDA not available. Falling back to cpu.")
            return "cpu"
        return device

    def load_reranker_model(
        self, model_name: str
    ) -> Tuple[AutoModelForSequenceClassification, AutoTokenizer]:
        """Load and cache a reranker model + tokenizer."""
        if model_name in self._model_cache:
            return self._model_cache[model_name]

        logger.info(f"Loading reranker model: {model_name} on {self.device}")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, trust_remote_code=True
        )
        model.to(self.device)
        model.eval()

        self._model_cache[model_name] = (model, tokenizer)
        return model, tokenizer

    def rerank_contexts(
        self,
        reranker: AutoModelForSequenceClassification,
        reranker_tokenizer: AutoTokenizer,
        item: Dict,
        amount_of_returned_chunks: int,
    ) -> List[Dict]:
        """
        Notebook-compatible reranking.

        Expected item format:
        {
            "question": "...",
            "retrieved_context": [{"content": [...], "chunk_id": [...]}]
        }
        """
        reranker.to(self.device)

        retrieved_contexts = item["retrieved_context"][0]["content"]
        ids = item["retrieved_context"][0]["chunk_id"]
        query = item["question"]

        pairs = [[query, context] for context in retrieved_contexts]

        with torch.no_grad():
            inputs = reranker_tokenizer(
                pairs,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=512,
            ).to(self.device)
            scores = reranker(**inputs, return_dict=True).logits.view(-1).float()

        sorted_indices = torch.argsort(scores, descending=True).tolist()
        reranked_contexts: List[Dict[str, str]] = []
        for idx in sorted_indices[:amount_of_returned_chunks]:
            reranked_contexts.append(
                {
                    "chunk_id": ids[idx],
                    "content": retrieved_contexts[idx],
                }
            )

        return reranked_contexts
