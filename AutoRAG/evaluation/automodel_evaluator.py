"""
AutoModel-Based Evaluator
Alternative evaluation implementation using transformers.AutoModel instead of SentenceTransformer.
This provides better control, avoids multiprocessing issues, and works with any HuggingFace model.
"""

import os

# Set environment variables BEFORE importing torch
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import torch
import gc
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import json
import logging
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoTokenizer, AutoModelForSequenceClassification

# Set torch threading at module level BEFORE any torch operations
try:
    torch.set_num_threads(1)
except:
    pass  # Already set

logger = logging.getLogger(__name__)


class AutoModelEvaluator:
    """
    Evaluator using transformers.AutoModel for embedding generation.

    Key advantages over SentenceTransformer:
    1. Uses AutoModel for embedding generation - works with any HF model
    2. Manual CLS token extraction - full control over embedding process
    3. Explicit device management - GPU/MPS/CPU
    4. No multiprocessing pools - thread-safe by design
    5. Single model instance with caching - memory efficient
    """

    def __init__(self, device: str = None):
        """
        Initialize evaluator.

        Args:
            device: Device to use ('cuda', 'mps', or 'cpu'). Auto-detected if None.
        """
        # Determine device
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            elif torch.backends.mps.is_available():
                self.device = torch.device('mps')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)

        logger.info(f"AutoModelEvaluator initialized on device: {self.device}")

        # Model cache
        self._models = {}
        self._tokenizers = {}

        # Try to set threading (might already be set at module level)
        try:
            torch.set_num_threads(1)
        except:
            pass  # Already set

        # Don't call set_num_interop_threads - it fails if parallel work started
        # Instead rely on module-level configuration

    def get_sentence_embedding(self, model: AutoModel, tokenizer: AutoTokenizer,
                               sentence: str) -> np.ndarray:
        """
        Get sentence embedding by extracting the CLS token.

        This method extracts embeddings from the [CLS] token (first token)
        instead of using SentenceTransformer's encode() method.

        Args:
            model: The AutoModel instance
            tokenizer: The tokenizer
            sentence: Text to encode

        Returns:
            Numpy array of shape (1, embedding_dim)
        """
        # Tokenize and move to device
        inputs = tokenizer(
            sentence,
            return_tensors='pt',
            truncation=True,
            padding=True,
            max_length=model.config.max_position_embeddings
        ).to(self.device)

        # Get embeddings without gradient computation
        with torch.no_grad():
            outputs = model(**inputs)

        # Extract CLS token embedding (first token) and move to CPU
        sentence_embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()

        return sentence_embedding

    def encode(self, sentences, batch_size=32, show_progress_bar=False,
               convert_to_numpy=True, normalize_embeddings=False):
        """
        Encode sentences to embeddings (SentenceTransformer-compatible API).

        This method provides compatibility with code expecting SentenceTransformer.
        It uses the model name stored during initialization or defaults to the
        first loaded model.

        Args:
            sentences: Single sentence (str) or list of sentences
            batch_size: Batch size (ignored - we process one at a time)
            show_progress_bar: Whether to show progress (ignored)
            convert_to_numpy: Whether to return numpy arrays (always True)
            normalize_embeddings: Whether to normalize (not implemented)

        Returns:
            Numpy array of embeddings
        """
        # Handle single string input
        if isinstance(sentences, str):
            sentences = [sentences]

        # Use the first loaded model, or raise error if no model loaded
        if not self._models:
            raise RuntimeError("No model loaded. Call load_model_and_tokenizer() first.")

        model_name = list(self._models.keys())[0]
        model, tokenizer = self._models[model_name], self._tokenizers[model_name]

        # Encode each sentence
        embeddings = []
        for sentence in sentences:
            emb = self.get_sentence_embedding(model, tokenizer, sentence)
            embeddings.append(emb[0])  # Remove extra dimension

        # Stack into array
        embeddings = np.array(embeddings)

        return embeddings

    def load_model_and_tokenizer(self, model_name: str) -> Tuple[AutoModel, AutoTokenizer]:
        """
        Load model and tokenizer (with caching).

        Args:
            model_name: HuggingFace model name

        Returns:
            Tuple of (model, tokenizer)
        """
        # Check cache
        if model_name in self._models:
            return self._models[model_name], self._tokenizers[model_name]

        logger.info(f"Loading model: {model_name}")

        try:
            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

            # Load model
            model = AutoModel.from_pretrained(model_name, trust_remote_code=True)

            # Move to device
            model.to(self.device)

            # Set to evaluation mode
            model.eval()

            # Cache
            self._models[model_name] = model
            self._tokenizers[model_name] = tokenizer

            logger.info(f"Successfully loaded model: {model_name} on {self.device}")

            return model, tokenizer

        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            raise

    def evaluate_precision(self,
                          query: str,
                          retrieved_contexts: List[str],
                          ground_truth_contexts: List[str],
                          model_name: str,
                          similarity_threshold: float = 0.75) -> List[int]:
        """
        Evaluate precision using embedding similarity.

        Evaluation logic:
        1. For each ground truth chunk, calculate similarity with all retrieved chunks
        2. Apply threshold (0.75) to convert to binary relevance
        3. If multiple ground truth chunks, aggregate by OR logic

        Args:
            query: The query string
            retrieved_contexts: List of retrieved context strings
            ground_truth_contexts: List of ground truth context strings
            model_name: Name of embedding model to use
            similarity_threshold: Threshold for relevance (default 0.75 as in notebook)

        Returns:
            List of binary relevance scores (0 or 1) for each retrieved context
        """
        # Load model and tokenizer
        model, tokenizer = self.load_model_and_tokenizer(model_name)

        # Initialize precision array
        precision_array = []

        # For each ground truth context
        for gt_context in ground_truth_contexts:
            # Get ground truth embedding
            gt_embedding = self.get_sentence_embedding(model, tokenizer, gt_context)

            # Calculate similarity with each retrieved context
            context_similarities = []
            for retrieved_context in retrieved_contexts:
                # Get retrieved context embedding
                retrieved_embedding = self.get_sentence_embedding(model, tokenizer, retrieved_context)

                # Calculate cosine similarity
                similarity = cosine_similarity(gt_embedding, retrieved_embedding)[0][0]
                context_similarities.append(similarity)

            precision_array.append(context_similarities)

        # Aggregate using OR logic (if any GT matches, mark as relevant)
        num_retrieved = len(retrieved_contexts)
        final_precision = [0] * num_retrieved

        if len(precision_array) > 1:
            # Multiple ground truth contexts - use OR logic
            for similarities in precision_array:
                for i in range(num_retrieved):
                    if similarities[i] > similarity_threshold:
                        final_precision[i] = 1
        else:
            # Single ground truth context
            for i in range(num_retrieved):
                if precision_array[0][i] > similarity_threshold:
                    final_precision[i] = 1

        return final_precision

    def evaluate_answer_similarity(self,
                                   ground_truth: str,
                                   generated_answer: str,
                                   model_name: str) -> Tuple[float, float]:
        """
        Evaluate answer similarity using embedding model.

        Returns:
            Tuple of (similarity_score, exact_match_score)
        """
        # Skip if no answer
        if generated_answer == "No Answer":
            return 0.0, 0.0

        # Load model and tokenizer
        model, tokenizer = self.load_model_and_tokenizer(model_name)

        # Get embeddings
        truth_embedding = self.get_sentence_embedding(model, tokenizer, ground_truth)
        answer_embedding = self.get_sentence_embedding(model, tokenizer, generated_answer)

        # Calculate similarity
        similarity = cosine_similarity(truth_embedding, answer_embedding)[0][0]

        # Calculate exact match score
        truth_tokens = set(ground_truth.split())
        answer_tokens = set(generated_answer.split())
        exact_matches = truth_tokens.intersection(answer_tokens)

        if len(answer_tokens) == 0:
            exact_match = 0.0
        else:
            exact_match = len(exact_matches) / len(answer_tokens)

        return float(similarity), float(exact_match)

    def cleanup(self):
        """Clean up models and free memory."""
        logger.info("Cleaning up models...")

        # Clear model cache
        for model_name in list(self._models.keys()):
            del self._models[model_name]
            del self._tokenizers[model_name]

        self._models.clear()
        self._tokenizers.clear()

        # Force garbage collection
        gc.collect()

        # Clear CUDA cache if using GPU
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info("Cleanup complete")

    def __del__(self):
        """Destructor to ensure cleanup."""
        try:
            self.cleanup()
        except:
            pass


def evaluate_single_query(evaluator: AutoModelEvaluator,
                         query: Dict[str, Any],
                         retrieved_contexts: List[str],
                         ground_truth_contexts: List[str],
                         generated_answer: str,
                         model_name: str) -> Dict[str, Any]:
    """
    Evaluate a single query using the AutoModel-based evaluator.

    Args:
        evaluator: AutoModelEvaluator instance
        query: Query dictionary with 'question' and 'answer'
        retrieved_contexts: List of retrieved context strings
        ground_truth_contexts: List of ground truth context strings
        generated_answer: Generated answer from RAG system
        model_name: Name of embedding model to use

    Returns:
        Dictionary with evaluation metrics
    """
    results = {
        'question': query['question'],
        'ground_truth': query['answer'],
        'generated_answer': generated_answer,
        'precision': None,
        'answer_similarity': None,
        'exact_match': None
    }

    try:
        # Evaluate precision
        precision = evaluator.evaluate_precision(
            query['question'],
            retrieved_contexts,
            ground_truth_contexts,
            model_name
        )
        results['precision'] = precision

        # Evaluate answer similarity
        similarity, exact_match = evaluator.evaluate_answer_similarity(
            query['answer'],
            generated_answer,
            model_name
        )
        results['answer_similarity'] = similarity
        results['exact_match'] = exact_match

    except Exception as e:
        logger.error(f"Error evaluating query: {e}", exc_info=True)
        results['error'] = str(e)

    return results


# Utility function for exact match scoring
def exact_match_score(generated_text: str, retrieved_text: str) -> float:
    """
    Computes exact match score between two texts.

    Args:
        generated_text: Generated text
        retrieved_text: Retrieved/reference text

    Returns:
        Exact match score (float)
    """
    generated_tokens = set(generated_text.split())
    retrieved_tokens = set(retrieved_text.split())

    exact_matches = generated_tokens.intersection(retrieved_tokens)

    if len(generated_tokens) == 0:
        return 0.0

    return len(exact_matches) / len(generated_tokens)
