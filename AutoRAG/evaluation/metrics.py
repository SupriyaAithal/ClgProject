"""Implementation of evaluation metrics"""

from __future__ import annotations  # Enable string annotations (PEP 563)
from typing import Dict, List, Any, Tuple, Optional, TYPE_CHECKING
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
# import asyncio  # REMOVED - no async operations, all synchronous

# Use TYPE_CHECKING to avoid importing at runtime
if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

from .base import BaseEvaluator
import os
from AutoRAG.core.prompt_manager import apply_few_shot, normalize_few_shot_examples_for_prompt
from AutoRAG.evaluation.few_shot_registry import EVAL_BUILTIN_FEWSHOT
from AutoRAG.utils.logging import get_logger

# Initialize logger
logger = get_logger(__name__)
from .prompts import (
    BASELINE_ANSWER_PROMPT_EN,
    CONTEXT_ANSWER_PROMPT_EN,
    ANSWER_RELEVANCY_PROMPT_EN,
    FAITHFULNESS_PROMPT_EN,
    PRECISION_SCORE_PROMPT_EN,
    QUERY_EXPANSION_PROMPT_EN,
    HYDE_EXPANSION_PROMPT_EN,
    FAITHFULNESS_STATEMENTS_GENERATOR_PROMPT_EN,
    FAITHFULNESS_STATEMENTS_VERIFICATION_PROMPT_EN,
)

class MetricsEvaluator(BaseEvaluator):
    """Implements evaluation metrics for RAG pipeline"""
    
    def __init__(self, config, language='en', prompt_customizations: Optional[Dict[str, Any]] = None):
        """Initialize MetricsEvaluator (language parameter kept for compatibility but not used)"""
        super().__init__(config)
        # Language parameter kept for backward compatibility but all prompts are now English only
        logger.info(f"MetricsEvaluator initialized (English prompts only)")
        self.prompt_customizations: Dict[str, Any] = prompt_customizations or {}

    def _fewshot_debug_dump(self, prompt_key: str, prompt: ChatPromptTemplate, params: Dict[str, Any], mode: str, builtin_count: int, user_count: int) -> None:
        if os.getenv("AUTORAG_FEWSHOT_DEBUG", "").strip().lower() not in {"1", "true", "yes", "on"}:
            return
        try:
            msgs = prompt.format_messages(**params)
            sys_parts: List[str] = []
            for m in msgs:
                mtype = getattr(m, "type", None)
                if mtype and str(mtype).lower() == "system":
                    sys_parts.append(str(getattr(m, "content", "") or ""))
            sys_text = "\n\n".join(sys_parts).strip()
            preview = sys_text[:2000]
            logger.info(
                "[FEWSHOT_DEBUG] key=%s mode=%s builtin=%s user=%s sys_hasFewshot=%s sys_preview=%s",
                prompt_key,
                mode,
                builtin_count,
                user_count,
                ("Q:" in sys_text and "A:" in sys_text),
                preview.replace("\n", "\\n"),
            )
        except Exception as dump_exc:
            logger.warning("[FEWSHOT_DEBUG] key=%s dump_failed=%s", prompt_key, dump_exc)
    
    def _get_sentence_embedding_cls(self, text: str, model_path: str):
        """
        Get sentence embedding using CLS token extraction — matches notebook's
        get_sentence_embedding(model, tokenizer, sentence) function exactly.

        Notebook code:
            inputs = tokenizer(sentence, return_tensors='pt', truncation=True, padding=True,
                               max_length=model.config.max_position_embeddings).to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            sentence_embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        """
        import torch
        from transformers import AutoModel, AutoTokenizer

        # Cache AutoModel/AutoTokenizer per model_path
        if not hasattr(self, '_cls_models'):
            self._cls_models = {}
        if model_path not in self._cls_models:
            logger.info(f"Loading AutoModel for CLS token extraction: {model_path}")
            trust_remote = 'gte' in model_path.lower() or 'alibaba' in model_path.lower()
            auto_model = AutoModel.from_pretrained(model_path, trust_remote_code=trust_remote)
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            self._cls_models[model_path] = (auto_model, tokenizer)

        auto_model, tokenizer = self._cls_models[model_path]
        device = torch.device('cpu')
        auto_model.to(device)

        inputs = tokenizer(
            text, return_tensors='pt', truncation=True, padding=True,
            max_length=auto_model.config.max_position_embeddings
        ).to(device)

        with torch.no_grad():
            outputs = auto_model(**inputs)

        # CLS token is at index 0
        sentence_embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        return sentence_embedding

    def evaluate_answer_similarity(self,
                                 query: str,
                                 ground_truth: str,
                                 generated_answer: str,
                                 model: SentenceTransformer) -> Tuple[float, float]:
        """
        Evaluate answer similarity using CLS token extraction (matching notebook).

        Notebook uses get_sentence_embedding() with AutoModel + CLS token,
        NOT SentenceTransformer.encode() (which uses mean pooling).
        Returns (similarity_score, exact_match_score)
        """
        # Skip if no answer
        if generated_answer == "No Answer":
            logger.debug(f"Answer similarity: 0.0 (No Answer)")
            return 0.0, 0.0

        # Determine model_path from the SentenceTransformer model
        # SentenceTransformer stores the model name/path
        model_path = None
        if hasattr(model, 'model_card_data') and hasattr(model.model_card_data, 'model_id'):
            model_path = model.model_card_data.model_id
        if not model_path and hasattr(model, '_model_card_vars'):
            model_path = model._model_card_vars.get('model_id')
        if not model_path:
            # Try to get from model name attribute
            for attr in ['model_name_or_path', '_model_name_or_path']:
                if hasattr(model, attr):
                    model_path = getattr(model, attr)
                    break
        if not model_path:
            # Fallback: check the modules for the model path
            if hasattr(model, '_modules') and '0' in model._modules:
                transformer = model._modules['0']
                if hasattr(transformer, 'auto_model') and hasattr(transformer.auto_model, 'name_or_path'):
                    model_path = transformer.auto_model.name_or_path

        if not model_path:
            logger.warning("Could not determine model_path from SentenceTransformer; falling back to SentenceTransformer.encode()")
            truth_embedding = model.encode([ground_truth], batch_size=1, show_progress_bar=False, convert_to_numpy=True)
            answer_embedding = model.encode([generated_answer], batch_size=1, show_progress_bar=False, convert_to_numpy=True)
        else:
            # Use CLS token extraction (notebook behavior)
            truth_embedding = self._get_sentence_embedding_cls(ground_truth, model_path)
            answer_embedding = self._get_sentence_embedding_cls(generated_answer, model_path)

        # Calculate similarity - matches notebook exactly (raw cosine similarity)
        similarity = cosine_similarity(truth_embedding, answer_embedding)[0][0]

        # Defensive clamping for floating-point errors
        if similarity < -1.0 or similarity > 1.0:
            similarity = max(-1.0, min(1.0, similarity))

        # Calculate exact match score - matches notebook: exact_match_score() function
        # Notebook does NOT lowercase tokens - uses .split() directly
        truth_tokens = set(ground_truth.split())
        answer_tokens = set(generated_answer.split())
        matching_tokens = truth_tokens.intersection(answer_tokens)
        exact_match = len(matching_tokens) / len(answer_tokens) if answer_tokens else 0.0

        return float(similarity), float(exact_match)
    
    def evaluate_answer_relevancy(self,
                                query: str,
                                ground_truth: str,
                                generated_answer: str) -> Dict[str, Any]:
        """Evaluate answer relevancy using LLM"""
        if generated_answer == "No Answer":
            return {"answer_relevancy_score": 0, "reasoning": "No answer provided"}
            
        prompt = ANSWER_RELEVANCY_PROMPT_EN
        return self._query_llm(
            prompt,
            {
                "query": query,
                "llm_truth": ground_truth,
                "llm_answer": generated_answer
            },
            use_evaluation_model=True
        )
    
    def evaluate_faithfulness(self,
                            query: str,
                            retrieved_contexts: List[str],
                            generated_answer: str) -> Dict[str, Any]:
        """Evaluate faithfulness of generated answer to retrieved contexts"""
        if generated_answer == "No Answer":
            return {"faithfulness_score": 0, "reasoning": "No answer provided"}
            
        prompt = FAITHFULNESS_PROMPT_EN
        return self._query_llm(
            prompt,
            {
                "query": query,
                "retrieved_context": retrieved_contexts,
                "llm_answer": generated_answer
            },
            use_evaluation_model=True
        )
    
    def evaluate_precision(self,
                         query: str,
                         retrieved_contexts: List[str]) -> List[Dict[str, Any]]:
        """Evaluate precision of retrieved contexts"""
        prompt = PRECISION_SCORE_PROMPT_EN
        return self._query_llm(
            prompt,
            {
                "query": query,
                "retrieved_context": retrieved_contexts
            },
            use_evaluation_model=True
        )
    
    def generate_baseline_answer(self, query: str) -> str:
        """Generate answer without context"""
        prompt = BASELINE_ANSWER_PROMPT_EN
        result = self._query_llm(
            prompt,
            {"query": query}
        )
        return result["answer"]
    
    def generate_answer_with_context(self,
                                   query: str,
                                   contexts: List[str]) -> str:
        """Generate answer using retrieved contexts"""
        prompt = CONTEXT_ANSWER_PROMPT_EN
        result = self._query_llm(
            prompt,
            {
                "query": query,
                "the_context": contexts
            }
        )
        return result["answer"]
    
    def expand_query(self, query: str) -> List[str]:
        """Expand query using LLM"""
        prompt_key = "query_expansion"
        cfg = (self.prompt_customizations or {}).get("evaluation_prompts", {}).get(prompt_key, {}) or {}
        mode = str(cfg.get("mode", "append")).lower()
        user_examples = cfg.get("examples", []) or []
        builtin = EVAL_BUILTIN_FEWSHOT.get(prompt_key, []) or []
        examples = normalize_few_shot_examples_for_prompt(prompt_key, user_examples)
        prompt = apply_few_shot(
            QUERY_EXPANSION_PROMPT_EN,
            examples,
        )
        self._fewshot_debug_dump(prompt_key, prompt, {"given_question": query}, mode, len(builtin), len(user_examples))
        result = self._query_llm(
            prompt,
            {"given_question": query}
        )
        return result["question"]
    
    def generate_hyde_answer(self, query: str) -> str:
        """Generate hypothetical answer for HyDE.

        Notebook behavior: run_query_hyde returns result.content (raw LLM string output).
        This raw string is embedded directly: embedding_model.encode([hyde]).
        We must return the raw LLM response string, NOT the parsed answer.

        Notebook code:
            chain = prompt | llm
            result = queryErrorHandler(chain, parameters)
            return result.content
        """
        prompt_key = "hyde_expansion"
        cfg = (self.prompt_customizations or {}).get("evaluation_prompts", {}).get(prompt_key, {}) or {}
        mode = str(cfg.get("mode", "append")).lower()
        user_examples = cfg.get("examples", []) or []
        builtin = EVAL_BUILTIN_FEWSHOT.get(prompt_key, []) or []
        examples = normalize_few_shot_examples_for_prompt(prompt_key, user_examples)
        prompt = apply_few_shot(
            HYDE_EXPANSION_PROMPT_EN,
            examples,
        )
        self._fewshot_debug_dump(prompt_key, prompt, {"given_question": query}, mode, len(builtin), len(user_examples))
        # Use chain approach matching notebook: chain = prompt | llm
        chain = prompt | self.llm_generation
        result = chain.invoke({"given_question": query})
        # Extract raw content string (before JSON parsing)
        if hasattr(result, 'content'):
            return result.content
        elif isinstance(result, str):
            return result
        else:
            return str(result)
    
    def calculate_hit_rates(self, precision_scores: List[float]) -> Dict[str, float]:
        """Calculate hit rates at different k values"""
        hit_rate_1 = 1.0 if precision_scores[0] == 1 else 0.0
        
        hit_rate_5 = 0.0
        for i in range(5):
            if precision_scores[i] == 1:
                hit_rate_5 = 1.0
                break
                
        hit_rate_10 = 0.0
        for i in range(10):
            if precision_scores[i] == 1:
                hit_rate_10 = 1.0
                break
                
        return {
            "hit_rate_1": hit_rate_1,
            "hit_rate_5": hit_rate_5,
            "hit_rate_10": hit_rate_10
        }
    
    def calculate_map(self, precision_scores: List[float]) -> float:
        """Calculate Mean Average Precision"""
        relevant_docs = []
        map_score = 0.0
        
        for i, score in enumerate(precision_scores):
            if score == 1:
                relevant_docs.append(1)
                map_score += len(relevant_docs) / (i + 1)
                
        return map_score / len(precision_scores) if precision_scores else 0.0
    
    def evaluate_precision_embedding(self,
                                   query: str,
                                   retrieved_contexts: List[str],
                                   ground_truth_contexts: List[str],
                                   model: SentenceTransformer,
                                   similarity_threshold: float = 0.75) -> List[int]:
        """
        Evaluate precision using embedding similarity - matches notebook behavior.

        This matches the notebook logic:
        1. For each ground truth chunk, calculate similarity with all retrieved chunks (cosine similarity).
        2. Apply threshold (default 0.75) to raw cosine similarity in [-1, 1] to convert to binary relevance (no normalization to [0, 1]).
        3. If multiple ground truth chunks, aggregate by OR logic (if any GT chunk matches a retrieved chunk, mark as relevant).
        """
        # Validation: Check inputs
        if not retrieved_contexts:
            logger.warning("No retrieved contexts provided for precision evaluation")
            return []
            
        if not ground_truth_contexts:
            logger.warning(f"No ground truth contexts provided for query: {query[:50]}...")
            return [0] * len(retrieved_contexts)
            
        if not model:
            logger.error("No embedding model provided for precision evaluation")
            return [0] * len(retrieved_contexts)
            
        # Filter out empty ground truth contexts
        valid_ground_truth = [ctx for ctx in ground_truth_contexts if ctx and ctx.strip()]
        if not valid_ground_truth:
            logger.warning(f"All ground truth contexts are empty for query: {query[:50]}...")
            return [0] * len(retrieved_contexts)
            
        logger.debug(f"Evaluating precision: {len(retrieved_contexts)} retrieved vs {len(valid_ground_truth)} ground truth contexts")

        # DIAGNOSTIC: Check for data leakage - compare retrieved vs ground truth chunks
        data_leakage_detected = False
        for retrieved_idx, retrieved_chunk in enumerate(retrieved_contexts[:5]):  # Check first 5
            for gt_idx, gt_chunk in enumerate(valid_ground_truth):
                if retrieved_chunk == gt_chunk:
                    logger.warning(f"⚠️ DATA LEAKAGE DETECTED: Retrieved chunk {retrieved_idx} is IDENTICAL to ground truth {gt_idx}")
                    logger.warning(f"   Retrieved: {retrieved_chunk[:100]}...")
                    logger.warning(f"   Ground truth: {gt_chunk[:100]}...")
                    data_leakage_detected = True
        
        # Initialize with zeros
        final_precision_scores = [0] * len(retrieved_contexts)
        
        # DIAGNOSTIC: Track raw similarity scores for inspection
        raw_similarities = [[] for _ in range(len(retrieved_contexts))]

        try:
            # Process each ground truth chunk
            for gt_idx, ground_truth_chunk in enumerate(valid_ground_truth):
                try:
                    ground_truth_embedding = model.encode(
                        [ground_truth_chunk],
                        batch_size=1,
                        show_progress_bar=False,
                        convert_to_numpy=True
                    )

                    # Calculate similarity with each retrieved chunk
                    for i, retrieved_chunk in enumerate(retrieved_contexts):
                        try:
                            retrieved_embedding = model.encode(
                                [retrieved_chunk],
                                batch_size=1,
                                show_progress_bar=False,
                                convert_to_numpy=True
                            )
                            similarity = cosine_similarity(ground_truth_embedding, retrieved_embedding)[0][0]
                            original_similarity = similarity
                            # Clamp raw cosine to [-1, 1] (defensive); threshold is applied to raw cosine (notebook behavior)
                            similarity = max(-1.0, min(1.0, similarity))
                            if original_similarity < -1.0 or original_similarity > 1.0:
                                logger.warning(f"⚠️ OUT-OF-BOUNDS SIMILARITY in precision: {original_similarity:.6f} (clamped to {similarity:.6f})")

                            raw_similarities[i].append(similarity)

                            # Apply threshold to raw cosine (notebook: 0.75 on raw cosine)
                            if similarity > similarity_threshold:
                                final_precision_scores[i] = 1
                                
                        except Exception as e:
                            logger.warning(f"Error calculating similarity for retrieved context {i}: {e}")
                            continue
                            
                except Exception as e:
                    logger.warning(f"Error encoding ground truth context {gt_idx}: {e}")
                    continue
            
            # DIAGNOSTIC: Log raw similarity scores if all precision scores are 1
            if all(score == 1 for score in final_precision_scores):
                logger.warning("🔍 ALL PRECISION SCORES ARE 1 - Investigating similarities...")
                logger.warning(f"   Query: {query[:100]}...")
                logger.warning(f"   Threshold: {similarity_threshold} (chunks above this are marked as relevant)")
                logger.warning(f"   Data leakage detected: {data_leakage_detected}")
                
                # Log max similarity for each retrieved chunk
                max_similarities = [max(sims) if sims else 0.0 for sims in raw_similarities]
                logger.warning(f"   Max similarities per retrieved chunk: {[f'{s:.3f}' for s in max_similarities]}")
                
                # Analyze similarity distribution relative to threshold
                all_similarities = [s for sims in raw_similarities for s in sims if sims]
                if all_similarities:
                    min_sim = min(all_similarities)
                    avg_sim = sum(all_similarities) / len(all_similarities)
                    logger.warning(f"   Similarity stats: min={min_sim:.3f}, avg={avg_sim:.3f}, threshold={similarity_threshold}")
                    above_threshold_count = sum(1 for s in max_similarities if s > similarity_threshold)
                    logger.warning(f"   Chunks above threshold ({similarity_threshold}): {above_threshold_count}/{len(retrieved_contexts)}")
                
                # Log if any similarities are > 0.99 (nearly identical)
                extremely_high = [i for i, s in enumerate(max_similarities) if s > 0.99]
                if extremely_high:
                    logger.warning(f"   ⚠️ EXTREMELY HIGH similarities (>0.99) for chunks: {extremely_high}")
                    for idx in extremely_high[:3]:  # Show first 3
                        logger.warning(f"     Chunk {idx} max similarity: {max_similarities[idx]:.4f}")
                        if data_leakage_detected:
                            logger.warning(f"     Retrieved: {retrieved_contexts[idx][:150]}...")
                    
        except Exception as e:
            logger.error(f"Error in precision embedding evaluation: {e}")
            return [0] * len(retrieved_contexts)

        return final_precision_scores
    
    def evaluate_exact_match_enhanced(self,
                                    ground_truth: str,
                                    generated_answer: str) -> float:
        """
        Enhanced exact match scoring exactly as implemented in notebook
        
        Note: Matches notebook implementation exactly - does NOT lowercase tokens.
        The notebook uses: set(generated_text.split()) without .lower()
        """
        if generated_answer == "No Answer":
            return 0.0
        
        # Tokenize both texts - NO lowercasing to match notebook exactly
        ground_truth_tokens = set(ground_truth.split())
        generated_tokens = set(generated_answer.split())
        
        # Calculate intersection
        exact_matches = ground_truth_tokens.intersection(generated_tokens)
        
        # Calculate exact match score as ratio of matched words to total words in generated text
        if len(generated_tokens) == 0:
            return 0.0
            
        exact_match_score = len(exact_matches) / len(generated_tokens)
        return float(exact_match_score)
    
    def evaluate_baseline_answer(self, query: str) -> str:
        """
        Generate baseline answer without context - exact implementation from notebook
        """
        from .prompts import BASELINE_ANSWER_PROMPT_EN
        
        result = self._query_llm(
            BASELINE_ANSWER_PROMPT_EN,
            {"query": query}
        )
        return result.get("answer", "No Answer")
    
    def calculate_hit_rates_enhanced(self, precision_scores: List[float]) -> Dict[str, float]:
        """
        Enhanced hit rate calculation exactly as in notebook
        """
        if not precision_scores:
            return {"hit_rate_1": 0.0, "hit_rate_5": 0.0, "hit_rate_10": 0.0}
            
        # Hit rate @ 1
        hit_rate_1 = 1.0 if len(precision_scores) > 0 and precision_scores[0] == 1 else 0.0
        
        # Hit rate @ 5
        hit_rate_5 = 0.0
        for i in range(min(5, len(precision_scores))):
            if precision_scores[i] == 1:
                hit_rate_5 = 1.0
                break
                
        # Hit rate @ 10
        hit_rate_10 = 0.0
        for i in range(min(10, len(precision_scores))):
            if precision_scores[i] == 1:
                hit_rate_10 = 1.0
                break
                
        return {
            "hit_rate_1": hit_rate_1,
            "hit_rate_5": hit_rate_5,
            "hit_rate_10": hit_rate_10
        }
    
    def calculate_map_enhanced(self, precision_scores: List[float]) -> float:
        """
        Enhanced MAP calculation exactly as implemented in notebook
        
        Formula matches notebook:
        for i, value in enumerate(item['retrieved_context_precision']):
            if(value == 1):
                map_relevant_docs.append(1)
                map_temp = map_temp + (len(map_relevant_docs)/(i+1))
        map_value.append(map_temp / len(item['retrieved_context_precision']))
        """
        if not precision_scores:
            logger.debug("MAP calculation: Empty precision scores, returning 0.0")
            return 0.0

        relevant_docs = []
        map_score = 0.0
        num_relevant = 0

        for i, score in enumerate(precision_scores):
            if score == 1:
                relevant_docs.append(1)
                num_relevant += 1
                contribution = num_relevant / (i + 1)
                map_score += contribution
                logger.debug(f"MAP: Position {i+1} is relevant (score=1), contribution={contribution:.4f}, cumulative={map_score:.4f}")

        # DIAGNOSTIC: Log MAP calculation details
        denominator = len(precision_scores)
        map_result = map_score / denominator if denominator > 0 else 0.0
        
        logger.debug(f"MAP calculation: sum={map_score:.4f}, denominator={denominator}, num_relevant={num_relevant}, result={map_result:.4f}")
        
        # Validate result
        if map_result < 0 or map_result > 1:
            logger.warning(f"⚠️ INVALID MAP SCORE: {map_result} (should be 0-1)")
        elif map_result > 0 and num_relevant == 0:
            logger.warning(f"⚠️ SUSPICIOUS: MAP={map_result} > 0 but num_relevant=0")
        
        return map_result

    def calculate_accuracy_at_k(self, precision_scores: List[float], k: int) -> float:
        """
        Calculate accuracy@k - same as hit_rate@k in notebook
        Returns 1.0 if any of the top k results is relevant, 0.0 otherwise
        """
        if not precision_scores or len(precision_scores) < k:
            # If we don't have enough scores, check what we have
            k = min(k, len(precision_scores)) if precision_scores else 0

        if k == 0:
            return 0.0

        # Check if any of top k are relevant
        for i in range(k):
            if precision_scores[i] == 1:
                return 1.0
        return 0.0

    def calculate_recall_at_k(self, precision_scores: List[float], k: int, total_relevant: int = 1) -> float:
        """
        Calculate recall@k
        In notebook context: total_relevant is typically 1 (one ground truth per query)
        Recall = (number of relevant docs retrieved in top k) / total_relevant
        """
        if not precision_scores or k == 0:
            return 0.0

        k = min(k, len(precision_scores))
        retrieved_relevant = sum(precision_scores[:k])

        return retrieved_relevant / total_relevant if total_relevant > 0 else 0.0

    def calculate_ndcg_at_k(self, precision_scores: List[float], k: int = 10) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain@k (NDCG@k)
        Primary metric in the Jupyter notebook

        DCG = sum(rel_i / log2(i + 1)) for i in [1, k]
        IDCG = DCG of ideal ranking (all relevant docs first)
        NDCG = DCG / IDCG
        """
        if not precision_scores:
            return 0.0

        k = min(k, len(precision_scores))

        # Calculate DCG@k
        dcg = 0.0
        for i in range(k):
            relevance = precision_scores[i]  # Binary: 0 or 1
            # Position starts at 1, not 0
            dcg += relevance / np.log2(i + 2)  # i+2 because i starts at 0

        # Calculate IDCG@k (ideal ranking - all relevant docs first)
        # Sort precision scores in descending order for ideal ranking
        ideal_scores = sorted(precision_scores[:k], reverse=True)
        idcg = 0.0
        for i in range(k):
            relevance = ideal_scores[i]
            idcg += relevance / np.log2(i + 2)

        # Normalize
        if idcg == 0.0:
            return 0.0

        return dcg / idcg

    def calculate_mrr_at_k(self, precision_scores: List[float], k: int = 10) -> float:
        """
        Calculate Mean Reciprocal Rank@k (MRR@k)
        MRR = 1 / rank_of_first_relevant_document
        If no relevant document in top k, MRR = 0
        """
        if not precision_scores:
            return 0.0

        k = min(k, len(precision_scores))

        # Find the rank of the first relevant document
        for i in range(k):
            if precision_scores[i] == 1:
                # Rank is i+1 (1-indexed)
                return 1.0 / (i + 1)

        # No relevant document found in top k
        return 0.0

    def calculate_all_ir_metrics(self, precision_scores: List[float]) -> Dict[str, float]:
        """
        Calculate all Information Retrieval metrics from Jupyter notebook

        Returns metrics matching the notebook output:
        - accuracy@1, @3, @5, @10
        - precision@1, @3, @5, @10
        - recall@1, @3, @5, @10
        - ndcg@10 (primary metric)
        - mrr@10
        - map@100
        """
        if not precision_scores:
            return {
                "accuracy@1": 0.0, "accuracy@3": 0.0, "accuracy@5": 0.0, "accuracy@10": 0.0,
                "precision@1": 0.0, "precision@3": 0.0, "precision@5": 0.0, "precision@10": 0.0,
                "recall@1": 0.0, "recall@3": 0.0, "recall@5": 0.0, "recall@10": 0.0,
                "ndcg@10": 0.0,
                "mrr@10": 0.0,
                "map@100": 0.0
            }

        # Extend precision_scores to 100 if needed for map@100
        extended_scores = precision_scores + [0] * max(0, 100 - len(precision_scores))

        # Calculate k values for precision@k - when fewer than k scores exist, 
        # divide by actual length (not k) to match notebook behavior
        # Notebook: avg = sum(item['retrieved_context_precision']) / len(item['retrieved_context_precision'])
        k_1 = min(1, len(precision_scores))
        k_3 = min(3, len(precision_scores))
        k_5 = min(5, len(precision_scores))
        k_10 = min(10, len(precision_scores))

        return {
            # Accuracy@k (same as hit_rate@k)
            "accuracy@1": self.calculate_accuracy_at_k(precision_scores, 1),
            "accuracy@3": self.calculate_accuracy_at_k(precision_scores, 3),
            "accuracy@5": self.calculate_accuracy_at_k(precision_scores, 5),
            "accuracy@10": self.calculate_accuracy_at_k(precision_scores, 10),

            # Precision@k (average of top k binary scores)
            # Note: When fewer than k scores exist, divide by actual length (not k) to match notebook behavior
            # Notebook: avg = sum(item['retrieved_context_precision']) / len(item['retrieved_context_precision'])
            "precision@1": sum(precision_scores[:k_1]) / k_1 if k_1 > 0 else 0.0,
            "precision@3": sum(precision_scores[:k_3]) / k_3 if k_3 > 0 else 0.0,
            "precision@5": sum(precision_scores[:k_5]) / k_5 if k_5 > 0 else 0.0,
            "precision@10": sum(precision_scores[:k_10]) / k_10 if k_10 > 0 else 0.0,

            # Recall@k (for single ground truth, same as accuracy)
            "recall@1": self.calculate_recall_at_k(precision_scores, 1, total_relevant=1),
            "recall@3": self.calculate_recall_at_k(precision_scores, 3, total_relevant=1),
            "recall@5": self.calculate_recall_at_k(precision_scores, 5, total_relevant=1),
            "recall@10": self.calculate_recall_at_k(precision_scores, 10, total_relevant=1),

            # Primary metrics
            "ndcg@10": self.calculate_ndcg_at_k(precision_scores, 10),
            "mrr@10": self.calculate_mrr_at_k(precision_scores, 10),
            "map@100": self.calculate_map_enhanced(extended_scores[:100])
        } 