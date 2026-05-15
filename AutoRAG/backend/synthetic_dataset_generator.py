"""
Synthetic Dataset Generator

This module implements the synthetic dataset generation workflow from the Jupyter notebook
1_synthetic_dataset_gen.ipynb. It generates high-quality medical questions and answers from
document chunks using Ollama (default) or OpenAI.

The workflow follows these steps:
1. Load chunks based on specified chunking method
2. Generate questions using specified LLM
3. Split questions by difficulty (easy, moderate, difficult)
4. Create training and evaluation sets
"""

import json
import random
from typing import List, Dict, Any, Optional, Tuple
import json_repair
from tqdm import tqdm
import os
from pathlib import Path
from datetime import datetime
import logging
import asyncio
import time
import sys

_project_root = Path(__file__).resolve().parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

try:
    # Prefer app-level backend modules (shared across projects)
    from app.backend.ollama_client import OllamaClient
    from app.backend.config import llm_config
except ImportError:
    # Fall back to absolute imports (when run directly)
    from ollama_client import OllamaClient  # type: ignore
    from config import llm_config

logger = logging.getLogger(__name__)

# Initialize LLM client - support both Ollama and OpenAI
# Use use_ollama consistently (same flag used in call routing below)
if llm_config.use_ollama:
    client = OllamaClient(
        base_url=llm_config.ollama_base_url,
        model=llm_config.ollama_model,
        connect_timeout=llm_config.ollama_connect_timeout,
    )
else:
    # Use OpenAI client
    try:
        from openai import OpenAI
        client = OpenAI(api_key=llm_config.openai_api_key)
    except ImportError:
        raise ValueError("OpenAI support not available. Please install openai package or set USE_OLLAMA=true")


async def _cleanup_async_resources():
    """Cleanup async resources (client sessions, etc.)"""
    try:
        if llm_config.use_local_models and hasattr(client, 'close_async_session'):
            await client.close_async_session()
    except Exception as e:
        logger.warning(f"Error cleaning up async resources: {e}")

def load_json(filename: str) -> Any:
    """Load data from a JSON file."""
    with open(filename, 'r') as file:
        return json.load(file)

def save_json(data: Any, filename: str) -> None:
    """Save data to a JSON file using UTF-8 encoding."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'w+', encoding='utf-8') as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

def get_total_token(text: str, model: str = None) -> int:
    """
    Get token count with adaptive strategy based on model type.

    Strategy:
    - For OpenAI models (when USE_LOCAL_MODELS=false): Use tiktoken for exact counts
    - For Ollama/other models: Use word-based estimation for speed
    - Add safety margin for Ollama to prevent overflow
    - Graceful fallback if tiktoken fails

    Args:
        text: Text to count tokens for
        model: Optional model name (e.g., 'gpt-4o-mini', 'llama3.2:3b')

    Returns:
        Estimated token count
    """
    # Determine if using OpenAI based on config or model name
    use_openai = (
        not llm_config.use_ollama or
        (model and model.startswith('gpt-'))
    )

    if use_openai:
        # Use tiktoken for OpenAI models (exact counting)
        try:
            import tiktoken
            # Determine encoding based on model
            if model and model.startswith('gpt-'):
                encoding = tiktoken.encoding_for_model(model)
            else:
                # Default to gpt-4o-mini encoding
                encoding = tiktoken.encoding_for_model("gpt-4o-mini")

            tokens = len(encoding.encode(text))
            logger.debug(f"tiktoken count for {model or 'gpt-4o-mini'}: {tokens} tokens")
            return tokens

        except Exception as e:
            logger.warning(f"tiktoken failed, falling back to word-based estimation: {e}")
            # Fall through to word-based estimation

    # Use word-based estimation for Ollama and fallback
    # Conservative estimate: 1 token ≈ 0.75 words (assumes shorter tokens)
    words = len(text.split())
    estimated_tokens = int(words / 0.75)

    # Add 10% safety margin for Ollama models (conservative batching)
    if llm_config.use_ollama:
        estimated_tokens = int(estimated_tokens * 1.1)
        logger.debug(f"Word-based estimate with 10% safety margin: {estimated_tokens} tokens")
    else:
        logger.debug(f"Word-based estimate: {estimated_tokens} tokens")

    return estimated_tokens

# JSON schema for structured output (Ollama format parameter)
QA_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "type": {
                        "type": "string",
                        "enum": ["easy", "moderate", "difficult",
                                 "einfach", "mittel", "schwierig"],
                    },
                    "answer": {"type": "string"},
                    "context": {
                        "type": "array",
                        "items": {"type": "integer"},
                    },
                },
                "required": ["question", "type", "answer", "context"],
            },
        }
    },
    "required": ["questions"],
}

# Question generation prompt - Enhanced to generate more questions per batch
# German prompt template
QA_GENERATION_PROMPT_DE = """Du bist ein Experte für die Generierung hochwertiger medizinischer Fragen. Deine Aufgabe ist es, möglichst viele präzise Fragen mit Antworten zu generieren, die ausschließlich auf den bereitgestellten Kontexten basieren.

WICHTIG:
1. Jeder Kontext ist als Abschnitt mit "### CHUNK N:" markiert, wobei N eine Ganzzahl ist (0, 1, 2, ...). Verwende ausschließlich diese Ganzzahlen im Feld "context".
2. Generiere so viele relevante Fragen wie möglich (typischerweise 15-25 bei umfangreichem Kontext), aber nur dann, wenn der Inhalt dies zulässt.
3. Teile die Fragen in drei Schwierigkeitsgrade ein: einfach, mittel und schwierig.
   - Einfach: direkte, faktenbasierte Antworten aus genau einem Chunk
   - Mittel: begründete Antworten, evtl. Kombination aus 1-2 Chunks
   - Schwierig: mehrstufige Schlussfolgerungen, Kombination aus mehreren Chunks
4. Formuliere die Fragen neutral (kein "laut Kontext", "basierend auf ..." usw.).
5. Gib die Antwort präzise wieder und beschränke dich auf den Kontext.
6. Gib das Ergebnis als JSON-Objekt mit dem Schlüssel "questions" zurück.

Beispiel-Ausgabe:
{
    "questions": [
        {
            "question": "...",
            "type": "einfach",
            "answer": "...",
            "context": [0]
        },
        {
            "question": "...",
            "type": "mittel",
            "answer": "...",
            "context": [1, 3]
        }
    ]
}
"""

# English prompt template
QA_GENERATION_PROMPT_EN = """You are an expert in generating high-quality medical questions. Your task is to generate as many precise questions with answers as possible, based exclusively on the provided contexts.

IMPORTANT:
1. Each context is marked as a section with "### CHUNK N:" where N is an integer (0, 1, 2, ...). Use exclusively these integers in the "context" field.
2. Generate as many relevant questions as possible (typically 15-25 for extensive content), but only if the content allows for it.
3. Divide the questions into three difficulty levels: easy, moderate, difficult.
   - Easy: direct, fact-based answers from exactly one chunk
   - Moderate: reasoned answers, possibly combination of 1-2 chunks
   - Difficult: multi-step conclusions, combination of multiple chunks
4. Formulate questions neutrally (no "according to context", "based on..." etc.).
5. Provide precise answers and limit yourself to the context.
6. Return the result as a JSON object with the key "questions".

Example output:
{
    "questions": [
        {
            "question": "...",
            "type": "easy",
            "answer": "...",
            "context": [0]
        },
        {
            "question": "...",
            "type": "moderate",
            "answer": "...",
            "context": [1, 3]
        }
    ]
}
"""

def _format_chunk_batch_for_prompt(chunk_batch: List[Dict[str, Any]]) -> str:
    """Format chunk batch with sequential batch-local indices for prompting."""
    formatted = []
    for i, chunk in enumerate(chunk_batch):
        content = chunk.get('content', '')
        formatted.append(f"### CHUNK {i}:\n{content.strip()}")
    return "\n\n".join(formatted)

def _effective_qa_prompt_language(
    language: str,
    few_shot_examples: Optional[List[Dict[str, Any]]],
) -> str:
    """
    Custom few-shot rows from the evaluation UI are authored for English prompts only.
    When any few-shot examples are present, always use English for the system and user wrapper text.
    """
    if few_shot_examples:
        return "en"
    lang = (language or "en").strip().lower()
    return lang if lang in ("en", "de") else "en"


def _format_few_shot_examples_block(examples: Optional[List[Dict[str, Any]]], language: str) -> str:
    """Append only user-entered Q/A pairs (minimal format; no headers or example numbering)."""
    if not examples:
        return ""
    lines: List[str] = []
    for ex in examples:
        if not isinstance(ex, dict):
            continue
        q = str(ex.get("question", "")).strip()
        a = str(ex.get("answer", "")).strip()
        if not q and not a:
            continue
        lines.append(f"Q: {q}")
        lines.append(f"A: {a}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def get_qa_generation_prompt(language: str = 'de', few_shot_examples: Optional[List[Dict[str, Any]]] = None) -> str:
    """Get the QA generation prompt. With custom few-shot examples, English is always used (see _effective_qa_prompt_language)."""
    lang = _effective_qa_prompt_language(language, few_shot_examples)
    base = QA_GENERATION_PROMPT_EN if lang == 'en' else QA_GENERATION_PROMPT_DE
    appendix = _format_few_shot_examples_block(few_shot_examples, language=lang)
    if appendix:
        return (base.rstrip() + "\n\n" + appendix).rstrip() + "\n"
    return base


def _fewshot_debug_dump_synth(system_prompt: str, language: str, examples: Optional[List[Dict[str, Any]]]) -> None:
    """Debug-only dump of synthetic dataset system prompt few-shot appendix."""
    if os.getenv("AUTORAG_FEWSHOT_DEBUG", "").strip().lower() not in {"1", "true", "yes", "on"}:
        return
    try:
        ex_count = len(examples or [])
        has_fewshot = ("Q:" in (system_prompt or "") and "A:" in (system_prompt or ""))
        preview = (system_prompt or "")[:2000].replace("\n", "\\n")
        logger.info(
            "[FEWSHOT_DEBUG] key=%s language=%s examples=%s sys_hasFewshot=%s sys_preview=%s",
            "synthetic_dataset_prompt",
            language,
            ex_count,
            has_fewshot,
            preview,
        )
    except Exception as dump_exc:
        logger.warning("[FEWSHOT_DEBUG] key=%s dump_failed=%s", "synthetic_dataset_prompt", dump_exc)

def get_user_message_content(context: str, language: str = 'de') -> str:
    """Get the appropriate user message content for the specified language."""
    if language == 'en':
        return f"Given contexts: {context}"
    else:
        return f"Gegebene Kontexte: {context}"

def _is_retryable_error(error: Exception) -> bool:
    """Determine if an error is retryable."""
    error_str = str(error).lower()
    retryable_indicators = [
        "timeout",
        "connection",
        "network",
        "temporary",
        "503",
        "502",
        "504",
        "429",  # Rate limit
        "500",  # Server error
    ]
    return any(indicator in error_str for indicator in retryable_indicators)


async def async_generate_question_with_llm(
    context: str, 
    model: str = None, 
    language: str = 'de',
    few_shot_examples: Optional[List[Dict[str, Any]]] = None,
    retry_attempts: int = None,
    timeout: int = None
) -> Any:
    """
    Async version: Generate questions using LLM based on the given context with retry logic.
    
    Args:
        context: The context to generate questions from
        model: The LLM model to use (optional, uses configured model)
        language: Language for prompt and generation ('de' for German, 'en' for English)
        retry_attempts: Number of retry attempts (defaults to config value)
        timeout: Request timeout in seconds (defaults to config value)
    
    Returns:
        Response object from LLM
    """
    if retry_attempts is None:
        retry_attempts = llm_config.synthetic_dataset_retry_attempts
    if timeout is None:
        timeout = llm_config.synthetic_dataset_request_timeout
    
    # Get language-specific prompt and user message (English only when few-shot customization is used)
    eff_lang = _effective_qa_prompt_language(language, few_shot_examples)
    system_prompt = get_qa_generation_prompt(language, few_shot_examples=few_shot_examples)
    _fewshot_debug_dump_synth(system_prompt, language=eff_lang, examples=few_shot_examples)
    user_content = get_user_message_content(context, eff_lang)
    
    # Format messages for both Ollama and OpenAI clients
    messages = [
        {
            "role": "system", 
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_content
        }
    ]
    
    last_error = None
    for attempt in range(retry_attempts):
        try:
            logger.debug(
                "Generating questions from context "
                "(length: %s chars, language: %s, prompt_lang: %s, attempt: %s/%s)",
                len(context),
                language,
                eff_lang,
                attempt + 1,
                retry_attempts,
            )
            
            if llm_config.use_ollama:
                # Use Ollama client with structured output schema
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    loop = asyncio.get_event_loop()
                response = await loop.run_in_executor(
                    None,
                    lambda: client.chat.completions.create(
                        messages=messages,
                        model=model,
                        format=QA_OUTPUT_SCHEMA,
                        timeout=timeout,
                    )
                )
            else:
                # Use OpenAI client
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    loop = asyncio.get_event_loop()
                response = await loop.run_in_executor(
                    None,
                    lambda: client.chat.completions.create(
                        model=model or "gpt-4o-mini",
                        messages=messages,
                    )
                )
            
            logger.debug("Question generation completed successfully")
            return response
        
        except Exception as e:
            last_error = e
            if not _is_retryable_error(e):
                logger.error(f"Non-retryable error generating questions: {str(e)}")
                raise
            
            if attempt < retry_attempts - 1:
                # Exponential backoff: 1s, 2s, 4s, etc.
                wait_time = 2 ** attempt
                logger.warning(
                    f"Retryable error on attempt {attempt + 1}/{retry_attempts}: {str(e)}. "
                    f"Retrying in {wait_time}s..."
                )
                await asyncio.sleep(wait_time)
            else:
                logger.error(f"All {retry_attempts} retry attempts failed. Last error: {str(e)}")
    
    # All retries exhausted
    raise Exception(f"Failed to generate questions after {retry_attempts} attempts: {str(last_error)}")


def generate_question_with_llm(
    context: str,
    model: str = None,
    language: str = 'de',
    few_shot_examples: Optional[List[Dict[str, Any]]] = None,
) -> Any:
    """
    Synchronous version: Generate questions using LLM based on the given context.
    Maintained for backward compatibility.
    
    Args:
        context: The context to generate questions from
        model: The LLM model to use (ignored, uses configured model)
        language: Language for prompt and generation ('de' for German, 'en' for English)
    """
    try:
        eff_lang = _effective_qa_prompt_language(language, few_shot_examples)
        logger.info(
            "Generating questions from context (length: %s chars, language: %s, prompt_lang: %s)",
            len(context),
            language,
            eff_lang,
        )
        
        # Get language-specific prompt and user message (English only when few-shot customization is used)
        system_prompt = get_qa_generation_prompt(language, few_shot_examples=few_shot_examples)
        _fewshot_debug_dump_synth(system_prompt, language=eff_lang, examples=few_shot_examples)
        user_content = get_user_message_content(context, eff_lang)
        
        # Format messages for both Ollama and OpenAI clients
        messages = [
            {
                "role": "system", 
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_content
            }
        ]
        
        if llm_config.use_ollama:
            # Use Ollama client with structured output schema (same read timeout as async path)
            response = client.chat.completions.create(
                messages=messages,
                model=model,
                format=QA_OUTPUT_SCHEMA,
                timeout=llm_config.synthetic_dataset_request_timeout,
            )
        else:
            # Use OpenAI client
            response = client.chat.completions.create(
                model=model or "gpt-4o-mini",
                messages=messages,
            )
        
        logger.info("Question generation completed successfully")
        return response
        
    except Exception as e:
        logger.error(f"Error generating questions with LLM: {str(e)}")
        raise

def create_train_eval_splits(
    questions_by_difficulty: Dict[str, List[Dict[str, Any]]],
    moderate_eval_count: int = 30,
    difficult_eval_count: int = 30,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Split questions into training and evaluation sets.
    Evaluation set policy:
    - Randomly sample 30 moderate questions
    - Randomly sample 30 difficult questions
    - Do NOT sample easy questions for evaluation

    All remaining questions are used for training/fine-tuning.

    Args:
        questions_by_difficulty: Dictionary with 'easy', 'moderate', 'difficult' keys
        moderate_eval_count: Number of moderate questions for evaluation (default: 30)
        difficult_eval_count: Number of difficult questions for evaluation (default: 30)

    Returns:
        Tuple of (training_set, evaluation_set) - NOTE: training set comes FIRST
    """

    training_set: List[Dict[str, Any]] = []
    evaluation_set: List[Dict[str, Any]] = []

    easy_questions = questions_by_difficulty.get('easy', []) or []
    moderate_questions = questions_by_difficulty.get('moderate', []) or []
    difficult_questions = questions_by_difficulty.get('difficult', []) or []

    # Easy questions are always used for training.
    training_set.extend(easy_questions)

    shuffled_moderate = moderate_questions.copy()
    random.shuffle(shuffled_moderate)
    actual_moderate_eval = min(moderate_eval_count, len(shuffled_moderate))
    moderate_eval = shuffled_moderate[:actual_moderate_eval]
    moderate_train = shuffled_moderate[actual_moderate_eval:]

    shuffled_difficult = difficult_questions.copy()
    random.shuffle(shuffled_difficult)
    actual_difficult_eval = min(difficult_eval_count, len(shuffled_difficult))
    difficult_eval = shuffled_difficult[:actual_difficult_eval]
    difficult_train = shuffled_difficult[actual_difficult_eval:]

    evaluation_set.extend(moderate_eval)
    evaluation_set.extend(difficult_eval)
    training_set.extend(moderate_train)
    training_set.extend(difficult_train)

    # Any unexpected buckets are preserved in training so data is never dropped.
    for difficulty, questions in questions_by_difficulty.items():
        if difficulty not in {'easy', 'moderate', 'difficult'} and questions:
            training_set.extend(questions)

    logger.info(
        "Easy: %s eval, %s train (of %s total)",
        0,
        len(easy_questions),
        len(easy_questions),
    )
    logger.info(
        "Moderate: %s eval, %s train (of %s total)",
        len(moderate_eval),
        len(moderate_train),
        len(shuffled_moderate),
    )
    logger.info(
        "Difficult: %s eval, %s train (of %s total)",
        len(difficult_eval),
        len(difficult_train),
        len(shuffled_difficult),
    )

    expected_eval_total = moderate_eval_count + difficult_eval_count
    if len(evaluation_set) < expected_eval_total:
        logger.warning(
            "Requested %s evaluation questions (%s moderate + %s difficult), "
            "but only %s were available.",
            expected_eval_total,
            moderate_eval_count,
            difficult_eval_count,
            len(evaluation_set),
        )

    total = len(training_set) + len(evaluation_set)
    if total > 0:
        logger.info(f"Split complete: {len(training_set)} training, "
                   f"{len(evaluation_set)} evaluation "
                   f"({len(training_set)/total*100:.1f}% train, "
                   f"{len(evaluation_set)/total*100:.1f}% eval)")
    else:
        logger.warning("No questions available for train/eval split")

    return training_set, evaluation_set


def _normalize_generated_questions(
    raw_questions: Any,
    batch_size: int,
    global_offset: int,
) -> List[Dict[str, Any]]:
    """Normalize raw LLM output into question dictionaries.

    The LLM is prompted to return batch-local integer indices (0 .. batch_size-1)
    in the ``context`` field.  This function validates those indices, converts them
    to global chunk_data positions by adding *global_offset*, and drops any
    out-of-range values.

    Args:
        raw_questions: Parsed JSON from the LLM response.
        batch_size: Number of chunks in this batch (for validation).
        global_offset: Index of the first chunk of this batch inside the full
            chunk_data list.  Added to every valid batch-local index so that the
            stored context values are global positions.
    """
    normalized: List[Dict[str, Any]] = []

    if raw_questions is None:
        return normalized

    if isinstance(raw_questions, str):
        try:
            raw_questions = json_repair.loads(raw_questions)
        except Exception:
            return normalized

    # Unwrap structured output: {"questions": [...]}
    if isinstance(raw_questions, dict) and "questions" in raw_questions:
        raw_questions = raw_questions["questions"]

    if isinstance(raw_questions, dict):
        candidates = [raw_questions]
    elif isinstance(raw_questions, list):
        candidates = raw_questions
    else:
        return normalized

    difficulty_map = {
        'einfach': 'easy',
        'leicht': 'easy',
        'easy': 'easy',
        'mittel': 'moderate',
        'moderat': 'moderate',
        'medium': 'moderate',
        'moderate': 'moderate',
        'schwierig': 'difficult',
        'schwer': 'difficult',
        'difficult': 'difficult',
        'hard': 'difficult'
    }

    valid_range = set(range(batch_size))

    for item in candidates:
        if not isinstance(item, dict):
            continue

        question_text = str(item.get('question', '')).strip()
        answer_text = str(item.get('answer', '')).strip()

        if not question_text or not answer_text:
            continue

        difficulty_raw = str(item.get('type', 'easy')).strip().lower()
        difficulty = difficulty_map.get(difficulty_raw, 'easy')

        # Parse context: expect a list of integers (batch-local indices)
        context_value = item.get('context', [])
        if not isinstance(context_value, list):
            context_value = [context_value]

        local_indices = []
        for c in context_value:
            try:
                idx = int(c)
            except (ValueError, TypeError):
                continue
            if idx in valid_range:
                local_indices.append(idx)

        # Convert batch-local indices to global chunk_data positions
        global_indices = list(dict.fromkeys(
            idx + global_offset for idx in local_indices
        ))

        normalized.append({
            'question': question_text,
            'answer': answer_text,
            'type': difficulty,
            'context': global_indices,
        })

    return normalized


async def _process_single_batch_async(
    batch: List[Dict[str, Any]],
    batch_id: int,
    global_offset: int,
    model: Optional[str],
    language: str,
    few_shot_examples: Optional[List[Dict[str, Any]]],
    semaphore: asyncio.Semaphore,
    progress_bar: Optional[tqdm] = None
) -> Tuple[int, List[Dict[str, Any]], int]:
    """
    Process a single batch asynchronously.

    Args:
        batch: List of chunks in this batch
        batch_id: Unique identifier for this batch
        global_offset: Index of the first chunk of this batch in the full chunk_data list
        model: Model name to use
        language: Language for generation
        semaphore: Semaphore to control concurrency
        progress_bar: Optional progress bar to update

    Returns:
        Tuple of (batch_id, list of normalized questions, number of questions added)
    """
    async with semaphore:
        try:
            batch_context = _format_chunk_batch_for_prompt(batch)

            start_time = time.time()
            result = await async_generate_question_with_llm(
                batch_context,
                model=model,
                language=language,
                few_shot_examples=few_shot_examples,
            )
            elapsed_time = time.time() - start_time

            response_content = result.choices[0].message.content

            # Parse and normalize questions
            raw_questions = json_repair.loads(response_content)
            normalized_questions = _normalize_generated_questions(
                raw_questions,
                batch_size=len(batch),
                global_offset=global_offset,
            )

            if progress_bar:
                progress_bar.update(1)
                progress_bar.set_postfix({
                    'batch': batch_id,
                    'questions': len(normalized_questions),
                    'time': f'{elapsed_time:.1f}s'
                })

            logger.info(
                f"Batch {batch_id} completed: {len(normalized_questions)} questions generated "
                f"in {elapsed_time:.2f}s"
            )

            return batch_id, normalized_questions, len(normalized_questions)

        except Exception as e:
            logger.error(f"Error processing batch {batch_id}: {e}")
            if progress_bar:
                progress_bar.update(1)
            return batch_id, [], 0


async def async_generate_synthetic_dataset_from_chunks(
    chunk_data: List[Dict[str, Any]],
    workflow_id: str,
    output_dir: str,
    max_tokens_per_batch: int = None,
    target_questions: int = 60,
    llm_model: Optional[str] = None,
    language: str = 'de',
    few_shot_examples: Optional[List[Dict[str, Any]]] = None,
    max_concurrent_requests: int = None
) -> Dict[str, Any]:
    """
    Async version: Generate synthetic dataset directly from chunk data with concurrent batch processing.

    Args:
        chunk_data: List of chunk dictionaries with 'content', 'id', and 'metadata' keys
        workflow_id: Workflow identifier for output files
        output_dir: Output directory path
        max_tokens_per_batch: Maximum tokens per batch (defaults to config value)
        target_questions: Target total number of questions (default: 60)
        llm_model: LLM model name (optional, uses configured default)
        language: Language for questions and prompts ('de' for German, 'en' for English)
        max_concurrent_requests: Maximum concurrent requests (defaults to config value)
    
    Returns:
        Dictionary with status, questions, splits, and statistics
    """
    try:
        # Use config defaults if not provided
        if max_tokens_per_batch is None:
            max_tokens_per_batch = llm_config.synthetic_dataset_max_tokens_per_batch
        if max_concurrent_requests is None:
            max_concurrent_requests = llm_config.synthetic_dataset_max_concurrent_requests
        
        default_model = llm_config.ollama_model if llm_config.use_ollama else "gpt-4o-mini"
        model_name = llm_model or default_model
        
        logger.info(
            f"Async generating synthetic dataset from {len(chunk_data)} chunks using {model_name} "
            f"(concurrency: {max_concurrent_requests}, batch size: {max_tokens_per_batch} tokens)"
        )
        logger.info(f"Target guideline: {target_questions} questions (all chunks will be processed)")
        
        # Create output directory
        synthetic_dir = os.path.join(output_dir, 'synthetic_dataset')
        os.makedirs(synthetic_dir, exist_ok=True)
        
        # Build batches and track global offsets
        batches: List[List[Dict[str, Any]]] = []
        batch_offsets: List[int] = []  # global index of first chunk in each batch
        current_batch: List[Dict[str, Any]] = []
        total_tokens = 0
        global_idx = 0

        for chunk in chunk_data:
            chunk_text = chunk.get('content', '')
            chunk_tokens = get_total_token(chunk_text)

            # Check if adding this chunk would exceed token limit
            if total_tokens + chunk_tokens > max_tokens_per_batch and current_batch:
                batch_offsets.append(global_idx - len(current_batch))
                batches.append(current_batch)
                current_batch = [chunk]
                total_tokens = chunk_tokens
            else:
                current_batch.append(chunk)
                total_tokens += chunk_tokens
            global_idx += 1

        # Add final batch
        if current_batch:
            batch_offsets.append(global_idx - len(current_batch))
            batches.append(current_batch)

        logger.info(f"Created {len(batches)} batches for processing")
        
        # Process batches concurrently
        semaphore = asyncio.Semaphore(max_concurrent_requests)
        questions: List[Dict[str, Any]] = []

        # Statistics
        stats = {
            'total_batches': len(batches),
            'completed_batches': 0,
            'failed_batches': 0,
            'total_questions': 0,
            'start_time': time.time()
        }
        
        # Progress bar for async operations
        with tqdm(total=len(batches), desc="Processing batches", unit="batch") as pbar:
            # Create tasks for all batches
            tasks = [
                _process_single_batch_async(
                    batch=batch,
                    batch_id=i,
                    global_offset=batch_offsets[i],
                    model=llm_model,
                    language=language,
                    few_shot_examples=few_shot_examples,
                    semaphore=semaphore,
                    progress_bar=pbar
                )
                for i, batch in enumerate(batches)
            ]
            
            # Process all batches concurrently
            results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Collect results
        batch_results = {}
        for result in results:
            if isinstance(result, Exception):
                stats['failed_batches'] += 1
                logger.error(f"Batch processing failed with exception: {result}")
            else:
                batch_id, batch_questions, question_count = result
                batch_results[batch_id] = batch_questions
                stats['completed_batches'] += 1
                
                # Add all questions
                questions.extend(batch_questions)
                stats['total_questions'] += len(batch_questions)
        
        elapsed_time = time.time() - stats['start_time']
        logger.info(
            f"Batch processing completed: {stats['completed_batches']}/{stats['total_batches']} batches, "
            f"{stats['total_questions']} questions in {elapsed_time:.2f}s "
            f"({stats['total_questions']/elapsed_time:.2f} questions/sec)" if elapsed_time > 0 else ""
        )
        
        # Continue with the rest of the processing (same as sync version)
        # Log comparison to target_questions
        if len(questions) < target_questions:
            logger.warning(
                f"Synthetic dataset generation produced {len(questions)} questions, "
                f"below target of {target_questions}. All chunks were processed."
            )
        elif len(questions) > target_questions:
            logger.info(
                f"Synthetic dataset generation produced {len(questions)} questions, "
                f"exceeding target of {target_questions}. All chunks were processed."
            )
        
        # Attach stable IDs
        for idx, question in enumerate(questions):
            question['id'] = idx

        # Save all questions (context already contains global indices)
        questions_file = os.path.join(synthetic_dir, f'synthetic-questions_{workflow_id}.json')
        save_json(questions, questions_file)

        # Categorize by difficulty
        easy_questions = [q for q in questions if q.get('type') in ['easy', 'einfach']]
        moderate_questions = [q for q in questions if q.get('type') in ['moderate', 'mittel']]
        difficult_questions = [q for q in questions if q.get('type') in ['difficult', 'schwer', 'schwierig']]
        
        # Save by difficulty
        save_json(easy_questions, os.path.join(synthetic_dir, f'easy-questions_{workflow_id}.json'))
        save_json(moderate_questions, os.path.join(synthetic_dir, f'moderate-questions_{workflow_id}.json'))
        save_json(difficult_questions, os.path.join(synthetic_dir, f'difficult-questions_{workflow_id}.json'))
        
        # Create train/eval splits
        questions_by_difficulty = {
            'easy': easy_questions,
            'moderate': moderate_questions,
            'difficult': difficult_questions
        }
        
        training_set, evaluation_set = create_train_eval_splits(
            questions_by_difficulty
        )

        # Save combined train/eval splits
        eval_file = os.path.join(synthetic_dir, f'evaluation-set_{workflow_id}.json')
        train_file = os.path.join(synthetic_dir, f'training-set_{workflow_id}.json')
        save_json(evaluation_set, eval_file)
        save_json(training_set, train_file)
        
        # Legacy format
        legacy_train_file = os.path.join(synthetic_dir, f'{workflow_id}_train.json')
        legacy_test_file = os.path.join(synthetic_dir, f'{workflow_id}_test.json')
        save_json(training_set, legacy_train_file)
        save_json(evaluation_set, legacy_test_file)
        
        # Per-difficulty splits
        easy_train = [q for q in training_set if q.get('type') in ['easy', 'einfach']]
        easy_eval = [q for q in evaluation_set if q.get('type') in ['easy', 'einfach']]
        moderate_train = [q for q in training_set if q.get('type') in ['moderate', 'mittel']]
        moderate_eval = [q for q in evaluation_set if q.get('type') in ['moderate', 'mittel']]
        difficult_train = [q for q in training_set if q.get('type') in ['difficult', 'schwer', 'schwierig']]
        difficult_eval = [q for q in evaluation_set if q.get('type') in ['difficult', 'schwer', 'schwierig']]
        
        # Save per-difficulty training sets
        easy_train_file = os.path.join(synthetic_dir, f'easy-questions-training_{workflow_id}.json')
        moderate_train_file = os.path.join(synthetic_dir, f'moderate-questions-training_{workflow_id}.json')
        difficult_train_file = os.path.join(synthetic_dir, f'difficult-questions-training_{workflow_id}.json')
        save_json(easy_train, easy_train_file)
        save_json(moderate_train, moderate_train_file)
        save_json(difficult_train, difficult_train_file)
        
        # Save per-difficulty evaluation sets
        easy_eval_file = os.path.join(synthetic_dir, f'easy-questions-evaluation_{workflow_id}.json')
        moderate_eval_file = os.path.join(synthetic_dir, f'moderate-questions-evaluation_{workflow_id}.json')
        difficult_eval_file = os.path.join(synthetic_dir, f'difficult-questions-evaluation_{workflow_id}.json')
        save_json(easy_eval, easy_eval_file)
        save_json(moderate_eval, moderate_eval_file)
        save_json(difficult_eval, difficult_eval_file)
        
        # Validation
        if len(questions) == 0:
            error_msg = (
                "CRITICAL: Synthetic dataset generation failed - 0 questions generated. "
                "This usually indicates connection or API issues. Check logs for details."
            )
            logger.error(error_msg)
            raise RuntimeError(error_msg)
        
        # Log results
        logger.info(f"✅ Generated {len(questions)} synthetic questions")
        logger.info(f"   - Easy: {len(easy_questions)} (train: {len(easy_train)}, eval: {len(easy_eval)})")
        logger.info(f"   - Moderate: {len(moderate_questions)} (train: {len(moderate_train)}, eval: {len(moderate_eval)})")
        logger.info(f"   - Difficult: {len(difficult_questions)} (train: {len(difficult_train)}, eval: {len(difficult_eval)})")
        logger.info(f"   - Evaluation set: {len(evaluation_set)} questions")
        logger.info(f"   - Training set: {len(training_set)} questions")
        throughput = stats['total_questions'] / elapsed_time if elapsed_time > 0 else 0
        logger.info(f"   - Processing time: {elapsed_time:.2f}s ({throughput:.2f} questions/sec)")
        
        return {
            'status': 'success',
            'questions': questions,
            'total_questions': len(questions),
            'easy_questions': len(easy_questions),
            'moderate_questions': len(moderate_questions),
            'difficult_questions': len(difficult_questions),
            'evaluation_set': evaluation_set,
            'training_set': training_set,
            'evaluation_count': len(evaluation_set),
            'training_count': len(training_set),
            'processing_time': elapsed_time,
            'throughput': stats['total_questions'] / elapsed_time if elapsed_time > 0 else 0,
            'stats': stats,
            'output_files': {
                'all_questions': questions_file,
                'easy': os.path.join(synthetic_dir, f'easy-questions_{workflow_id}.json'),
                'moderate': os.path.join(synthetic_dir, f'moderate-questions_{workflow_id}.json'),
                'difficult': os.path.join(synthetic_dir, f'difficult-questions_{workflow_id}.json'),
                'evaluation_set': eval_file,
                'training_set': train_file,
                'legacy_training_set': legacy_train_file,
                'legacy_evaluation_set': legacy_test_file,
                'easy_training': easy_train_file,
                'moderate_training': moderate_train_file,
                'difficult_training': difficult_train_file,
                'easy_evaluation': easy_eval_file,
                'moderate_evaluation': moderate_eval_file,
                'difficult_evaluation': difficult_eval_file
            }
        }
    
    except Exception as e:
        logger.error(f"Error in async_generate_synthetic_dataset_from_chunks: {e}")
        return {
            'status': 'error',
            'error': str(e),
            'questions': []
        }


def generate_synthetic_dataset_from_chunks(
    chunk_data: List[Dict[str, Any]],
    workflow_id: str,
    output_dir: str,
    max_tokens_per_batch: int = None,
    target_questions: int = 60,
    llm_model: Optional[str] = None,
    language: str = 'de',
    few_shot_examples: Optional[List[Dict[str, Any]]] = None,
    use_async: Optional[bool] = None
) -> Dict[str, Any]:
    """
    Generate synthetic dataset directly from chunk data (for workflow integration).
    Generates questions with proper train/eval splits for fine-tuning.

    This function automatically uses async processing if configured and available,
    otherwise falls back to synchronous processing for backward compatibility.

    Args:
        chunk_data: List of chunk dictionaries with 'content', 'id', and 'metadata' keys
        workflow_id: Workflow identifier for output files
        output_dir: Output directory path
        max_tokens_per_batch: Maximum tokens per batch (defaults to config value, or 1000)
        target_questions: Target total number of questions (default: 60)
        llm_model: LLM model name (optional, uses configured default)
        language: Language for questions and prompts ('de' for German, 'en' for English)
        use_async: Force async/sync mode (None = use config, True = async, False = sync)

    Returns:
        Dictionary with status, questions, splits, and statistics
    """
    # Determine if we should use async processing
    if use_async is None:
        use_async = llm_config.synthetic_dataset_use_async
    
    # Check if async is available and requested
    if use_async:
        try:
            # Check if aiohttp is available
            import aiohttp
            # Use async version
            logger.info("Using async processing for synthetic dataset generation")
            
            # Check if there's already a running event loop
            try:
                running_loop = asyncio.get_running_loop()
                # If we're in an async context, we need to use a thread
                import threading
                result_container = []
                exception_container = []
                
                def run_in_thread():
                    """Run the async function in a new event loop in a separate thread"""
                    try:
                        new_loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(new_loop)
                        try:
                            result = new_loop.run_until_complete(
                                async_generate_synthetic_dataset_from_chunks(
                                    chunk_data=chunk_data,
                                    workflow_id=workflow_id,
                                    output_dir=output_dir,
                                    max_tokens_per_batch=max_tokens_per_batch,
                                    target_questions=target_questions,
                                    llm_model=llm_model,
                                    language=language,
                                    few_shot_examples=few_shot_examples,
                                )
                            )
                            # Cleanup async resources
                            try:
                                new_loop.run_until_complete(_cleanup_async_resources())
                            except Exception as cleanup_error:
                                logger.warning(f"Error during async cleanup: {cleanup_error}")
                            result_container.append(result)
                        finally:
                            new_loop.close()
                    except Exception as e:
                        exception_container.append(e)
                
                thread = threading.Thread(target=run_in_thread)
                thread.start()
                thread.join()
                
                if exception_container:
                    raise exception_container[0]
                return result_container[0]
                
            except RuntimeError:
                # No running loop - safe to create new one
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                
                # Run async function with cleanup
                try:
                    result = loop.run_until_complete(
                        async_generate_synthetic_dataset_from_chunks(
                            chunk_data=chunk_data,
                            workflow_id=workflow_id,
                            output_dir=output_dir,
                            max_tokens_per_batch=max_tokens_per_batch,
                            target_questions=target_questions,
                            llm_model=llm_model,
                            language=language,
                            few_shot_examples=few_shot_examples,
                        )
                    )
                    # Cleanup async resources
                    try:
                        loop.run_until_complete(_cleanup_async_resources())
                    except Exception as cleanup_error:
                        logger.warning(f"Error during async cleanup: {cleanup_error}")
                    return result
                except Exception as e:
                    # Ensure cleanup even on error
                    try:
                        loop.run_until_complete(_cleanup_async_resources())
                    except Exception:
                        pass
                    raise
                finally:
                    loop.close()
        except ImportError:
            logger.warning("aiohttp not available, falling back to synchronous processing")
            use_async = False
        except Exception as e:
            logger.warning(f"Async processing failed: {e}, falling back to synchronous processing")
            use_async = False
    
    # Fallback to synchronous processing
    try:
        # Use config defaults if not provided
        if max_tokens_per_batch is None:
            max_tokens_per_batch = getattr(
                llm_config, 
                'synthetic_dataset_max_tokens_per_batch', 
                1000  # Fallback default
            )
        
        default_model = llm_config.ollama_model if llm_config.use_ollama else "gpt-4o-mini"
        model_name = llm_model or default_model
        logger.info(f"Synchronous generating synthetic dataset from {len(chunk_data)} chunks using {model_name}")
        logger.info(f"Target guideline: {target_questions} questions (all chunks will be processed)")

        # Create output directory
        synthetic_dir = os.path.join(output_dir, 'synthetic_dataset')
        os.makedirs(synthetic_dir, exist_ok=True)

        # Initialize variables for processing
        chunk_batch = []
        batch_start_idx = 0  # global index of first chunk in current batch
        total_tokens = 0
        questions: List[Dict[str, Any]] = []

        # Process ALL chunks in batches (don't stop early at target_questions)
        for global_idx, chunk in enumerate(tqdm(chunk_data, desc="Processing chunks for questions")):
            chunk_text = chunk['content']
            chunk_tokens = get_total_token(chunk_text)

            # Check if adding this chunk would exceed token limit
            if total_tokens + chunk_tokens > max_tokens_per_batch and chunk_batch:
                # Process current batch
                logger.debug(f"Processing batch with {len(chunk_batch)} chunks, {total_tokens} tokens")
                batch_context = _format_chunk_batch_for_prompt(chunk_batch)

                try:
                    result = generate_question_with_llm(
                        batch_context,
                        model=llm_model,
                        language=language,
                        few_shot_examples=few_shot_examples,
                    )
                    response_content = result.choices[0].message.content

                    raw_questions = json_repair.loads(response_content)
                    normalized_questions = _normalize_generated_questions(
                        raw_questions,
                        batch_size=len(chunk_batch),
                        global_offset=batch_start_idx,
                    )

                    questions.extend(normalized_questions)
                    logger.info(f"Generated {len(normalized_questions)} questions from batch (total: {len(questions)})")

                except Exception as e:
                    logger.error(f"Error processing batch: {e}")
                    # Continue with next batch

                # Reset for next batch
                chunk_batch = [chunk]
                batch_start_idx = global_idx
                total_tokens = chunk_tokens
            else:
                # Add chunk to current batch
                if not chunk_batch:
                    batch_start_idx = global_idx
                chunk_batch.append(chunk)
                total_tokens += chunk_tokens

        # Process final batch if any chunks remain
        if chunk_batch:
            logger.debug(f"Processing final batch with {len(chunk_batch)} chunks, {total_tokens} tokens")
            batch_context = _format_chunk_batch_for_prompt(chunk_batch)

            try:
                result = generate_question_with_llm(
                    batch_context,
                    model=llm_model,
                    language=language,
                    few_shot_examples=few_shot_examples,
                )
                response_content = result.choices[0].message.content
                raw_questions = json_repair.loads(response_content)
                normalized_questions = _normalize_generated_questions(
                    raw_questions,
                    batch_size=len(chunk_batch),
                    global_offset=batch_start_idx,
                )

                questions.extend(normalized_questions)
                logger.info(f"Generated {len(normalized_questions)} questions from final batch (total: {len(questions)})")

            except Exception as e:
                logger.error(f"Error processing final batch: {e}")

        # Log comparison to target_questions (informational only)
        if len(questions) < target_questions:
            logger.warning(
                f"Synthetic dataset generation produced {len(questions)} questions, "
                f"below target of {target_questions}. All chunks were processed."
            )
        elif len(questions) > target_questions:
            logger.info(
                f"Synthetic dataset generation produced {len(questions)} questions, "
                f"exceeding target of {target_questions}. All chunks were processed."
            )

        # Attach stable IDs now that question list is finalized
        for idx, question in enumerate(questions):
            question['id'] = idx

        # Save all questions
        questions_file = os.path.join(synthetic_dir, f'synthetic-questions_{workflow_id}.json')
        save_json(questions, questions_file)

        # Categorize by difficulty (support both English and German)
        easy_questions = [q for q in questions if q.get('type') in ['easy', 'einfach']]
        moderate_questions = [q for q in questions if q.get('type') in ['moderate', 'mittel']]
        difficult_questions = [q for q in questions if q.get('type') in ['difficult', 'schwer', 'schwierig']]

        # Save by difficulty
        save_json(easy_questions, os.path.join(synthetic_dir, f'easy-questions_{workflow_id}.json'))
        save_json(moderate_questions, os.path.join(synthetic_dir, f'moderate-questions_{workflow_id}.json'))
        save_json(difficult_questions, os.path.join(synthetic_dir, f'difficult-questions_{workflow_id}.json'))

        # Create train/eval splits
        questions_by_difficulty = {
            'easy': easy_questions,
            'moderate': moderate_questions,
            'difficult': difficult_questions
        }

        training_set, evaluation_set = create_train_eval_splits(
            questions_by_difficulty
        )

        # Save combined train/eval splits
        # UPDATED: Include semantic suffix in filename for compatibility with fine-tuning
        eval_file = os.path.join(synthetic_dir, f'evaluation-set_{workflow_id}.json')
        train_file = os.path.join(synthetic_dir, f'training-set_{workflow_id}.json')
        save_json(evaluation_set, eval_file)
        save_json(training_set, train_file)

        # ALSO save legacy format for backward compatibility
        legacy_train_file = os.path.join(synthetic_dir, f'{workflow_id}_train.json')
        legacy_test_file = os.path.join(synthetic_dir, f'{workflow_id}_test.json')
        save_json(training_set, legacy_train_file)
        save_json(evaluation_set, legacy_test_file)

        # Extract and save per-difficulty train/eval splits (matching notebook workflow)
        # This creates 6 additional files for granular analysis and fine-tuning
        easy_train = [q for q in training_set if q.get('type') in ['easy', 'einfach']]
        easy_eval = [q for q in evaluation_set if q.get('type') in ['easy', 'einfach']]
        moderate_train = [q for q in training_set if q.get('type') in ['moderate', 'mittel']]
        moderate_eval = [q for q in evaluation_set if q.get('type') in ['moderate', 'mittel']]
        difficult_train = [q for q in training_set if q.get('type') in ['difficult', 'schwer', 'schwierig']]
        difficult_eval = [q for q in evaluation_set if q.get('type') in ['difficult', 'schwer', 'schwierig']]

        # Save per-difficulty training sets
        easy_train_file = os.path.join(synthetic_dir, f'easy-questions-training_{workflow_id}.json')
        moderate_train_file = os.path.join(synthetic_dir, f'moderate-questions-training_{workflow_id}.json')
        difficult_train_file = os.path.join(synthetic_dir, f'difficult-questions-training_{workflow_id}.json')
        save_json(easy_train, easy_train_file)
        save_json(moderate_train, moderate_train_file)
        save_json(difficult_train, difficult_train_file)

        # Save per-difficulty evaluation sets
        easy_eval_file = os.path.join(synthetic_dir, f'easy-questions-evaluation_{workflow_id}.json')
        moderate_eval_file = os.path.join(synthetic_dir, f'moderate-questions-evaluation_{workflow_id}.json')
        difficult_eval_file = os.path.join(synthetic_dir, f'difficult-questions-evaluation_{workflow_id}.json')
        save_json(easy_eval, easy_eval_file)
        save_json(moderate_eval, moderate_eval_file)
        save_json(difficult_eval, difficult_eval_file)

        # CRITICAL VALIDATION: Ensure questions were generated
        if len(questions) == 0:
            error_msg = (
                "CRITICAL: Synthetic dataset generation failed - 0 questions generated. "
                "This usually indicates:\n"
                "1. Invalid or expired OpenAI API key (401 error)\n"
                "2. No credits remaining in OpenAI account (429 error)\n"
                "3. API connection issues\n\n"
                "Please check:\n"
                "- OpenAI API key is set correctly in .env file\n"
                "- API key has sufficient credits\n"
                "- Check backend logs for specific error messages"
            )
            logger.error(error_msg)
            raise RuntimeError(error_msg)

        # Log results
        logger.info(f"✅ Generated {len(questions)} synthetic questions")
        logger.info(f"   - Easy: {len(easy_questions)} (train: {len(easy_train)}, eval: {len(easy_eval)})")
        logger.info(f"   - Moderate: {len(moderate_questions)} (train: {len(moderate_train)}, eval: {len(moderate_eval)})")
        logger.info(f"   - Difficult: {len(difficult_questions)} (train: {len(difficult_train)}, eval: {len(difficult_eval)})")
        logger.info(f"   - Evaluation set: {len(evaluation_set)} questions")
        logger.info(f"   - Training set: {len(training_set)} questions")

        return {
            'status': 'success',
            'questions': questions,
            'total_questions': len(questions),
            'easy_questions': len(easy_questions),
            'moderate_questions': len(moderate_questions),
            'difficult_questions': len(difficult_questions),
            'evaluation_set': evaluation_set,
            'training_set': training_set,
            'evaluation_count': len(evaluation_set),
            'training_count': len(training_set),
            'output_files': {
                'all_questions': questions_file,
                'easy': os.path.join(synthetic_dir, f'easy-questions_{workflow_id}.json'),
                'moderate': os.path.join(synthetic_dir, f'moderate-questions_{workflow_id}.json'),
                'difficult': os.path.join(synthetic_dir, f'difficult-questions_{workflow_id}.json'),
                'evaluation_set': eval_file,
                'training_set': train_file,
                # Legacy format for backward compatibility
                'legacy_training_set': legacy_train_file,
                'legacy_evaluation_set': legacy_test_file,
                # Per-difficulty training sets
                'easy_training': easy_train_file,
                'moderate_training': moderate_train_file,
                'difficult_training': difficult_train_file,
                # Per-difficulty evaluation sets
                'easy_evaluation': easy_eval_file,
                'moderate_evaluation': moderate_eval_file,
                'difficult_evaluation': difficult_eval_file
            }
        }

    except Exception as e:
        logger.error(f"Error in generate_synthetic_dataset_from_chunks: {e}")
        return {
            'status': 'error',
            'error': str(e),
            'questions': []
        }

def generate_synthetic_dataset(
    chunks_path: str,
    output_dir: str,
    chunking_method: str,
    llm_model: str,
    max_tokens_per_batch: int = 1500
) -> Dict[str, Any]:
    """
    Generate synthetic dataset from a chunks JSON file (for CLI/API usage).

    This is a wrapper around generate_synthetic_dataset_from_chunks that loads
    chunks from a file path first.

    Args:
        chunks_path: Path to the chunks JSON file
        output_dir: Output directory path
        chunking_method: Chunking method used (semantic, recursive, propositional)
        llm_model: LLM model name (e.g., gpt-4o-mini)
        max_tokens_per_batch: Maximum tokens per batch (default: 1500)

    Returns:
        Dictionary with status, questions, and statistics
    """
    try:
        # Load chunks from file
        logger.info(f"Loading chunks from: {chunks_path}")
        chunks_data = load_json(chunks_path)

        # Ensure chunks are in the expected format
        if isinstance(chunks_data, dict):
            # If it's a dict with a 'chunks' key, extract the chunks
            chunk_list = chunks_data.get('chunks', chunks_data.get('documents', []))
        elif isinstance(chunks_data, list):
            chunk_list = chunks_data
        else:
            raise ValueError(f"Unexpected chunks data format: {type(chunks_data)}")

        # Generate workflow ID from chunking method and timestamp
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        workflow_id = f"{chunking_method}_{timestamp}"

        logger.info(f"Processing {len(chunk_list)} chunks with workflow ID: {workflow_id}")

        # Call the main generation function
        result = generate_synthetic_dataset_from_chunks(
            chunk_data=chunk_list,
            workflow_id=workflow_id,
            output_dir=output_dir,
            max_tokens_per_batch=max_tokens_per_batch,
            llm_model=llm_model
        )

        logger.info(f"Synthetic dataset generation completed: {result.get('total_questions', 0)} questions generated")
        return result

    except Exception as e:
        logger.error(f"Error in generate_synthetic_dataset: {e}")
        raise 
