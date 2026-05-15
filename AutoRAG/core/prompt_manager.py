"""
Centralized Prompt Management for Multi-Language Support

This module provides a centralized system for managing prompts across different languages
in the model comparison lab system. It supports dynamic language switching and ensures
consistent prompt usage throughout the application.
"""

import logging
import json
import re
from typing import Dict, Optional, List, Any, Union
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompts.chat import SystemMessagePromptTemplate

# Import English prompts only; lab uses English prompts everywhere
from AutoRAG.evaluation.prompts import (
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

logger = logging.getLogger(__name__)

class PromptManager:
    """
    Centralized manager for prompt templates with multi-language support.
    
    Provides methods to retrieve prompts based on language preferences and
    ensures consistent prompt usage across the evaluation system.
    """
    
    SUPPORTED_LANGUAGES = ['de', 'en']
    DEFAULT_LANGUAGE = 'en'
    
    # Prompt registry: English prompts used for both 'de' and 'en'
    PROMPT_REGISTRY = {
        'baseline_answer': {
            'de': BASELINE_ANSWER_PROMPT_EN,
            'en': BASELINE_ANSWER_PROMPT_EN
        },
        'context_answer': {
            'de': CONTEXT_ANSWER_PROMPT_EN,
            'en': CONTEXT_ANSWER_PROMPT_EN
        },
        'answer_relevancy': {
            'de': ANSWER_RELEVANCY_PROMPT_EN,
            'en': ANSWER_RELEVANCY_PROMPT_EN
        },
        'faithfulness': {
            'de': FAITHFULNESS_PROMPT_EN,
            'en': FAITHFULNESS_PROMPT_EN
        },
        'precision_score': {
            'de': PRECISION_SCORE_PROMPT_EN,
            'en': PRECISION_SCORE_PROMPT_EN
        },
        'query_expansion': {
            'de': QUERY_EXPANSION_PROMPT_EN,
            'en': QUERY_EXPANSION_PROMPT_EN
        },
        'hyde_expansion': {
            'de': HYDE_EXPANSION_PROMPT_EN,
            'en': HYDE_EXPANSION_PROMPT_EN
        },
        'faithfulness_statements_generator': {
            'de': FAITHFULNESS_STATEMENTS_GENERATOR_PROMPT_EN,
            'en': FAITHFULNESS_STATEMENTS_GENERATOR_PROMPT_EN
        },
        'faithfulness_statements_verification': {
            'de': FAITHFULNESS_STATEMENTS_VERIFICATION_PROMPT_EN,
            'en': FAITHFULNESS_STATEMENTS_VERIFICATION_PROMPT_EN
        }
    }
    
    def __init__(self, default_language: str = 'en'):
        """
        Initialize PromptManager.
        
        Args:
            default_language: Default language for prompts ('de' or 'en')
        """
        self.default_language = default_language if default_language in self.SUPPORTED_LANGUAGES else self.DEFAULT_LANGUAGE
        logger.info(f"PromptManager initialized with default language: {self.default_language}")
    
    def get_prompt(self, prompt_name: str, language: Optional[str] = None) -> ChatPromptTemplate:
        """
        Get a prompt template by name and language.
        
        Args:
            prompt_name: Name of the prompt (e.g., 'baseline_answer', 'faithfulness')
            language: Language code ('de' or 'en'). If None, uses default language.
            
        Returns:
            ChatPromptTemplate for the specified prompt and language
            
        Raises:
            ValueError: If prompt name or language is not supported
        """
        # Use default language if none specified
        if language is None:
            language = self.default_language
            
        # Validate language
        if language not in self.SUPPORTED_LANGUAGES:
            logger.warning(f"Unsupported language '{language}', falling back to {self.default_language}")
            language = self.default_language
            
        # Validate prompt name
        if prompt_name not in self.PROMPT_REGISTRY:
            available_prompts = list(self.PROMPT_REGISTRY.keys())
            raise ValueError(f"Unknown prompt name '{prompt_name}'. Available prompts: {available_prompts}")
            
        # Get prompt template
        try:
            prompt_template = self.PROMPT_REGISTRY[prompt_name][language]
            logger.debug(f"Retrieved prompt '{prompt_name}' for language '{language}'")
            return prompt_template
        except KeyError:
            # Fallback to default language if specific language not available
            fallback_language = self.default_language if language != self.default_language else 'en'
            if fallback_language in self.PROMPT_REGISTRY[prompt_name]:
                logger.warning(f"Prompt '{prompt_name}' not available in '{language}', using '{fallback_language}'")
                return self.PROMPT_REGISTRY[prompt_name][fallback_language]
            else:
                raise ValueError(f"Prompt '{prompt_name}' not available in any supported language")
    
    def get_available_prompts(self) -> List[str]:
        """Get list of available prompt names."""
        return list(self.PROMPT_REGISTRY.keys())
    
    def get_supported_languages(self) -> List[str]:
        """Get list of supported language codes."""
        return self.SUPPORTED_LANGUAGES.copy()
    
    def is_prompt_available(self, prompt_name: str, language: str) -> bool:
        """
        Check if a prompt is available for a specific language.
        
        Args:
            prompt_name: Name of the prompt
            language: Language code
            
        Returns:
            True if prompt is available for the language, False otherwise
        """
        return (prompt_name in self.PROMPT_REGISTRY and 
                language in self.PROMPT_REGISTRY[prompt_name])
    
    def get_prompt_coverage(self) -> Dict[str, Dict[str, bool]]:
        """
        Get overview of prompt availability across languages.
        
        Returns:
            Dictionary mapping prompt names to language availability
        """
        coverage = {}
        for prompt_name in self.PROMPT_REGISTRY:
            coverage[prompt_name] = {}
            for language in self.SUPPORTED_LANGUAGES:
                coverage[prompt_name][language] = self.is_prompt_available(prompt_name, language)
        return coverage
    
    def set_default_language(self, language: str) -> None:
        """
        Set the default language for prompt retrieval.
        
        Args:
            language: Language code ('de' or 'en')
            
        Raises:
            ValueError: If language is not supported
        """
        if language not in self.SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language '{language}'. Supported languages: {self.SUPPORTED_LANGUAGES}")
        
        old_language = self.default_language
        self.default_language = language
        logger.info(f"Default language changed from '{old_language}' to '{language}'")
    
    def get_language_name(self, language_code: str) -> str:
        """
        Get human-readable language name from code.
        
        Args:
            language_code: Language code ('de' or 'en')
            
        Returns:
            Human-readable language name
        """
        language_names = {
            'de': 'German',
            'en': 'English'
        }
        return language_names.get(language_code, f"Unknown ({language_code})")


class LanguageAwarePromptMixin:
    """
    Mixin class to add language-aware prompt functionality to other classes.
    
    Classes that inherit from this mixin can easily retrieve prompts based on
    language settings without directly managing the PromptManager instance.
    """
    
    def __init__(self, *args, language: str = 'en', **kwargs):
        super().__init__(*args, **kwargs)
        self.prompt_manager = PromptManager(default_language=language)
        self.language = language
    
    def get_prompt(self, prompt_name: str, language: Optional[str] = None) -> ChatPromptTemplate:
        """Get prompt template using the mixin's prompt manager."""
        return self.prompt_manager.get_prompt(prompt_name, language or self.language)
    
    def set_language(self, language: str) -> None:
        """Set the language for this instance."""
        self.language = language
        self.prompt_manager.set_default_language(language)


# Factory functions for easy instantiation
def create_prompt_manager(default_language: str = 'en') -> PromptManager:
    """
    Create a PromptManager instance.
    
    Args:
        default_language: Default language for prompts
        
    Returns:
        PromptManager instance
    """
    return PromptManager(default_language)


def get_prompt_for_language(prompt_name: str, language: str = 'en') -> ChatPromptTemplate:
    """
    Quick function to get a prompt for a specific language.
    
    Args:
        prompt_name: Name of the prompt
        language: Language code
        
    Returns:
        ChatPromptTemplate for the specified prompt and language
    """
    manager = create_prompt_manager(language)
    return manager.get_prompt(prompt_name, language)


# Global prompt manager instance for convenience
_global_prompt_manager = None

def get_global_prompt_manager() -> PromptManager:
    """Get or create the global PromptManager instance."""
    global _global_prompt_manager
    if _global_prompt_manager is None:
        _global_prompt_manager = PromptManager()
    return _global_prompt_manager


def set_global_default_language(language: str) -> None:
    """Set the default language for the global PromptManager."""
    manager = get_global_prompt_manager()
    manager.set_default_language(language)


def format_few_shot_examples(examples: List[Dict[str, str]]) -> str:
    """
    Format user few-shot Q/A pairs with no extra headings or labels (avoids confusing the model).
    Intended to be appended to an existing SYSTEM message template.
    """
    if not examples:
        return ""

    # LangChain templates use `{var}` formatting. User few-shot answers often contain JSON like
    # `{"answer":"..."}` which must be escaped to avoid being interpreted as template variables.
    def _escape_langchain_braces(text: str) -> str:
        return (text or "").replace("{", "{{").replace("}", "}}")

    lines: List[str] = []
    for ex in examples:
        q = _escape_langchain_braces(str(ex.get("question", "")).strip())
        a = _escape_langchain_braces(str(ex.get("answer", "")).strip())
        if not q and not a:
            continue
        lines.append(f"Q: {q}")
        lines.append(f"A: {a}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _try_parse_json_loose(text: str) -> Optional[Union[dict, list]]:
    """Best-effort parse for user-provided JSON-ish text."""
    if not text:
        return None
    raw = text.strip()
    # First try strict json
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, (dict, list)):
            return parsed
    except Exception:
        pass

    # Then try json_repair if installed (already used elsewhere in the project)
    try:
        import json_repair  # type: ignore

        parsed = json_repair.loads(raw)
        if isinstance(parsed, (dict, list)):
            return parsed
    except Exception:
        return None
    return None


def _json_compact(obj: Union[dict, list]) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def normalize_few_shot_answer_for_prompt(prompt_key: str, answer_text: str) -> str:
    """
    Convert a user-provided example answer into the JSON shape expected by the prompt.

    This is intentionally heuristic: if the user already provided valid JSON (or JSON-repairable),
    we keep it (compacted). Otherwise we wrap/extract into the expected keys.
    """
    prompt_key = (prompt_key or "").strip()
    answer_text = (answer_text or "").strip()

    parsed = _try_parse_json_loose(answer_text)
    if parsed is not None:
        return _json_compact(parsed)

    # Baseline + context answer prompts
    if prompt_key in {"baseline_answer", "context_answer"}:
        return _json_compact({"answer": answer_text or "No Answer"})

    # Scoring prompts
    if prompt_key == "answer_relevancy":
        m = re.search(r"\b(10|[1-9])\b", answer_text)
        score = int(m.group(1)) if m else 5
        reasoning = answer_text
        return _json_compact({"answer_relevancy_score": score, "reasoning": reasoning})

    if prompt_key == "faithfulness":
        m = re.search(r"\b(10|[1-9])\b", answer_text)
        score = int(m.group(1)) if m else 5
        reasoning = answer_text
        return _json_compact({"faithfulness_score": score, "reasoning": reasoning})

    if prompt_key == "precision_score":
        # Expected is a JSON array of {score, reasoning}. If user gave something non-JSON,
        # wrap into a single-item list.
        m = re.search(r"\b(10|[1-9])\b", answer_text)
        score = int(m.group(1)) if m else 5
        return _json_compact([{"score": score, "reasoning": answer_text}])

    # Query expansion / HyDE prompts
    if prompt_key == "query_expansion":
        # These prompts expect {"question":[...]} in the base templates.
        # If user provided plain text, treat as single suggestion.
        return _json_compact({"question": [answer_text] if answer_text else []})

    if prompt_key == "hyde_expansion":
        return _json_compact({"answer": answer_text})

    # Faithfulness statements prompts
    if prompt_key == "faithfulness_statements_generator":
        # Expected: {"extracted_statement":[...]}
        statements = [s.strip("- ").strip() for s in answer_text.splitlines() if s.strip()]
        if not statements and answer_text:
            statements = [answer_text]
        return _json_compact({"extracted_statement": statements})

    if prompt_key == "faithfulness_statements_verification":
        # Expected: [{"statement":..., "verdict":"yes|no", "reason":...}, ...]
        # If user gives free text, wrap it into a single no/unknown verdict entry.
        return _json_compact([{"statement": "", "verdict": "no", "reason": answer_text}])

    # Default fallback: wrap as an answer field
    return _json_compact({"answer": answer_text})


def normalize_few_shot_examples_for_prompt(prompt_key: str, examples: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Normalize all examples for a prompt (especially the answer JSON format)."""
    normalized: List[Dict[str, str]] = []
    for ex in examples or []:
        q = str((ex or {}).get("question", "")).strip()
        a_raw = str((ex or {}).get("answer", "")).strip()
        a = normalize_few_shot_answer_for_prompt(prompt_key, a_raw)
        if not q and not a:
            continue
        normalized.append({"question": q, "answer": a})
    return normalized


def apply_few_shot(prompt: ChatPromptTemplate, examples: Optional[List[Dict[str, str]]]) -> ChatPromptTemplate:
    """
    Return a new ChatPromptTemplate with few-shot examples appended to the first SYSTEM message.
    If no SYSTEM message exists, prepend one.
    """
    examples = examples or []
    block = format_few_shot_examples(examples)
    if not block:
        return prompt

    messages = list(getattr(prompt, "messages", []) or [])
    if not messages:
        return ChatPromptTemplate.from_messages([("system", block)])

    first = messages[0]
    first_name = first.__class__.__name__.lower()
    if "system" in first_name and hasattr(first, "prompt") and hasattr(first.prompt, "template"):
        base_template = first.prompt.template
        merged = (base_template.rstrip() + "\n\n" + block).rstrip() + "\n"
        messages[0] = SystemMessagePromptTemplate.from_template(merged)
        return ChatPromptTemplate.from_messages(messages)

    # No system message at start – prepend one with just the examples block.
    return ChatPromptTemplate.from_messages([("system", block)] + messages)


if __name__ == "__main__":
    # Example usage and testing
    print("=== PromptManager Demo ===")
    
    # Create prompt manager
    pm = create_prompt_manager('en')
    
    print(f"Supported languages: {pm.get_supported_languages()}")
    print(f"Available prompts: {pm.get_available_prompts()}")
    
    # Test prompt retrieval
    try:
        baseline_prompt = pm.get_prompt('baseline_answer', 'en')
        print(f"✓ Retrieved baseline_answer prompt in English")
        
        faithfulness_prompt = pm.get_prompt('faithfulness', 'de')
        print(f"✓ Retrieved faithfulness prompt in German")
        
        # Test coverage
        coverage = pm.get_prompt_coverage()
        print(f"\nPrompt coverage:")
        for prompt_name, languages in coverage.items():
            available_langs = [lang for lang, available in languages.items() if available]
            print(f"  {prompt_name}: {available_langs}")
            
    except ValueError as e:
        print(f"✗ Error: {e}")
    
    print("\n=== Language-aware Mixin Demo ===")
    
    class TestEvaluator(LanguageAwarePromptMixin):
        def __init__(self, language='en'):
            super().__init__(language=language)
            
        def evaluate(self, prompt_name: str):
            prompt = self.get_prompt(prompt_name)
            return f"Using {prompt_name} prompt in {self.language}"
    
    evaluator = TestEvaluator('en')
    print(evaluator.evaluate('answer_relevancy'))
    
    evaluator.set_language('de')
    print(evaluator.evaluate('faithfulness'))
