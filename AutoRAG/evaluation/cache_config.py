"""
Cache Configuration for Evaluation Workflow

This module defines which configuration parameters affect each evaluation stage,
enabling intelligent cache invalidation based on configuration changes.

For example:
- Changing retrieval depth → Invalidate retrieval cache (and downstream)
- Changing LLM model → Invalidate generation cache (and downstream)
- Changing faithfulness prompt → Invalidate only faithfulness metrics
"""

from typing import Dict, List, Any


class CacheConfiguration:
    """
    Defines configuration dependencies for each evaluation stage.

    This enables hash-based cache validation: if relevant config changes,
    cache is automatically invalid ated.
    """

    @staticmethod
    def get_retrieval_config(config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get configuration parameters that affect retrieval stage.

        Changes to these parameters require re-running retrieval.

        Args:
            config: Full evaluation configuration

        Returns:
            Subset of config relevant to retrieval
        """
        return {
            'top_k_retrieval': config.get('top_k_retrieval', 10),
            'enable_reranking': config.get('enable_reranking', False),
            'enable_query_expansion': config.get('enable_query_expansion', False),
            'enable_hyde': config.get('enable_hyde', False),
            # Reranking affects retrieval depth (30 vs 15)
            'reranker_depth': 30 if config.get('enable_reranking') else 15
        }

    @staticmethod
    def get_generation_config(config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get configuration parameters that affect answer generation stage.

        Changes to these parameters require re-running generation.

        Args:
            config: Full evaluation configuration

        Returns:
            Subset of config relevant to generation
        """
        return {
            'llm_model_generation': config.get('llm_model_generation', 'gpt-4o-mini'),
            'llm_temperature': config.get('llm_temperature', 0.0),
            # Note: Retrieved contexts from previous stage are inputs
            # If retrieval config changes, generation cache is still valid
            # (it's the contexts that changed, not generation logic)
        }

    @staticmethod
    def get_embedding_metrics_config(config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get configuration parameters that affect embedding metrics stage.

        Changes to these parameters require re-running embedding metrics.

        Args:
            config: Full evaluation configuration

        Returns:
            Subset of config relevant to embedding metrics
        """
        return {
            # Embedding metrics are deterministic based on embeddings
            # No LLM involved, so very stable
            'precision_threshold': config.get('precision_threshold', 0.75),
            'embedding_model': config.get('embedding_model', 'base')  # Which model is being evaluated
        }

    @staticmethod
    def get_llm_metrics_config(config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get configuration parameters that affect LLM metrics stage.

        Changes to these parameters require re-running LLM metrics.

        Args:
            config: Full evaluation configuration

        Returns:
            Subset of config relevant to LLM metrics
        """
        return {
            'llm_model_evaluation': config.get('llm_model_evaluation', 'gpt-4o-mini'),
            'llm_temperature': config.get('llm_temperature', 0.0),
            # Note: If prompts change, this hash should change
            # In practice, prompts are in prompts.py, so code change detection needed
            # For now, rely on manual invalidation for prompt changes
        }

    @staticmethod
    def get_stage_config(stage: str, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get configuration for specific stage.

        Args:
            stage: Stage name ('retrieval', 'generation', 'embedding_metrics', 'llm_metrics')
            config: Full evaluation configuration

        Returns:
            Subset of config relevant to stage
        """
        stage_config_map = {
            'retrieval': CacheConfiguration.get_retrieval_config,
            'generation': CacheConfiguration.get_generation_config,
            'embedding_metrics': CacheConfiguration.get_embedding_metrics_config,
            'llm_metrics': CacheConfiguration.get_llm_metrics_config
        }

        if stage not in stage_config_map:
            raise ValueError(f"Unknown stage: {stage}")

        return stage_config_map[stage](config)

    @staticmethod
    def get_downstream_stages(stage: str) -> List[str]:
        """
        Get list of stages that depend on given stage.

        If a stage is invalidated, all downstream stages must also be invalidated.

        Args:
            stage: Stage name

        Returns:
            List of downstream stage names
        """
        # Stage dependency chain
        stage_order = ['retrieval', 'generation', 'embedding_metrics', 'llm_metrics']

        if stage not in stage_order:
            return []

        stage_idx = stage_order.index(stage)
        return stage_order[stage_idx + 1:]  # All stages after this one


class CachePolicy:
    """
    Defines caching policies and behaviors.
    """

    # Default cache expiration (days)
    DEFAULT_EXPIRATION_DAYS = 30

    # Maximum cache size per workflow (MB)
    MAX_CACHE_SIZE_MB = 5000  # 5 GB

    # Whether to enable cache by default
    DEFAULT_ENABLE_CACHE = True

    # Whether to use cache even if hash doesn't match (risky)
    ALLOW_STALE_CACHE = False

    # Whether to save cache even on errors
    SAVE_PARTIAL_RESULTS = False

    # Cache compression (future feature)
    ENABLE_COMPRESSION = False

    @staticmethod
    def should_use_cache(force_refresh: bool = False, enable_cache: bool = True) -> bool:
        """
        Determine if cache should be used.

        Args:
            force_refresh: Force re-computation (ignore cache)
            enable_cache: Global cache enable flag

        Returns:
            True if cache should be used
        """
        if force_refresh:
            return False

        if not enable_cache:
            return False

        return CachePolicy.DEFAULT_ENABLE_CACHE

    @staticmethod
    def should_save_cache(enable_cache: bool = True, has_errors: bool = False) -> bool:
        """
        Determine if results should be saved to cache.

        Args:
            enable_cache: Global cache enable flag
            has_errors: Whether computation had errors

        Returns:
            True if results should be cached
        """
        if not enable_cache:
            return False

        if has_errors and not CachePolicy.SAVE_PARTIAL_RESULTS:
            return False

        return True


# Convenience function for workflow integration
def create_cache_config(eval_config: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Create complete cache configuration from evaluation config.

    Args:
        eval_config: Evaluation configuration dictionary

    Returns:
        Dictionary mapping stage names to their config subsets
    """
    return {
        'retrieval': CacheConfiguration.get_retrieval_config(eval_config),
        'generation': CacheConfiguration.get_generation_config(eval_config),
        'embedding_metrics': CacheConfiguration.get_embedding_metrics_config(eval_config),
        'llm_metrics': CacheConfiguration.get_llm_metrics_config(eval_config)
    }
