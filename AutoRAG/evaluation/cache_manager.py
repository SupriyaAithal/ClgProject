"""
Evaluation Cache Manager for Model Comparison Lab

This module implements smart file-based caching for evaluation workflows,
significantly reducing re-evaluation time and API costs by caching intermediate results.

Inspired by the caching pattern from the Jupyter notebook evaluation workflow.

Features:
- Multi-stage caching (retrieval, generation, metrics)
- Hash-based cache validation
- Automatic cache invalidation
- Resumable evaluations
- Granular cache management

Usage:
    cache = EvaluationCache(workflow_id="my_workflow")

    # Try to get cached result
    cached = cache.get_cached_result('generation', 'gte-large_semantic_baseline', config_hash)
    if cached:
        use_cached_result(cached)
    else:
        result = expensive_computation()
        cache.save_result('generation', 'gte-large_semantic_baseline', result, config_hash)
"""

import json
import hashlib
import logging
from pathlib import Path
from typing import Optional, Dict, List, Any
from datetime import datetime
import shutil

logger = logging.getLogger(__name__)


class CacheValidationError(Exception):
    """Raised when cache validation fails"""
    pass


class EvaluationCache:
    """
    Manages caching for evaluation stages to avoid redundant computations.

    Cache Structure:
        evaluation_results/{workflow_id}/
        ├── metadata.json                           # Workflow metadata
        ├── cache_index.json                        # Cache manifest
        ├── retrieved_contexts/                     # Stage 1: Retrieval
        │   ├── {combination_key}.json
        │   └── {combination_key}_metadata.json
        ├── generated_answers/                      # Stage 2: Generation
        │   ├── {combination_key}.json
        │   └── {combination_key}_metadata.json
        ├── embedding_metrics/                      # Stage 3: Embedding metrics
        │   ├── {combination_key}.json
        │   └── {combination_key}_metadata.json
        └── llm_metrics/                            # Stage 4: LLM metrics
            ├── {combination_key}_relevancy.json
            ├── {combination_key}_faithfulness.json
            └── {combination_key}_precision.json
    """

    # Evaluation stages in dependency order
    STAGES = ['retrieval', 'generation', 'embedding_metrics', 'llm_metrics']

    # Stage subdirectories
    STAGE_DIRS = {
        'retrieval': 'retrieved_contexts',
        'generation': 'generated_answers',
        'embedding_metrics': 'embedding_metrics',
        'llm_metrics': 'llm_metrics'
    }

    def __init__(self, workflow_id: str, base_dir: str = "evaluation_results", enable_cache: bool = True):
        """
        Initialize evaluation cache manager.

        Args:
            workflow_id: Unique workflow identifier
            base_dir: Base directory for cache storage
            enable_cache: Whether caching is enabled (for testing/debugging)
        """
        self.workflow_id = workflow_id
        self.base_dir = Path(base_dir)
        self.cache_dir = self.base_dir / workflow_id
        self.enable_cache = enable_cache

        # Create cache directory structure
        if enable_cache:
            self._init_cache_directories()

        # Load or create cache index
        self.cache_index = self._load_cache_index()

        logger.info(f"EvaluationCache initialized for workflow '{workflow_id}' (caching {'enabled' if enable_cache else 'disabled'})")

    def _init_cache_directories(self):
        """Create cache directory structure"""
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        for stage_dir in self.STAGE_DIRS.values():
            (self.cache_dir / stage_dir).mkdir(exist_ok=True)

        logger.debug(f"Cache directories initialized at {self.cache_dir}")

    def _load_cache_index(self) -> Dict[str, Any]:
        """Load cache index or create new one"""
        index_path = self.cache_dir / 'cache_index.json'

        if index_path.exists():
            try:
                with open(index_path, 'r') as f:
                    index = json.load(f)
                logger.debug(f"Loaded cache index with {len(index.get('cache_entries', []))} entries")
                return index
            except Exception as e:
                logger.warning(f"Failed to load cache index: {e}, creating new one")

        # Create new index
        index = {
            'workflow_id': self.workflow_id,
            'created_at': datetime.now().isoformat(),
            'last_updated': datetime.now().isoformat(),
            'cache_entries': []
        }
        self._save_cache_index(index)
        return index

    def _save_cache_index(self, index: Dict[str, Any]):
        """Save cache index to disk"""
        if not self.enable_cache:
            return

        index['last_updated'] = datetime.now().isoformat()
        index_path = self.cache_dir / 'cache_index.json'

        try:
            # Atomic write: write to temp file then rename
            temp_path = index_path.with_suffix('.tmp')
            with open(temp_path, 'w') as f:
                json.dump(index, f, indent=2)
            temp_path.replace(index_path)
            logger.debug("Cache index saved")
        except Exception as e:
            logger.error(f"Failed to save cache index: {e}")

    def get_combination_key(self, embedding_model: str, chunking_method: str, features: List[str]) -> str:
        """
        Generate unique key for model/chunking/feature combination.

        Args:
            embedding_model: Embedding model name
            chunking_method: Chunking method
            features: List of features

        Returns:
            Unique combination key (e.g., "gte-large_semantic_baseline")
        """
        # Normalize model name (remove slashes, hyphens)
        model_clean = embedding_model.replace('/', '-').replace('_', '-').lower()

        # Sort features for consistency
        features_str = '-'.join(sorted(features)) if features else 'baseline'

        return f"{model_clean}_{chunking_method}_{features_str}"

    def get_config_hash(self, config_subset: Dict[str, Any]) -> str:
        """
        Generate hash from configuration subset.

        Args:
            config_subset: Relevant configuration parameters

        Returns:
            MD5 hash string
        """
        # Sort keys for consistency
        config_json = json.dumps(config_subset, sort_keys=True)
        return hashlib.md5(config_json.encode()).hexdigest()

    def get_cached_result(self,
                         stage: str,
                         combination_key: str,
                         config_hash: str) -> Optional[Dict[str, Any]]:
        """
        Load cached result if valid.

        Args:
            stage: Evaluation stage name
            combination_key: Unique combination identifier
            config_hash: Configuration hash for validation

        Returns:
            Cached result dictionary or None if not found/invalid
        """
        if not self.enable_cache:
            return None

        if stage not in self.STAGES:
            logger.warning(f"Invalid stage '{stage}', must be one of {self.STAGES}")
            return None

        # Get cache file path
        cache_file = self._get_cache_file_path(stage, combination_key)
        metadata_file = self._get_metadata_file_path(stage, combination_key)

        if not cache_file.exists():
            logger.debug(f"Cache miss: {stage}/{combination_key}")
            return None

        # Validate metadata
        if metadata_file.exists():
            try:
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)

                # Check hash match
                if metadata.get('config_hash') != config_hash:
                    logger.info(f"Cache invalid: {stage}/{combination_key} (config changed)")
                    return None

                logger.info(f"Cache hit: {stage}/{combination_key} (saved {metadata.get('timestamp')})")
            except Exception as e:
                logger.warning(f"Failed to validate cache metadata: {e}")
                return None
        else:
            logger.debug(f"Cache metadata missing for {stage}/{combination_key}, using anyway")

        # Load cached result
        try:
            with open(cache_file, 'r') as f:
                result = json.load(f)
            logger.info(f"✅ Using cached {stage} for {combination_key}")
            return result
        except Exception as e:
            logger.error(f"Failed to load cached result: {e}")
            return None

    def save_result(self,
                   stage: str,
                   combination_key: str,
                   result: Dict[str, Any],
                   config_hash: str):
        """
        Save result to cache.

        Args:
            stage: Evaluation stage name
            combination_key: Unique combination identifier
            result: Result data to cache
            config_hash: Configuration hash
        """
        if not self.enable_cache:
            return

        if stage not in self.STAGES:
            logger.warning(f"Invalid stage '{stage}', not caching")
            return

        # Get cache file paths
        cache_file = self._get_cache_file_path(stage, combination_key)
        metadata_file = self._get_metadata_file_path(stage, combination_key)

        try:
            # Save result (atomic write)
            temp_file = cache_file.with_suffix('.tmp')
            with open(temp_file, 'w') as f:
                json.dump(result, f, indent=2)
            temp_file.replace(cache_file)

            # Save metadata
            metadata = {
                'stage': stage,
                'combination_key': combination_key,
                'config_hash': config_hash,
                'timestamp': datetime.now().isoformat(),
                'result_size': len(json.dumps(result))
            }
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)

            # Update cache index
            self._update_cache_index(stage, combination_key, config_hash)

            logger.info(f"💾 Cached {stage} for {combination_key}")
        except Exception as e:
            logger.error(f"Failed to save cache: {e}")

    def _get_cache_file_path(self, stage: str, combination_key: str) -> Path:
        """Get path to cache file for stage/combination"""
        stage_dir = self.STAGE_DIRS[stage]
        return self.cache_dir / stage_dir / f"{combination_key}.json"

    def _get_metadata_file_path(self, stage: str, combination_key: str) -> Path:
        """Get path to metadata file for stage/combination"""
        stage_dir = self.STAGE_DIRS[stage]
        return self.cache_dir / stage_dir / f"{combination_key}_metadata.json"

    def _update_cache_index(self, stage: str, combination_key: str, config_hash: str):
        """Update cache index with new entry"""
        # Find existing entry
        entry = None
        for e in self.cache_index['cache_entries']:
            if e['combination_key'] == combination_key:
                entry = e
                break

        # Create new entry if not found
        if entry is None:
            entry = {
                'combination_key': combination_key,
                'stages_completed': {}
            }
            self.cache_index['cache_entries'].append(entry)

        # Update stage info
        entry['stages_completed'][stage] = {
            'timestamp': datetime.now().isoformat(),
            'hash': config_hash
        }

        self._save_cache_index(self.cache_index)

    def invalidate(self, stage: Optional[str] = None, combination_key: Optional[str] = None):
        """
        Invalidate cache entries.

        Args:
            stage: If provided, invalidate only this stage (and downstream)
            combination_key: If provided, invalidate only this combination
        """
        if not self.enable_cache:
            logger.info("Cache is disabled, no invalidation needed")
            return

        if combination_key and stage:
            # Invalidate specific stage for specific combination
            logger.info(f"Invalidating {stage} for {combination_key}")
            self._invalidate_single(stage, combination_key)
        elif combination_key:
            # Invalidate all stages for specific combination
            logger.info(f"Invalidating all stages for {combination_key}")
            for s in self.STAGES:
                self._invalidate_single(s, combination_key)
        elif stage:
            # Invalidate specific stage for all combinations
            logger.info(f"Invalidating {stage} for all combinations")
            stage_dir = self.cache_dir / self.STAGE_DIRS[stage]
            if stage_dir.exists():
                shutil.rmtree(stage_dir)
                stage_dir.mkdir()
        else:
            # Invalidate everything
            logger.info(f"Invalidating entire cache for workflow {self.workflow_id}")
            if self.cache_dir.exists():
                shutil.rmtree(self.cache_dir)
                self._init_cache_directories()
            self.cache_index = self._load_cache_index()

    def _invalidate_single(self, stage: str, combination_key: str):
        """Invalidate single cache entry"""
        cache_file = self._get_cache_file_path(stage, combination_key)
        metadata_file = self._get_metadata_file_path(stage, combination_key)

        if cache_file.exists():
            cache_file.unlink()
        if metadata_file.exists():
            metadata_file.unlink()

        # Update index
        for entry in self.cache_index['cache_entries']:
            if entry['combination_key'] == combination_key:
                if stage in entry['stages_completed']:
                    del entry['stages_completed'][stage]

        self._save_cache_index(self.cache_index)

    def list_cached_combinations(self) -> List[Dict[str, Any]]:
        """
        List all cached combinations with completion status.

        Returns:
            List of combination info dictionaries
        """
        return self.cache_index.get('cache_entries', [])

    def get_cache_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.

        Returns:
            Dictionary with cache statistics
        """
        stats = {
            'workflow_id': self.workflow_id,
            'cache_enabled': self.enable_cache,
            'total_combinations': len(self.cache_index.get('cache_entries', [])),
            'stages': {}
        }

        for stage in self.STAGES:
            stage_dir = self.cache_dir / self.STAGE_DIRS[stage]
            if stage_dir.exists():
                cache_files = list(stage_dir.glob('*.json'))
                # Filter out metadata files
                cache_files = [f for f in cache_files if not f.name.endswith('_metadata.json')]
                stats['stages'][stage] = {
                    'cached_combinations': len(cache_files),
                    'total_size_mb': sum(f.stat().st_size for f in cache_files) / (1024 * 1024)
                }
            else:
                stats['stages'][stage] = {
                    'cached_combinations': 0,
                    'total_size_mb': 0
                }

        return stats

    def print_cache_status(self):
        """Print human-readable cache status"""
        stats = self.get_cache_stats()

        print(f"\n{'='*70}")
        print(f"Cache Status for Workflow: {stats['workflow_id']}")
        print(f"{'='*70}")
        print(f"Cache Enabled: {stats['cache_enabled']}")
        print(f"Total Combinations Tracked: {stats['total_combinations']}")
        print(f"\nStage-wise Cache Status:")
        print(f"{'-'*70}")

        for stage, stage_stats in stats['stages'].items():
            cached = stage_stats['cached_combinations']
            size_mb = stage_stats['total_size_mb']
            print(f"  {stage:20s}: {cached:3d} cached | {size_mb:6.2f} MB")

        print(f"{'='*70}\n")
