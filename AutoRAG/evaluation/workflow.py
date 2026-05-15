"""Main evaluation workflow implementation"""

# Configure matplotlib to use non-interactive backend to avoid GUI issues
import matplotlib
matplotlib.use('Agg')

# Set environment variables to prevent multiprocessing issues
import os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

from typing import Dict, List, Any, Optional
from pathlib import Path
import json
import time
import logging
from concurrent.futures import ThreadPoolExecutor
# IMPORTANT: Don't import SentenceTransformer at module level
# Import it locally in methods to allow environment variables to be set first

from .config import EvaluationConfig
from .metrics import MetricsEvaluator
from .visualization import EvaluationVisualizer
from .validation import (
    EvaluationError,
    ConfigurationError,
    InputValidationError,
    TestQuery,
    EvaluationRequest,
    validate_evaluation_results,
    validate_visualization_data,
    validate_model_name
)
from .monitoring import EvaluationMonitor, time_metric
from .base import BaseEvaluator
from .context_cleaning import clean_contexts_list, clean_llm_response
from AutoRAG.utils.logging import get_logger
from AutoRAG.vector_db_manager import VectorDatabaseManager
from AutoRAG.utils.workflow_paths import (
    get_root,
    get_workflow_dirs,
    list_workflows,
)
from datetime import datetime

logger = get_logger(__name__)

def _fewshot_debug_dump(prompt_key: str, prompt, params: Dict[str, Any], mode: str, builtin_count: int, user_count: int) -> None:
    """
    Debug-only dump of the *effective system message* after few-shot injection.
    Enabled via AUTORAG_FEWSHOT_DEBUG=1/true/yes/on.
    """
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

class EvaluationWorkflow(BaseEvaluator):
    """Orchestrates the evaluation process for RAG pipelines"""
    
    def __init__(
        self,
        config: Optional[EvaluationConfig] = None,
        vector_db_path: str = "./simple_vector_db",
        language: str = "en",
        prompt_customizations: Optional[Dict[str, Any]] = None,
    ):
        # Initialize parent class (BaseEvaluator)
        super().__init__(config)

        # Store language for consistent prompt selection
        self.language = language.lower() if language else "en"
        logger.info(f"EvaluationWorkflow initialized with language: {self.language}")

        # Persisted few-shot examples per prompt template (optional)
        self.prompt_customizations: Dict[str, Any] = prompt_customizations or {}

        self.metrics = MetricsEvaluator(self.config, language=self.language, prompt_customizations=self.prompt_customizations)
        self.visualizer = EvaluationVisualizer(self.config.results_dir)
        self.monitor = None

        # Initialize vector database manager
        self.vector_db_manager = VectorDatabaseManager(vector_db_path)

        # Model mapping for collection names - expanded for all models
        self.model_collection_mapping = {
            'microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract': 'pubmedbert_global',
            'BAAI/bge-large-en-v1.5': 'bge_large_global',
            'Alibaba-NLP/gte-large-en-v1.5': 'gte_large_global',

        }

        # No default test queries - synthetic dataset is required
        self.default_test_queries = None

        # Cache for fine-tuned models
        self._fine_tuned_models_cache = {}

        # Initialize RerankerManager for cross-encoder reranking
        if self.config.enable_reranking:
            try:
                from .rag_features import RerankerManager
                self.reranker_manager = RerankerManager(device="cpu")
                logger.info("RerankerManager initialized for evaluation workflow")
            except Exception as e:
                logger.error(f"Failed to initialize RerankerManager: {e}")
                logger.warning("Reranking will be disabled for this evaluation")
                self.reranker_manager = None
        else:
            self.reranker_manager = None
            logger.info("Reranking disabled in configuration")

        # Base directory for workflow artefacts
        self.workflow_root = get_root(create=False)
    
    def _get_device_for_model(self, model_path: str) -> str:
        """
        Determine appropriate device for embedding model during evaluation.

        Uses CUDA if available, otherwise CPU.

        Args:
            model_path: HuggingFace model name or local path

        Returns:
            Device string ('cuda' or 'cpu')
        """
        # Extract model name from path (handle both HF names and local paths)
        model_name = model_path
        if '/' in model_path and not model_path.startswith('./'):
            # HuggingFace name like "BAAI/bge-large-en-v1.5"
            model_name = model_path
        elif model_path.startswith('./fine_tuned_models/'):
            # Local fine-tuned model path - extract base model info from path
            # Path format: ./fine_tuned_models/{workflow_id}_{base_model}_{timestamp}/best_model
            # We can infer from the path or check config.json
            import json
            from pathlib import Path
            config_path = Path(model_path).parent / "config.json"
            if config_path.exists():
                with open(config_path) as f:
                    config = json.load(f)
                    model_name = config.get('base_model_name', model_path)
            else:
                model_name = model_path
        
        # Force CPU for embedding models to leave GPU memory free for Ollama LLM
        device = "cpu"
        logger.info(f"Using CPU for evaluation embeddings: {model_name} (GPU reserved for Ollama LLM)")

        return device
        
    def _enhance_query_for_retrieval(self, query: str) -> List[str]:
        """Enhance queries to improve retrieval for specific patterns"""
        enhanced_queries = [query]  # Always include original query
        
        query_lower = query.lower()
        
        # Date-related query enhancements
        if any(term in query_lower for term in ["review date", "next review", "date"]):
            enhanced_queries.extend([
                query.replace("review date", "Next Review"),
                query.replace("next review date", "Next Review"),
                query + " review publication date",
                "Next Review: " + query.split()[-1] if query.endswith("?") else query
            ])
        
        # Manual/document specific enhancements
        if "manual" in query_lower or "handbook" in query_lower:
            enhanced_queries.extend([
                query.replace("Manual", "Handbuch"),
                query.replace("manual", "handbook"),
                query + " publication information"
            ])
        
        # Remove duplicates while preserving order
        seen = set()
        unique_queries = []
        for q in enhanced_queries:
            if q not in seen:
                seen.add(q)
                unique_queries.append(q)
        
        if len(unique_queries) > 1:
            logger.debug(f"Enhanced query '{query}' to {len(unique_queries)} variants")
            
        return unique_queries
    
    def _process_contexts_for_model(self, contexts: List[str], model_path: str) -> List[str]:
        """Process contexts based on model-specific requirements"""
        if not contexts:
            return contexts
        
        model_name = model_path.lower()
        
        # BiomedNLP-PubMedBERT has specific constraints
        if 'pubmedbert' in model_name or 'biomednlp' in model_name:
            logger.debug(f"Applying BiomedNLP-PubMedBERT specific context processing")
            
            # Truncate contexts to fit 512 token limit (roughly 400 chars per context)
            # Leave room for query and prompt overhead
            max_context_length = 300  # Conservative limit
            processed_contexts = []
            
            for i, ctx in enumerate(contexts):
                if len(ctx) > max_context_length:
                    # Truncate but try to keep complete sentences
                    truncated = ctx[:max_context_length]
                    # Find last complete sentence ending
                    last_period = truncated.rfind('.')
                    last_exclamation = truncated.rfind('!')
                    last_question = truncated.rfind('?')
                    
                    sentence_end = max(last_period, last_exclamation, last_question)
                    if sentence_end > max_context_length * 0.7:  # Keep if at least 70% of content
                        truncated = truncated[:sentence_end + 1]
                    
                    processed_contexts.append(truncated)
                    logger.debug(f"Truncated context {i+1} from {len(ctx)} to {len(truncated)} chars for PubMedBERT")
                else:
                    processed_contexts.append(ctx)
            
            # Limit to fewer contexts for PubMedBERT due to token constraints
            return processed_contexts[:3]  # Use only top 3 contexts
        
        # For other models, return as-is
        return contexts

    def _discover_fine_tuned_models(self, workflow_id: str) -> Dict[str, str]:
        """
        Discover fine-tuned models for a specific workflow.

        Args:
            workflow_id: Workflow identifier

        Returns:
            Dictionary mapping base model names to fine-tuned model paths
        """
        fine_tuned_models = {}

        try:
            # Check deployment registry first
            registry_path = Path("./fine_tuned_models/deployment_registry.json")
            if registry_path.exists():
                with open(registry_path, 'r') as f:
                    registry = json.load(f)

                # Look for models registered for this workflow
                for key, entry in registry.items():
                    if entry.get('workflow_id') == workflow_id:
                        base_model = entry.get('base_model')
                        model_path = entry.get('model_path')

                        if base_model and model_path and Path(model_path).exists():
                            fine_tuned_models[base_model] = model_path
                            logger.info(f"Found fine-tuned model for {base_model}: {model_path}")

            # Also scan fine_tuned_models directory for models from this workflow
            fine_tuned_dir = Path("./fine_tuned_models")
            if fine_tuned_dir.exists():
                for workflow_dir in fine_tuned_dir.iterdir():
                    if not workflow_dir.is_dir():
                        continue

                    # Check if directory name matches workflow pattern
                    if workflow_id in workflow_dir.name:
                        # Look for config.json to identify base model
                        for timestamp_dir in workflow_dir.iterdir():
                            if not timestamp_dir.is_dir():
                                continue

                            config_path = timestamp_dir / "config.json"
                            if config_path.exists():
                                try:
                                    with open(config_path, 'r') as f:
                                        config = json.load(f)

                                    base_model = config.get('base_model_name')
                                    best_model_path = timestamp_dir / "best_model"

                                    if base_model and best_model_path.exists():
                                        # Only add if not already in registry
                                        if base_model not in fine_tuned_models:
                                            fine_tuned_models[base_model] = str(best_model_path)
                                            logger.info(f"Found fine-tuned model (via scan) for {base_model}: {best_model_path}")
                                except Exception as e:
                                    logger.debug(f"Error reading config from {config_path}: {e}")

            logger.info(f"Discovered {len(fine_tuned_models)} fine-tuned models for workflow {workflow_id}")
            return fine_tuned_models

        except Exception as e:
            logger.error(f"Error discovering fine-tuned models: {e}")
            return {}

    def _get_all_models_for_evaluation(self, workflow_id: str) -> List[Dict[str, Any]]:
        """
        Get all models for evaluation including base and fine-tuned models.

        Args:
            workflow_id: Workflow identifier

        Returns:
            List of model dictionaries with 'name', 'path', and 'is_fine_tuned' keys
        """
        all_models = []

        # Add base models
        for base_model in self.config.embedding_models:
            all_models.append({
                'name': base_model,
                'path': base_model,  # HuggingFace model name
                'is_fine_tuned': False,
                'display_name': base_model.split('/')[-1]  # e.g., "gte-large-en-v1.5"
            })

        # Add fine-tuned models if enabled
        if self.config.include_fine_tuned_models:
            fine_tuned_models = self._discover_fine_tuned_models(workflow_id)

            for base_model, model_path in fine_tuned_models.items():
                # Create display name with -FT suffix
                base_display_name = base_model.split('/')[-1]
                display_name = f"{base_display_name}-FT"

                all_models.append({
                    'name': base_model,  # Keep base model name as reference
                    'path': model_path,  # Local path to fine-tuned model
                    'is_fine_tuned': True,
                    'display_name': display_name,
                    'base_model': base_model
                })

        logger.info(f"Total models for evaluation: {len(all_models)} ({sum(1 for m in all_models if not m['is_fine_tuned'])} base + {sum(1 for m in all_models if m['is_fine_tuned'])} fine-tuned)")
        return all_models

    def list_available_synthetic_datasets(self) -> List[Dict[str, Any]]:
        """List all available synthetic datasets with metadata"""
        try:
            datasets = []
            for workflow_id in list_workflows(base_dir=self.workflow_root):
                workflow_dirs = get_workflow_dirs(workflow_id, base_dir=self.workflow_root, create=False)
                synthetic_dir = workflow_dirs["synthetic_dir"]
                if not synthetic_dir.exists():
                    continue

                for file_path in synthetic_dir.glob("synthetic-questions_*.json"):
                    try:
                        stat = file_path.stat()
                        with open(file_path, 'r') as f:
                            dataset = json.load(f)

                        datasets.append({
                            'workflow_id': workflow_id,
                            'file_path': str(file_path),
                            'question_count': len(dataset),
                            'created_time': stat.st_ctime,
                            'modified_time': stat.st_mtime,
                            'file_size': stat.st_size
                        })

                    except Exception as e:
                        logger.warning(f"Could not read metadata for {file_path}: {e}")
            
            # Sort by modification time (most recent first)
            datasets.sort(key=lambda x: x['modified_time'], reverse=True)
            
            return datasets
            
        except Exception as e:
            logger.error(f"Error listing synthetic datasets: {e}")
            return []

    def _get_workflow_metadata(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        """Get workflow metadata to understand synthetic dataset relationships"""
        try:
            workflow_dirs = get_workflow_dirs(
                workflow_id,
                base_dir=self.workflow_root,
                create=False,
            )

            # Per-workflow result file
            workflow_result_path = workflow_dirs["workflow_dir"] / "workflow_result.json"
            if workflow_result_path.exists():
                with open(workflow_result_path, 'r') as f:
                    return json.load(f)

            # Legacy status directory under workflow root
            workflow_status_path = self.workflow_root / "workflow_status" / f"{workflow_id}.json"
            if workflow_status_path.exists():
                with open(workflow_status_path, 'r') as f:
                    return json.load(f)
                    
        except Exception as e:
            logger.debug(f"Could not load workflow metadata for {workflow_id}: {e}")
        
        return None

    def _load_chunks_for_workflow(self, workflow_id: str, chunking_method: str = 'semantic') -> Dict[int, str]:
        """
        Load chunks for a workflow and create a mapping from chunk ID to chunk content.

        Args:
            workflow_id: Workflow identifier
            chunking_method: Chunking method to load (default: 'semantic')

        Returns:
            Dictionary mapping chunk IDs to chunk content
        """
        try:
            workflow_dirs = get_workflow_dirs(
                workflow_id,
                base_dir=self.workflow_root,
                create=False,
            )
            # Try multiple strategies to find chunk files

            # Strategy 1: Check workflow_result.json for saved_chunk_files
            workflow_result_path = workflow_dirs["workflow_dir"] / "workflow_result.json"
            if workflow_result_path.exists():
                with open(workflow_result_path, 'r') as f:
                    workflow_result = json.load(f)

                if 'saved_chunk_files' in workflow_result:
                    chunk_path = workflow_result['saved_chunk_files'].get(chunking_method)
                    if chunk_path:
                        chunk_file = Path(chunk_path)
                        if chunk_file.exists():
                            logger.info(f"Loading chunks from workflow metadata: {chunk_file}")
                            with open(chunk_file, 'r') as f:
                                chunks = json.load(f)

                            # Create mapping from chunk ID to content
                            # Support both integer and string chunk IDs
                            chunk_mapping = {}
                            for i, chunk in enumerate(chunks):
                                # Try to get chunk_id (string) or id (could be int or string)
                                chunk_id = chunk.get('chunk_id', chunk.get('id', i))
                                chunk_content = chunk.get('content', chunk.get('text', ''))

                                # Always store by array index (synthetic dataset uses these)
                                chunk_mapping[i] = chunk_content
                                chunk_mapping[str(i)] = chunk_content

                                # Also store by chunk_id for other lookup patterns
                                if isinstance(chunk_id, str):
                                    chunk_mapping[chunk_id] = chunk_content
                                    try:
                                        chunk_mapping[int(chunk_id)] = chunk_content
                                    except ValueError:
                                        pass
                                else:
                                    chunk_mapping[chunk_id] = chunk_content
                                    chunk_mapping[str(chunk_id)] = chunk_content

                            logger.info(f"Loaded {len(chunks)} chunks (with {len(chunk_mapping)} mappings) for workflow {workflow_id}")
                            return chunk_mapping

            # Strategy 2: Try workflow-specific directory using helper paths
            chunks_dir = workflow_dirs["chunks_dir"]

            # Ensure chunking_method is a string (defensive check)
            if isinstance(chunking_method, list):
                logger.warning(f"chunking_method is a list in _load_chunks_for_workflow, taking first element: {chunking_method}")
                chunking_method = chunking_method[0] if chunking_method else str(chunking_method)
            chunking_method = str(chunking_method)
            
            candidate_files = [
                chunks_dir / f"{chunking_method}_chunks.json",
                chunks_dir / f"{chunking_method}_chunks_{workflow_id}.json",
                chunks_dir / f"{chunking_method.replace('-', '_')}_chunks.json",
            ]
            candidate_files.extend(sorted(chunks_dir.glob("*_chunks.json")))

            for chunk_file in candidate_files:
                if not chunk_file.exists():
                    continue

                logger.info(f"Loading chunks from workflow directory: {chunk_file}")
                with open(chunk_file, 'r') as f:
                    chunks = json.load(f)

                chunk_mapping = {}
                for i, chunk in enumerate(chunks):
                    chunk_id = chunk.get('chunk_id', chunk.get('id', i))
                    chunk_content = chunk.get('content', chunk.get('text', ''))

                    if isinstance(chunk_id, str):
                        chunk_mapping[chunk_id] = chunk_content
                        try:
                            chunk_mapping[int(chunk_id)] = chunk_content
                        except ValueError:
                            pass
                    else:
                        chunk_mapping[chunk_id] = chunk_content
                        chunk_mapping[str(chunk_id)] = chunk_content

                logger.info(
                    f"Loaded {len(chunks)} chunks (with {len(chunk_mapping)} mappings) "
                    f"for workflow {workflow_id}"
                )
                return chunk_mapping

            logger.warning(f"Could not find chunk files for workflow {workflow_id}, chunking method {chunking_method}")
            return {}

        except Exception as e:
            logger.error(f"Error loading chunks for workflow {workflow_id}: {e}")
            return {}

    def _convert_chunk_ids_to_content(self, test_queries: List[Dict[str, Any]], workflow_id: str) -> List[Dict[str, Any]]:
        """
        Convert chunk IDs in context field to actual chunk content.

        IMPROVED: Better validation and logging of missing chunks.

        Args:
            test_queries: List of test queries with context as chunk IDs
            workflow_id: Workflow identifier

        Returns:
            List of test queries with context as chunk content strings
        """
        try:
            logger.info("=" * 70)
            logger.info("🔍 GROUND TRUTH CONVERSION - STARTING DIAGNOSTICS")
            logger.info("=" * 70)
            logger.info(f"Converting chunk IDs to content for {len(test_queries)} queries")
            
            # Load chunks for this workflow (semantic chunks are used for synthetic datasets)
            chunk_mapping = self._load_chunks_for_workflow(workflow_id, 'semantic')

            if not chunk_mapping:
                logger.error(f"❌ No chunks found for workflow {workflow_id}, context will be empty")
                logger.error(f"   This will cause all ground truth contexts to be missing!")
                return test_queries
            else:
                logger.info(f"✅ Loaded {len(chunk_mapping)} chunks for conversion")
                # Log sample chunk ID patterns
                sample_keys = list(chunk_mapping.keys())[:10]
                logger.debug(f"   Sample chunk IDs in mapping: {sample_keys}")
                logger.debug(f"   Sample chunk ID types: {[type(k).__name__ for k in sample_keys]}")
            
            # Track conversion statistics
            missing_chunks = {}
            total_chunks_requested = 0
            total_chunks_found = 0
            chunks_by_type = {
                'int': {'requested': 0, 'found': 0},
                'str': {'requested': 0, 'found': 0},
                'other': {'requested': 0, 'found': 0}
            }
            conversion_methods = {
                'direct_match': 0,
                'prefix_removed': 0,
                'prefix_added': 0,
                'integer_conversion': 0,
                'partial_match': 0,
                'already_content': 0,
                'failed': 0
            }

            # Convert each query's context
            converted_queries = []
            queries_with_context = 0
            queries_without_context = 0
            queries_with_empty_context_after_conversion = 0
            
            for query_idx, query in enumerate(test_queries):
                query_copy = query.copy()
                query_id = query.get('id', query_idx)

                # Get context field - may be list of integers (chunk IDs)
                context = query_copy.get('context', [])

                if context and isinstance(context, list) and len(context) > 0:
                    queries_with_context += 1
                    original_context_count = len(context)
                    
                    # Convert chunk IDs to chunk content
                    context_content = []
                    query_missing_chunks = []

                    for item in context:
                        total_chunks_requested += 1
                        item_type = type(item).__name__
                        
                        if isinstance(item, int):
                            chunks_by_type['int']['requested'] += 1
                            # It's a chunk ID - look up the content
                            chunk_content = chunk_mapping.get(item, '')
                            if chunk_content:
                                context_content.append(chunk_content)
                                total_chunks_found += 1
                                chunks_by_type['int']['found'] += 1
                                conversion_methods['direct_match'] += 1
                                logger.debug(f"  Q{query_id}: Found chunk ID {item} (int) via direct match")
                            else:
                                query_missing_chunks.append(item)
                                conversion_methods['failed'] += 1
                                logger.warning(f"  ❌ Q{query_id}: Chunk ID {item} (int) not found in chunk mapping")
                                
                                # Try string conversion
                                str_key = str(item)
                                chunk_content = chunk_mapping.get(str_key, '')
                                if chunk_content:
                                    context_content.append(chunk_content)
                                    total_chunks_found += 1
                                    chunks_by_type['int']['found'] += 1
                                    conversion_methods['integer_conversion'] += 1
                                    query_missing_chunks.remove(item)  # Remove from missing
                                    logger.debug(f"  ✓ Q{query_id}: Found chunk ID {item} after converting to string '{str_key}'")
                                
                        elif isinstance(item, str):
                            chunks_by_type['str']['requested'] += 1
                            # It's a string - could be chunk ID or actual content
                            chunk_content = self._find_chunk_content_robust(item, chunk_mapping, workflow_id, conversion_methods)
                            
                            if chunk_content:
                                context_content.append(chunk_content)
                                total_chunks_found += 1
                                chunks_by_type['str']['found'] += 1
                            else:
                                # Item is not in mapping - check if it looks like a chunk ID
                                if self._looks_like_chunk_id(item):
                                    # Looks like a chunk ID but not found
                                    query_missing_chunks.append(item)
                                    conversion_methods['failed'] += 1
                                    logger.warning(f"  ❌ Q{query_id}: Chunk ID '{item}' (str) not found after all search strategies")
                                    logger.debug(f"      Question: {query.get('question', 'N/A')[:80]}...")
                                    
                                    # Try debugging chunk mapping keys
                                    if logger.isEnabledFor(logging.DEBUG):
                                        sample_keys = list(chunk_mapping.keys())[:10]
                                        logger.debug(f"      Sample chunk mapping keys: {sample_keys}")
                                        
                                        # Check for similar keys
                                        item_lower = item.lower()
                                        similar_keys = [k for k in chunk_mapping.keys() if str(k).lower().endswith(item_lower.split('_')[-1])][:3]
                                        if similar_keys:
                                            logger.debug(f"      Similar keys found: {similar_keys}")
                                else:
                                    # Probably actual content, use as-is
                                    context_content.append(item)
                                    total_chunks_found += 1
                                    chunks_by_type['str']['found'] += 1
                                    conversion_methods['already_content'] += 1
                                    logger.debug(f"  ✓ Q{query_id}: Using string item as direct content (not a chunk ID): '{item[:50]}...'")
                        else:
                            chunks_by_type['other']['requested'] += 1
                            logger.warning(f"  ⚠️  Q{query_id}: Unknown context item type: {type(item).__name__} - {item}")

                    if original_context_count > 0 and len(context_content) == 0:
                        queries_with_empty_context_after_conversion += 1
                        logger.warning(f"  ⚠️  Q{query_id}: Lost all {original_context_count} context chunks during conversion!")

                    if query_missing_chunks:
                        missing_chunks[query_id] = {
                            'question': query.get('question', 'N/A')[:80],
                            'missing_chunk_ids': query_missing_chunks,
                            'original_count': original_context_count,
                            'converted_count': len(context_content)
                        }

                    query_copy['context'] = context_content
                else:
                    # No context or empty context
                    queries_without_context += 1
                    query_copy['context'] = []
                    logger.debug(f"  Q{query_id}: No context provided (empty or missing)")

                converted_queries.append(query_copy)

            # Detailed summary report
            logger.info("=" * 70)
            logger.info("📊 GROUND TRUTH CONVERSION - SUMMARY")
            logger.info("=" * 70)
            logger.info(f"✅ Converted {len(converted_queries)} queries")
            logger.info(f"   - Queries with context: {queries_with_context}")
            logger.info(f"   - Queries without context: {queries_without_context}")
            logger.info(f"   - Queries that lost all context: {queries_with_empty_context_after_conversion}")
            
            logger.info(f"")
            logger.info(f"📈 Chunk Conversion Statistics:")
            logger.info(f"   - Total chunks requested: {total_chunks_requested}")
            logger.info(f"   - Total chunks found: {total_chunks_found}")
            if total_chunks_requested > 0:
                success_rate = 100 * total_chunks_found / total_chunks_requested
                logger.info(f"   - Success rate: {success_rate:.1f}%")
                
                if success_rate < 90:
                    logger.warning(f"   ⚠️  LOW CONVERSION RATE: Only {success_rate:.1f}% of chunks converted successfully")
                    logger.warning(f"      This may indicate chunk ID format mismatches!")
            
            logger.info(f"")
            logger.info(f"🔢 Conversion by Item Type:")
            for item_type, stats in chunks_by_type.items():
                if stats['requested'] > 0:
                    found_pct = 100 * stats['found'] / stats['requested']
                    logger.info(f"   - {item_type}: {stats['found']}/{stats['requested']} ({found_pct:.1f}%)")
            
            logger.info(f"")
            logger.info(f"🔧 Conversion Methods Used:")
            for method, count in conversion_methods.items():
                if count > 0:
                    logger.info(f"   - {method}: {count}")
            
            if missing_chunks:
                logger.warning("")
                logger.warning("⚠️  QUESTIONS WITH MISSING GROUND TRUTH CHUNKS:")
                logger.warning(f"   {len(missing_chunks)} questions affected")
                for query_id, info in list(missing_chunks.items())[:10]:  # Show first 10
                    logger.warning(f"")
                    logger.warning(f"   ❌ Q{query_id}:")
                    logger.warning(f"      Question: {info['question']}")
                    logger.warning(f"      Missing chunks: {info['missing_chunk_ids']}")
                    logger.warning(f"      Context: {info['original_count']} → {info['converted_count']} chunks")
                if len(missing_chunks) > 10:
                    logger.warning(f"   ... and {len(missing_chunks) - 10} more questions with missing chunks")
                
                # Calculate impact
                total_queries = len(converted_queries)
                affected_pct = 100 * len(missing_chunks) / max(1, total_queries)
                logger.warning(f"")
                logger.warning(f"   📊 Impact: {affected_pct:.1f}% of queries affected ({len(missing_chunks)}/{total_queries})")
                
                if affected_pct > 50:
                    logger.error(f"   🚨 CRITICAL: More than 50% of queries have missing ground truth chunks!")
                    logger.error(f"      Precision evaluation will be severely impacted!")
            else:
                logger.info("")
                logger.info("✅ All ground truth chunks converted successfully!")
            
            logger.info("=" * 70)
            logger.info("🔍 GROUND TRUTH CONVERSION - COMPLETE")
            logger.info("=" * 70)

            return converted_queries

        except Exception as e:
            logger.error(f"❌ Error converting chunk IDs to content: {e}")
            logger.error(f"   Exception type: {type(e).__name__}")
            import traceback
            logger.error(f"   Traceback: {traceback.format_exc()}")
            # Return original queries as fallback
            return test_queries

    def _find_chunk_content_robust(self, chunk_id: str, chunk_mapping: Dict, workflow_id: str, conversion_methods: Dict[str, int] = None) -> str:
        """
        Robust chunk content finder with multiple fallback strategies.
        
        Args:
            chunk_id: The chunk identifier to look up
            chunk_mapping: Dictionary mapping chunk IDs to content
            workflow_id: Workflow identifier for logging
            conversion_methods: Optional dictionary to track which conversion method succeeded
            
        Returns:
            Chunk content if found, empty string otherwise
        """
        # Strategy 1: Direct lookup
        chunk_content = chunk_mapping.get(chunk_id, '')
        if chunk_content:
            if conversion_methods is not None:
                conversion_methods['direct_match'] = conversion_methods.get('direct_match', 0) + 1
            logger.debug(f"✓ Found chunk via direct match: '{chunk_id}'")
            return chunk_content
            
        # Strategy 2: Remove common prefixes
        prefixes_to_try = ['chunk_', 'semantic_', 'recursive_', 'propositional_']
        for prefix in prefixes_to_try:
            if chunk_id.startswith(prefix):
                clean_id = chunk_id[len(prefix):]
                chunk_content = chunk_mapping.get(clean_id, '')
                if chunk_content:
                    if conversion_methods is not None:
                        conversion_methods['prefix_removed'] = conversion_methods.get('prefix_removed', 0) + 1
                    logger.debug(f"✓ Found chunk after removing '{prefix}' prefix: '{chunk_id}' -> '{clean_id}'")
                    return chunk_content
                    
        # Strategy 3: Add common prefixes if chunk_id doesn't have them
        for prefix in prefixes_to_try:
            prefixed_id = f"{prefix}{chunk_id}"
            chunk_content = chunk_mapping.get(prefixed_id, '')
            if chunk_content:
                if conversion_methods is not None:
                    conversion_methods['prefix_added'] = conversion_methods.get('prefix_added', 0) + 1
                logger.debug(f"✓ Found chunk after adding '{prefix}' prefix: '{chunk_id}' -> '{prefixed_id}'")
                return chunk_content
                
        # Strategy 4: Try converting to/from integer
        try:
            # If it's a string that could be an integer
            if chunk_id.isdigit():
                int_id = int(chunk_id)
                chunk_content = chunk_mapping.get(int_id, '')
                if chunk_content:
                    if conversion_methods is not None:
                        conversion_methods['integer_conversion'] = conversion_methods.get('integer_conversion', 0) + 1
                    logger.debug(f"✓ Found chunk using integer key: '{chunk_id}' -> {int_id}")
                    return chunk_content
        except (ValueError, TypeError):
            pass
            
        # Strategy 5: Try partial matching (fuzzy search)
        chunk_id_lower = chunk_id.lower()
        for key in chunk_mapping.keys():
            key_str = str(key).lower()
            if chunk_id_lower in key_str or key_str in chunk_id_lower:
                chunk_content = chunk_mapping[key]
                if chunk_content:
                    if conversion_methods is not None:
                        conversion_methods['partial_match'] = conversion_methods.get('partial_match', 0) + 1
                    logger.debug(f"✓ Found chunk using partial match: '{chunk_id}' -> '{key}'")
                    return chunk_content
                    
        return ""
    
    def _looks_like_chunk_id(self, item: str) -> bool:
        """
        Determine if a string looks like a chunk ID rather than actual content.
        
        Args:
            item: String to check
            
        Returns:
            True if it looks like a chunk ID, False if it looks like content
        """
        # Short strings with underscores are likely chunk IDs
        if '_' in item and len(item) < 100:
            return True
            
        # Strings that are all digits are likely chunk IDs
        if item.isdigit():
            return True
            
        # Strings starting with known chunk prefixes
        chunk_prefixes = ['chunk_', 'semantic_', 'recursive_', 'propositional_']
        if any(item.startswith(prefix) for prefix in chunk_prefixes):
            return True
            
        # Strings with specific patterns (like hex IDs)
        if len(item) < 50 and all(c.isalnum() or c in '_-' for c in item):
            # Check if it has a pattern like chunk IDs
            parts = item.split('_')
            if len(parts) >= 2 and any(part.isdigit() for part in parts):
                return True
                
        return False

    def load_synthetic_dataset_from_workflow(self, workflow_id: str, prefer_evaluation_set: bool = True) -> Optional[List[Dict[str, Any]]]:
        """
        Load synthetic dataset that was generated during workflow execution.

        Args:
            workflow_id: Workflow identifier
            prefer_evaluation_set: If True, prefer loading the evaluation set over all questions

        Returns:
            List of questions or None if not found
        """
        try:
            # Dynamic discovery of synthetic dataset files
            workflow_dirs = get_workflow_dirs(
                workflow_id,
                base_dir=self.workflow_root,
                create=False,
            )
            synthetic_dir = workflow_dirs["synthetic_dir"]

            if not synthetic_dir.exists():
                logger.warning(f"Synthetic dataset directory not found: {synthetic_dir}")
                return None

            # Strategy 1: Try loading evaluation set first (preferred for evaluation)
            if prefer_evaluation_set:
                for pattern in [f"evaluation-set_{workflow_id}.json", f"evaluation-set_{workflow_id}_*.json"]:
                    eval_files = list(synthetic_dir.glob(pattern))
                    if eval_files:
                        eval_path = eval_files[0]
                        logger.info(f"Loading evaluation set: {eval_path}")
                        with open(eval_path, 'r') as f:
                            synthetic_dataset = json.load(f)

                        # Validate the dataset
                        if self.validate_synthetic_dataset(synthetic_dataset):
                            logger.info(f"Loaded {len(synthetic_dataset)} questions from evaluation set")
                            return synthetic_dataset
                        else:
                            logger.warning("Evaluation set validation failed, trying other strategies")

            # Strategy 2: Try exact workflow_id match for all questions
            for pattern in [f"synthetic-questions_{workflow_id}.json", f"synthetic-questions_{workflow_id}_*.json"]:
                question_files = list(synthetic_dir.glob(pattern))
                if question_files:
                    questions_path = question_files[0]
                    logger.info(f"Loading all questions: {questions_path}")
                    with open(questions_path, 'r') as f:
                        synthetic_dataset = json.load(f)

                    if self.validate_synthetic_dataset(synthetic_dataset):
                        logger.info(f"Loaded {len(synthetic_dataset)} questions from all questions file")
                        return synthetic_dataset

            # Strategy 3: Check workflow metadata for synthetic dataset references
            workflow_metadata = self._get_workflow_metadata(workflow_id)
            if workflow_metadata:
                # First check for new unified synthetic_dataset field (from regenerate endpoint)
                if 'synthetic_dataset' in workflow_metadata:
                    dataset_info = workflow_metadata['synthetic_dataset']
                    output_files = dataset_info.get('synthetic_dataset_files', {})

                    # Try evaluation set first
                    if prefer_evaluation_set and 'evaluation_set' in output_files:
                        eval_file = Path(output_files['evaluation_set'])
                        if not eval_file.is_absolute():
                            eval_file = workflow_dirs["workflow_dir"] / eval_file
                        if eval_file.exists():
                            logger.info(f"Found evaluation set from unified synthetic_dataset metadata: {eval_file}")
                            with open(eval_file, 'r') as f:
                                synthetic_dataset = json.load(f)
                            if self.validate_synthetic_dataset(synthetic_dataset):
                                logger.info(f"✅ Loaded {len(synthetic_dataset)} questions from stored evaluation set")
                                return synthetic_dataset

                    # Fall back to all questions
                    if 'all_questions' in output_files:
                        all_questions_file = Path(output_files['all_questions'])
                        if not all_questions_file.is_absolute():
                            all_questions_file = workflow_dirs["workflow_dir"] / all_questions_file
                        if all_questions_file.exists():
                            logger.info(f"Found all questions from unified synthetic_dataset metadata: {all_questions_file}")
                            with open(all_questions_file, 'r') as f:
                                synthetic_dataset = json.load(f)
                            if self.validate_synthetic_dataset(synthetic_dataset):
                                logger.info(f"✅ Loaded {len(synthetic_dataset)} questions from stored synthetic dataset")
                                return synthetic_dataset

                # Look for legacy synthetic dataset references in workflow results (old format)
                for key in ['synthetic_dataset_semantic', 'synthetic_dataset_recursive', 'synthetic_dataset_propositional']:
                    if key in workflow_metadata:
                        dataset_info = workflow_metadata[key]
                        output_files = dataset_info.get('output_files', {})

                        # Try evaluation set first
                        if prefer_evaluation_set and 'evaluation_set' in output_files:
                            eval_file = Path(output_files['evaluation_set'])
                            if not eval_file.is_absolute():
                                eval_file = workflow_dirs["workflow_dir"] / eval_file
                            if eval_file.exists():
                                logger.info(f"Found evaluation set from workflow metadata: {eval_file}")
                                with open(eval_file, 'r') as f:
                                    synthetic_dataset = json.load(f)
                                if self.validate_synthetic_dataset(synthetic_dataset):
                                    return synthetic_dataset

                        # Fall back to all questions
                        if 'all_questions' in output_files:
                            all_questions_file = Path(output_files['all_questions'])
                            if not all_questions_file.is_absolute():
                                all_questions_file = workflow_dirs["workflow_dir"] / all_questions_file
                            if all_questions_file.exists():
                                logger.info(f"Found all questions from workflow metadata: {all_questions_file}")
                                with open(all_questions_file, 'r') as f:
                                    synthetic_dataset = json.load(f)
                                if self.validate_synthetic_dataset(synthetic_dataset):
                                    return synthetic_dataset

            # Strategy 4: Search for any synthetic dataset files and use the most recent one
            synthetic_files = list(synthetic_dir.glob("evaluation-set_*.json" if prefer_evaluation_set else "synthetic-questions_*.json"))

            if not synthetic_files and prefer_evaluation_set:
                # Fall back to all questions if evaluation set not found
                synthetic_files = list(synthetic_dir.glob("synthetic-questions_*.json"))

            if not synthetic_files:
                logger.warning(f"No synthetic dataset files found in {synthetic_dir}")
                return None

            # Sort by modification time (most recent first)
            synthetic_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            most_recent_file = synthetic_files[0]

            logger.info(f"Using most recent synthetic dataset: {most_recent_file}")
            logger.info(f"Available files: {[f.name for f in synthetic_files[:5]]}")  # Show top 5

            with open(most_recent_file, 'r') as f:
                synthetic_dataset = json.load(f)

            # Validate the dataset
            if not self.validate_synthetic_dataset(synthetic_dataset):
                logger.warning("Dataset validation failed but proceeding anyway")

            logger.info(f"Loaded {len(synthetic_dataset)} questions from synthetic dataset")

            # Basic size validation
            if len(synthetic_dataset) < 10:
                logger.warning(f"Only {len(synthetic_dataset)} questions found. Consider regenerating synthetic dataset for better evaluation coverage.")

            return synthetic_dataset

        except Exception as e:
            logger.error(f"Error loading synthetic dataset for workflow {workflow_id}: {e}")
            return None

    def load_training_dataset(self, workflow_id: str) -> Optional[List[Dict[str, Any]]]:
        """
        Load training dataset for a workflow.

        Args:
            workflow_id: Workflow identifier

        Returns:
            List of training questions or None if not found
        """
        try:
            workflow_dirs = get_workflow_dirs(
                workflow_id,
                base_dir=self.workflow_root,
                create=False,
            )
            synthetic_dir = workflow_dirs["synthetic_dir"]

            if not synthetic_dir.exists():
                return None

            # Try different training set file patterns
            for pattern in [f"training-set_{workflow_id}.json", f"training-set_{workflow_id}_*.json"]:
                train_files = list(synthetic_dir.glob(pattern))
                if train_files:
                    train_path = train_files[0]
                    logger.info(f"Loading training set: {train_path}")
                    with open(train_path, 'r') as f:
                        training_dataset = json.load(f)

                    logger.info(f"Loaded {len(training_dataset)} questions from training set")
                    return training_dataset

            logger.warning(f"No training set found for workflow {workflow_id}")
            return None

        except Exception as e:
            logger.error(f"Error loading training dataset: {e}")
            return None

    def validate_synthetic_dataset(self, dataset: List[Dict[str, Any]]) -> bool:
        """
        Validate synthetic dataset structure and content.

        Args:
            dataset: List of question dictionaries

        Returns:
            True if valid, False otherwise
        """
        try:
            if not dataset or not isinstance(dataset, list):
                logger.error("Dataset is empty or not a list")
                return False

            if len(dataset) == 0:
                logger.error("Dataset contains no questions")
                return False

            # Check first few questions for required fields
            required_fields = ['question', 'answer', 'type']
            sample_size = min(5, len(dataset))

            for i, question in enumerate(dataset[:sample_size]):
                if not isinstance(question, dict):
                    logger.error(f"Question {i} is not a dictionary")
                    return False

                missing_fields = [field for field in required_fields if field not in question]
                if missing_fields:
                    logger.warning(f"Question {i} missing fields: {missing_fields}")

                # Validate difficulty type (German or English)
                question_type = question.get('type', '').lower()
                valid_types = ['easy', 'einfach', 'moderate', 'mittel', 'difficult', 'schwer', 'schwierig']
                if question_type not in valid_types:
                    logger.warning(f"Question {i} has invalid type: {question_type}")

            logger.info(f"Dataset validation passed: {len(dataset)} questions")
            return True

        except Exception as e:
            logger.error(f"Error validating dataset: {e}")
            return False

    def get_dataset_statistics(self, workflow_id: str) -> Dict[str, Any]:
        """
        Get comprehensive statistics for a synthetic dataset.

        Args:
            workflow_id: Workflow identifier

        Returns:
            Dictionary with statistics
        """
        try:
            workflow_dirs = get_workflow_dirs(
                workflow_id,
                base_dir=self.workflow_root,
                create=False,
            )
            synthetic_dir = workflow_dirs["synthetic_dir"]

            # Find dataset file
            dataset_file = None
            for pattern in [f"synthetic-questions_{workflow_id}.json", f"synthetic-questions_{workflow_id}_*.json"]:
                matches = list(synthetic_dir.glob(pattern))
                if matches:
                    dataset_file = matches[0]
                    break

            if not dataset_file:
                return {'error': 'Dataset not found'}

            # Load all questions
            with open(dataset_file, 'r') as f:
                questions = json.load(f)

            # Count by difficulty (support both German and English)
            easy_count = len([q for q in questions if q.get('type') in ['easy', 'einfach']])
            moderate_count = len([q for q in questions if q.get('type') in ['moderate', 'mittel']])
            difficult_count = len([q for q in questions if q.get('type') in ['difficult', 'schwer', 'schwierig']])

            total = len(questions)

            # Load evaluation and training sets
            eval_dataset = self.load_synthetic_dataset_from_workflow(workflow_id, prefer_evaluation_set=True)
            train_dataset = self.load_training_dataset(workflow_id)

            eval_count = len(eval_dataset) if eval_dataset else 0
            train_count = len(train_dataset) if train_dataset else 0

            # Calculate percentages
            easy_pct = round((easy_count / total * 100), 1) if total > 0 else 0
            moderate_pct = round((moderate_count / total * 100), 1) if total > 0 else 0
            difficult_pct = round((difficult_count / total * 100), 1) if total > 0 else 0

            return {
                'workflow_id': workflow_id,
                'total_questions': total,
                'easy_questions': easy_count,
                'moderate_questions': moderate_count,
                'difficult_questions': difficult_count,
                'evaluation_count': eval_count,
                'training_count': train_count,
                'distribution': {
                    'easy_percentage': easy_pct,
                    'moderate_percentage': moderate_pct,
                    'difficult_percentage': difficult_pct
                },
                'file_path': str(dataset_file)
            }

        except Exception as e:
            logger.error(f"Error getting dataset statistics: {e}")
            return {'error': str(e)}

    @time_metric("evaluation")
    def run_evaluation(self,
                      workflow_id: str,
                      chunking_methods: Optional[List[str]] = None,
                      embedding_models: Optional[List[str]] = None,
                      test_queries: Optional[List[Dict[str, Any]]] = None,
                      progress_callback: Optional[callable] = None,
                      skip_validation: bool = False) -> Dict[str, Any]:
        """Run full evaluation workflow with all combinations

        Args:
            workflow_id: Workflow identifier
            chunking_methods: List of chunking methods to evaluate
            embedding_models: List of embedding models to evaluate
            test_queries: Optional pre-loaded test queries
            progress_callback: Optional progress callback function
            skip_validation: Skip pre-evaluation validation (not recommended)
        """
        try:
            # Initialize monitoring
            self.monitor = EvaluationMonitor(
                workflow_id=workflow_id,
                output_dir=self.config.results_dir
            )

            # Use configuration defaults if not provided
            chunking_methods = chunking_methods or self.config.chunking_methods

            # Get all models for evaluation (base + fine-tuned)
            all_models = self._get_all_models_for_evaluation(workflow_id)

            # If embedding_models were explicitly provided, filter to only those
            if embedding_models:
                # Filter to only the requested models
                all_models = [m for m in all_models if m['name'] in embedding_models]

            # Try to load synthetic dataset from workflow results first
            if not test_queries:
                test_queries = self.load_synthetic_dataset_from_workflow(workflow_id)
                
            # Require synthetic dataset - no fallback to hardcoded questions
            if not test_queries:
                expected_dir = get_workflow_dirs(
                    workflow_id,
                    base_dir=self.workflow_root,
                    create=False,
                )["synthetic_dir"]
                # Provide detailed debugging information
                available_datasets = self.list_available_synthetic_datasets()
                
                error_msg = f"No synthetic dataset found for workflow {workflow_id}.\n"
                error_msg += "Evaluation requires a valid synthetic dataset with real questions.\n\n"
                
                if available_datasets:
                    error_msg += f"Available synthetic datasets ({len(available_datasets)} found):\n"
                    for dataset in available_datasets[:5]:  # Show first 5
                        error_msg += f"  - {dataset['workflow_id']}: {dataset['question_count']} questions (modified: {datetime.fromtimestamp(dataset['modified_time']).strftime('%Y-%m-%d %H:%M:%S')})\n"
                    if len(available_datasets) > 5:
                        error_msg += f"  ... and {len(available_datasets) - 5} more\n"
                else:
                    error_msg += "No synthetic datasets found in the system.\n"
                
                error_msg += "\nPossible solutions:\n"
                error_msg += "1. Ensure the workflow has completed synthetic dataset generation\n"
                error_msg += "2. Check that 'generate_synthetic_dataset' was enabled during workflow execution\n"
                error_msg += f"3. Verify the synthetic dataset directory exists: {expected_dir}\n"
                error_msg += "4. Run a new workflow with synthetic dataset generation enabled\n"
                
                raise ValueError(error_msg)

            # CRITICAL: Validate pipeline before evaluation to prevent retrieval issues
            if not skip_validation:
                logger.info("=" * 70)
                logger.info("RUNNING PRE-EVALUATION VALIDATION")
                logger.info("=" * 70)

                try:
                    # Import validation module
                    import sys
                    sys.path.insert(0, str(Path(__file__).parent.parent))
                    from pipeline_validation import validate_before_evaluation

                    # Find chunks and synthetic dataset files
                    chunks_file = self._find_chunks_file(workflow_id)
                    synthetic_file = self._find_synthetic_dataset_file(workflow_id)

                    if chunks_file and synthetic_file:
                        # Get collection names from model names
                        collection_names = []
                        for m in all_models:
                            model_name = m['name']
                            # Ensure model_name is a string (defensive check)
                            if isinstance(model_name, list):
                                logger.warning(f"model name in all_models is a list, taking first element: {model_name}")
                                model_name = model_name[0] if model_name else str(model_name)
                            model_name = str(model_name)
                            for cm in self.config.chunking_methods:
                                collection_name = self.vector_db_manager.GLOBAL_COLLECTIONS.get((model_name, cm), f"{model_name.replace('/', '_').replace('-', '_')}_{cm}")
                                collection_names.append(collection_name)

                        # Run validation
                        validation_passed, validation_results = validate_before_evaluation(
                            workflow_id,
                            str(chunks_file),
                            str(synthetic_file),
                            list(set(collection_names)),  # Unique collection names
                            str(self.vector_db_manager.db_path)
                        )

                        if not validation_passed:
                            logger.error("=" * 70)
                            logger.error("❌ VALIDATION FAILED - EVALUATION CANNOT PROCEED")
                            logger.error("=" * 70)

                            # Create detailed error message
                            error_msg = "Pre-evaluation validation failed. This prevents the retrieval issue where 90% of questions fail to retrieve context.\n\n"

                            dataset_compat = validation_results.get('dataset_compatibility', {})
                            if not dataset_compat.get('valid'):
                                unretrievable = dataset_compat.get('unretrievable_questions', 0)
                                total = dataset_compat.get('total_questions', 0)
                                if total > 0:
                                    error_msg += f"Issue: {unretrievable}/{total} questions ({100*unretrievable/total:.1f}%) cannot retrieve context from vector database.\n"
                                    error_msg += f"Reason: Their ground truth chunks are not embedded in the vector database.\n\n"

                            chunk_coverage = validation_results.get('chunk_coverage', {})
                            if not chunk_coverage.get('valid'):
                                error_msg += "Vector database is incomplete. Please ensure ALL chunks are embedded before running evaluation.\n\n"
                                for collection, stats in chunk_coverage.get('coverage_per_collection', {}).items():
                                    coverage = stats.get('coverage_percent', 0)
                                    if coverage < 100:
                                        error_msg += f"  - {collection}: Only {coverage:.1f}% of chunks embedded ({stats.get('found_chunks')}/{stats.get('expected_chunks')})\n"

                            error_msg += "\nTo fix this issue:\n"
                            error_msg += "1. Re-run the workflow to embed ALL chunks from the document\n"
                            error_msg += "2. Ensure synthetic dataset is generated AFTER embeddings are complete\n"
                            error_msg += "3. Verify vector database contains embeddings for all chunks\n"
                            error_msg += "4. Run verify_vector_db_completeness.py to check status\n"

                            raise ValueError(error_msg)

                        logger.info("=" * 70)
                        logger.info("✅ VALIDATION PASSED - PROCEEDING WITH EVALUATION")
                        logger.info("=" * 70)

                    else:
                        logger.warning("Could not find chunks or synthetic dataset files for validation")
                        logger.warning("Proceeding without validation (not recommended)")

                except ImportError as e:
                    logger.warning(f"Pipeline validation module not available: {e}")
                    logger.warning("Proceeding without validation (not recommended)")
                except Exception as e:
                    logger.error(f"Error during validation: {e}")
                    logger.warning("Proceeding without validation (not recommended)")

            # Convert chunk IDs to chunk content in test queries
            logger.info(f"Converting chunk IDs to chunk content for {len(test_queries)} questions")
            test_queries = self._convert_chunk_ids_to_content(test_queries, workflow_id)

            # Use all available questions - no limiting
            logger.info(f"Using {len(test_queries)} questions from synthetic dataset for evaluation")

            # Validate inputs - use display names for validation
            embedding_model_names = [m['name'] for m in all_models]
            request = EvaluationRequest(
                workflow_id=workflow_id,
                chunking_methods=chunking_methods,
                embedding_models=embedding_model_names,
                test_queries=[TestQuery(**q) for q in test_queries]
            )

            # Calculate total combinations for progress tracking
            # Matches notebook: only 2 selective pairs get all features, rest get baseline only
            selective_pair_count = 0
            for cm in chunking_methods:
                for mi in all_models:
                    is_bge_s = ("BAAI/bge-large-en-v1.5" in mi['name'] and not mi['is_fine_tuned'] and cm == "semantic")
                    is_gte_r = ("Alibaba-NLP/gte-large-en-v1.5" in mi['name'] and mi['is_fine_tuned'] and cm == "recursive")
                    if is_bge_s or is_gte_r:
                        selective_pair_count += 1
            non_selective_count = len(chunking_methods) * len(all_models) - selective_pair_count
            total_combinations = selective_pair_count * len(self.config.feature_combinations) + non_selective_count * 1
            current_combination = 0

            logger.info(f"Starting evaluation with {total_combinations} total combinations")
            logger.info(f"Chunking methods: {chunking_methods}")
            logger.info(f"Models for evaluation: {len(all_models)} ({sum(1 for m in all_models if not m['is_fine_tuned'])} base + {sum(1 for m in all_models if m['is_fine_tuned'])} fine-tuned)")
            for model in all_models:
                logger.info(f"  - {model['display_name']} ({'fine-tuned' if model['is_fine_tuned'] else 'base'})")
            logger.info(f"Feature combinations: {self.config.feature_combinations}")
            
            # Store all evaluation results
            all_results = {
                "workflow_id": workflow_id,
                "evaluation_timestamp": time.time(),
                "config": self.config.model_dump(),
                "results": []
            }
            
            # Run evaluation for each combination
            for chunking_method in chunking_methods:
                for model_info in all_models:
                    # SELECTIVE EXECUTION LOGIC: Only test all feature combinations on specific model-chunk pairs
                    # Matches notebook exactly: BGE base + semantic, GTE fine-tuned + recursive
                    base_model_name = model_info['name']
                    model_is_fine_tuned = model_info['is_fine_tuned']
                    is_bge_semantic = ("BAAI/bge-large-en-v1.5" in base_model_name and not model_is_fine_tuned and chunking_method == "semantic")
                    is_gte_recursive = ("Alibaba-NLP/gte-large-en-v1.5" in base_model_name and model_is_fine_tuned and chunking_method == "recursive")
                    
                    # For selective pairs, test all feature combinations; for others, only baseline
                    if is_bge_semantic or is_gte_recursive:
                        features_to_test = self.config.feature_combinations
                        logger.info(f"✨ Testing ALL feature combinations for {base_model_name} + {chunking_method} (selective execution)")
                    else:
                        features_to_test = [[]]  # Only baseline (no features)
                        logger.info(f"⚡ Testing BASELINE ONLY for {base_model_name} + {chunking_method} (selective execution)")
                    
                    for feature_combo in features_to_test:
                        current_combination += 1

                        model_display_name = model_info['display_name']
                        model_name = model_info['name']
                        model_path = model_info['path']
                        is_fine_tuned = model_info['is_fine_tuned']

                        print(f"[TRACE] Starting combination {current_combination}/{total_combinations}: {chunking_method} + {model_display_name} + {feature_combo}")
                        logger.info(f"[TRACE] Starting combination {current_combination}/{total_combinations}: {chunking_method} + {model_display_name} + {feature_combo}")

                        if progress_callback:
                            # More granular progress tracking
                            base_progress = (current_combination - 1) / total_combinations * 90  # Reserve 10% for final steps
                            progress_callback(
                                f"Evaluating {chunking_method} + {model_display_name} + {feature_combo}",
                                base_progress
                            )

                        try:
                            # Get collection name for base model (fine-tuned models use the same collection)
                            # Fine-tuned models generate different query embeddings but search the same document embeddings
                            
                            # Ensure model_name and chunking_method are strings (defensive check)
                            if isinstance(model_name, list):
                                logger.warning(f"model_name is a list, taking first element: {model_name}")
                                model_name = model_name[0] if model_name else str(model_name)
                            if isinstance(chunking_method, list):
                                logger.warning(f"chunking_method is a list, taking first element: {chunking_method}")
                                chunking_method = chunking_method[0] if chunking_method else str(chunking_method)
                            
                            model_name = str(model_name)
                            chunking_method = str(chunking_method)
                            
                            collection_name = VectorDatabaseManager.GLOBAL_COLLECTIONS.get((model_name, chunking_method), f"{model_name.replace('/', '_').replace('-', '_')}_{chunking_method}")

                            try:
                                print(f"[TRACE] Looking for collection: {collection_name}")
                                collection = self.vector_db_manager.client.get_collection(name=collection_name)
                                logger.info(f"Found collection: {collection_name} for {model_display_name}")
                                print(f"[TRACE] Found collection: {collection_name}")
                            except Exception as e:
                                logger.warning(f"Collection {collection_name} not found for {model_display_name}, skipping evaluation")
                                print(f"[TRACE] Collection {collection_name} not found: {e}")
                                continue

                            # Run evaluation for this combination
                            print(f"[TRACE] Starting _evaluate_single_combination for {chunking_method} + {model_display_name} + {feature_combo}")
                            result = self._evaluate_single_combination(
                                workflow_id=workflow_id,
                                chunking_method=chunking_method,
                                embedding_model=model_name,
                                model_path=model_path,
                                model_display_name=model_display_name,
                                is_fine_tuned=is_fine_tuned,
                                feature_combo=feature_combo,
                                test_queries=test_queries
                            )
                            print(f"[TRACE] Completed _evaluate_single_combination")

                            all_results["results"].append(result)
                            logger.info(f"Completed evaluation for {chunking_method} + {model_display_name} + {feature_combo}")

                            # Update progress after each combination
                            if progress_callback:
                                progress = (current_combination / total_combinations) * 90
                                progress_callback(
                                    f"Completed {chunking_method} + {model_display_name} + {feature_combo}",
                                    progress
                                )

                        except Exception as e:
                            logger.error(f"Error evaluating {chunking_method} + {model_display_name} + {feature_combo}: {e}")
                            # Add empty result to continue with other combinations
                            all_results["results"].append({
                                "chunking_method": chunking_method,
                                "embedding_model": model_display_name,
                                "features": feature_combo,
                                "collection_name": collection_name if 'collection_name' in locals() else "unknown",
                                "metrics": {
                                    "hit_rate_5": 0.0,
                                    "answer_relevancy": 0.0,
                                    "faithfulness": 0.0,
                                    "average_score": 0.0
                                },
                                "error": str(e)
                            })
                            # Continue with other combinations
                            continue
            
            # ===== BASELINE EVALUATION WITHOUT RAG =====
            # Add baseline evaluation that doesn't require any specific embedding model or chunking method
            # This matches the notebook's baseline evaluation approach
            if progress_callback:
                progress_callback("Running baseline evaluation without RAG context...", 85)
            
            logger.info("🎯 Running baseline evaluation without RAG context (matching notebook approach)")
            try:
                baseline_result = self._evaluate_baseline_combination(
                    workflow_id=workflow_id,
                    test_queries=test_queries
                )
                all_results["results"].append(baseline_result)
                logger.info("✅ Completed baseline evaluation without RAG")
            except Exception as e:
                logger.error(f"❌ Error in baseline evaluation: {e}")
                # Add empty baseline result to ensure it appears in visualizations
                all_results["results"].append({
                    "chunking_method": "baseline",
                    "embedding_model": "baseline_baseline",
                    "features": ["baseline_no_rag"],
                    "collection_name": "baseline",
                    "metrics": {
                        "hit_rate_5": 0.0,
                        "answer_relevancy": 0.0,
                        "faithfulness": 0.0,
                        "average_score": 0.0
                    },
                    "error": str(e)
                })

            # Generate summary and visualizations
            if all_results["results"]:
                # Progress: 90% - Generating summary
                if progress_callback:
                    progress_callback("Generating evaluation summary", 90)
                
                summary = self._generate_evaluation_summary(all_results["results"])
                all_results["summary"] = summary
                
                # Progress: 95% - Creating visualizations
                if progress_callback:
                    progress_callback("Creating visualizations", 95)
                
                # Create visualizations with error handling
                if self.config.visualization_types:
                    try:
                        self._create_visualizations(all_results, workflow_id)
                    except Exception as e:
                        logger.error(f"Visualization creation failed (continuing anyway): {e}")
                        # Don't let visualization errors stop the evaluation
            
            # Progress: 98% - Saving results
            if progress_callback:
                progress_callback("Saving evaluation results", 98)
            
            # Save complete results
            self._save_evaluation_results(all_results, workflow_id)
            
            # Progress: 100% - Complete
            if progress_callback:
                progress_callback("Evaluation completed", 100)
            
            logger.info(f"Evaluation completed for workflow {workflow_id}")
            return all_results
            
        except Exception as e:
            logger.error(f"Error in evaluation workflow: {e}")
            raise EvaluationError(f"Evaluation workflow failed: {e}")
    
    def _evaluate_single_combination(self,
                                   workflow_id: str,
                                   chunking_method: str,
                                   embedding_model: str,
                                   model_path: str,
                                   model_display_name: str,
                                   is_fine_tuned: bool,
                                   feature_combo: List[str],
                                   test_queries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluate a single combination of chunking method, embedding model, and features

        NEW: Integrated with smart caching system to avoid redundant computations.
        Caches results at each stage: retrieval, generation, embedding metrics, LLM metrics.
        """

        print(f"[TRACE] _evaluate_single_combination called with {len(test_queries)} test queries")

        # Initialize cache manager (always enabled - transparent and safe)
        from .cache_manager import EvaluationCache
        from .cache_config import CacheConfiguration

        cache = EvaluationCache(workflow_id=workflow_id, enable_cache=True)

        # Generate combination key for caching
        combination_key = cache.get_combination_key(
            embedding_model=embedding_model,
            chunking_method=chunking_method,
            features=feature_combo
        )
        logger.info(f"Combination key: {combination_key}")

        # Get collection name for this combination using global collections
        # Fine-tuned models use the same collection as their base models
        from AutoRAG.vector_db_manager import VectorDatabaseManager
        
        # Ensure embedding_model and chunking_method are strings (defensive check)
        if isinstance(embedding_model, list):
            logger.warning(f"embedding_model is a list, taking first element: {embedding_model}")
            embedding_model = embedding_model[0] if embedding_model else str(embedding_model)
        if isinstance(chunking_method, list):
            logger.warning(f"chunking_method is a list, taking first element: {chunking_method}")
            chunking_method = chunking_method[0] if chunking_method else str(chunking_method)
        
        embedding_model = str(embedding_model)
        chunking_method = str(chunking_method)
        
        collection_name = VectorDatabaseManager.GLOBAL_COLLECTIONS.get((embedding_model, chunking_method), f"{embedding_model.replace('/', '_').replace('-', '_')}_{chunking_method}")

        print(f"[TRACE] Using collection_name: {collection_name} for {model_display_name}")

        # Initialize result structure
        result = {
            "chunking_method": chunking_method,
            "embedding_model": model_display_name,  # Use display name in results
            "base_model": embedding_model,  # Store base model reference
            "is_fine_tuned": is_fine_tuned,
            "features": feature_combo,
            "collection_name": collection_name,
            "combination_key": combination_key,  # NEW: Store for reference
            "metrics": {}
        }

        # Check if collection exists
        try:
            collection = self.vector_db_manager.client.get_collection(name=collection_name)
            logger.info(f"Found collection: {collection_name}")
        except Exception as e:
            logger.warning(f"Collection {collection_name} not found: {e}")
            # Return empty result for missing collections
            result["metrics"] = {
                "hit_rate_1": 0.0,
                "hit_rate_5": 0.0,
                "hit_rate_10": 0.0,
                "precision_10": 0.0,
                "map_10": 0.0,
                "answer_similarity": 0.0,
                "exact_match": 0.0,
                "answer_relevancy": 0.0,
                "faithfulness": 0.0,
                "average_score": 0.0
            }
            return result

        # ===== STAGE 1: Retrieval (with caching) =====
        retrieval_config = CacheConfiguration.get_retrieval_config(self.config.model_dump() if hasattr(self.config, 'model_dump') else {})
        retrieval_hash = cache.get_config_hash(retrieval_config)

        cached_retrieval = cache.get_cached_result('retrieval', combination_key, retrieval_hash)

        if cached_retrieval:
            logger.info(f"✅ Using cached retrieval for {combination_key}")
            query_results = cached_retrieval['query_results']
        else:
            logger.info(f"💾 Computing retrieval for {combination_key}")
            # Evaluate each test query (retrieval + generation + metrics)
            print(f"[TRACE] Starting evaluation of {len(test_queries)} queries")
            query_results = []
            for i, query_data in enumerate(test_queries):
                print(f"[TRACE] Processing query {i+1}/{len(test_queries)}: {query_data['question'][:50]}...")
                query_result = self._evaluate_single_query(
                    collection=collection,
                    query_data=query_data,
                    features=feature_combo,
                    model_path=model_path,
                    is_fine_tuned=is_fine_tuned,
                    chunking_method=chunking_method,
                    workflow_id=workflow_id
                )
                query_results.append(query_result)
                print(f"[TRACE] Completed query {i+1}/{len(test_queries)}")

                # CRITICAL: Force cleanup after each query to prevent semaphore leaks
                import gc
                gc.collect()  # Force garbage collection

                # Additional cleanup every 10 queries to prevent resource accumulation
                if (i + 1) % 10 == 0:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    logger.debug(f"Performed cleanup after query {i+1}")

            print(f"[TRACE] Completed all {len(test_queries)} queries")

            # Save to cache
            cache.save_result('retrieval', combination_key, {'query_results': query_results}, retrieval_hash)

        # Calculate aggregate metrics
        result["metrics"] = self._calculate_aggregate_metrics(query_results)
        result["query_results"] = query_results

        return result
    
    def _evaluate_baseline_combination(self,
                                     workflow_id: str,
                                     test_queries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluate baseline without any RAG context - matches notebook baseline evaluation
        
        This method generates answers using only the LLM without any retrieved context,
        exactly like the notebook's baseline evaluation approach.
        """
        
        logger.info(f"Starting baseline evaluation for {len(test_queries)} test queries")
        
        # Initialize result structure
        result = {
            "chunking_method": "baseline",
            "embedding_model": "baseline_baseline",  # Match notebook naming
            "base_model": "baseline",
            "is_fine_tuned": False,
            "features": ["baseline_no_rag"],
            "collection_name": "baseline",
            "metrics": {}
        }
        
        # Process each test query without any RAG context
        query_results = []
        for i, query_data in enumerate(test_queries):
            logger.debug(f"Processing baseline query {i+1}/{len(test_queries)}: {query_data['question'][:50]}...")
            
            query_result = self._evaluate_baseline_single_query(query_data)
            query_results.append(query_result)
            
            # Cleanup after each query
            import gc
            gc.collect()
        
        # Calculate aggregate metrics
        result["metrics"] = self._calculate_aggregate_metrics(query_results)
        result["query_results"] = query_results
        
        logger.info(f"Completed baseline evaluation - Average score: {result['metrics'].get('average_score', 0.0):.3f}")
        return result
    
    def _evaluate_baseline_single_query(self, query_data: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate a single query for baseline (no RAG context)"""
        
        query = query_data["question"]
        ground_truth = query_data["answer"]
        
        # Generate baseline answer without any context (pure LLM)
        try:
            generated_answer = self.metrics.generate_baseline_answer(query)
        except Exception as e:
            logger.error(f"Error in baseline answer generation: {e}")
            generated_answer = "No Answer"
        
        # Clean generated answer
        generated_answer = clean_llm_response(generated_answer)
        
        # Initialize metrics for baseline evaluation
        metrics = {
            "query": query,
            "ground_truth": ground_truth,
            "generated_answer": generated_answer,
        }
        
        # For baseline evaluation, we can't calculate retrieval metrics (no retrieval)
        # But we can calculate answer-based metrics
        
        # Calculate answer relevancy using LLM evaluation
        try:
            relevancy_result = self.metrics.evaluate_answer_relevancy(
                query=query,
                ground_truth=ground_truth,
                generated_answer=generated_answer
            )
            metrics["answer_relevancy"] = relevancy_result.get("answer_relevancy_score", 0) / 10.0
        except Exception as e:
            logger.error(f"Error calculating answer relevancy: {e}")
            metrics["answer_relevancy"] = 0.0
        
        # Calculate faithfulness (for baseline, this will typically be low since no context)
        try:
            faithfulness_result = self.metrics.evaluate_faithfulness(
                query=query,
                generated_answer=generated_answer,
                retrieved_contexts=[]  # No contexts for baseline
            )
            metrics["faithfulness"] = faithfulness_result.get("faithfulness_score", 0) / 10.0
        except Exception as e:
            logger.error(f"Error calculating faithfulness: {e}")
            metrics["faithfulness"] = 0.0
        
        # Baseline evaluation doesn't have retrieval metrics - set all to 0.0
        # IR metrics (matching the complete set expected by _calculate_aggregate_metrics)
        metrics["accuracy@1"] = 0.0
        metrics["accuracy@3"] = 0.0
        metrics["accuracy@5"] = 0.0
        metrics["accuracy@10"] = 0.0
        metrics["precision@1"] = 0.0
        metrics["precision@3"] = 0.0
        metrics["precision@5"] = 0.0
        metrics["precision@10"] = 0.0
        metrics["recall@1"] = 0.0
        metrics["recall@3"] = 0.0
        metrics["recall@5"] = 0.0
        metrics["recall@10"] = 0.0
        metrics["ndcg@10"] = 0.0
        metrics["mrr@10"] = 0.0
        metrics["map@100"] = 0.0
        
        # Legacy aliases
        metrics["hit_rate_1"] = 0.0
        metrics["hit_rate_5"] = 0.0  # No retrieval = no hits
        metrics["hit_rate_10"] = 0.0
        metrics["precision_10"] = 0.0
        metrics["map_10"] = 0.0
        
        # Calculate answer similarity and exact match using embeddings if available
        try:
            # Use a default embedding model for similarity calculation
            if hasattr(self, '_embedding_models') and self._embedding_models:
                first_model = next(iter(self._embedding_models.values()))
                similarity, exact_match = self.metrics.evaluate_answer_similarity(
                    query=query,
                    ground_truth=ground_truth,
                    generated_answer=generated_answer,
                    model=first_model
                )
                metrics["answer_similarity"] = similarity
                metrics["exact_match"] = exact_match
            else:
                # No embedding model available - cannot calculate answer similarity
                logger.warning(f"Embedding model unavailable, cannot calculate answer_similarity for query: {query[:50]}...")
                metrics["answer_similarity"] = None
                # Still calculate exact match without embeddings
                exact_match = self.metrics.evaluate_exact_match_enhanced(
                    ground_truth=ground_truth,
                    generated_answer=generated_answer
                )
                metrics["exact_match"] = exact_match
        except Exception as e:
            logger.error(f"Error calculating answer similarity/exact match: {e}")
            # Set to None to indicate calculation failure instead of silent 0.0
            metrics["answer_similarity"] = None
            metrics["exact_match"] = None
        
        # Calculate average score (only using available metrics for baseline)
        available_scores = [
            metrics["answer_relevancy"],
            metrics["faithfulness"]
        ]
        available_scores = [s for s in available_scores if s > 0]
        metrics["average_score"] = sum(available_scores) / len(available_scores) if available_scores else 0.0
        
        # Return in the expected structure for _calculate_aggregate_metrics
        return {
            "metrics": metrics
        }
    
    def _evaluate_single_query(self,
                              collection,
                              query_data: Dict[str, Any],
                              features: List[str],
                              model_path: str,
                              is_fine_tuned: bool,
                              chunking_method: str = 'semantic',
                              workflow_id: Optional[str] = None) -> Dict[str, Any]:
        """Evaluate a single query with the given features"""

        query = query_data["question"]
        ground_truth = query_data["answer"]
        ground_truth_context_ids = query_data.get("context", [])

        print(f"[TRACE] Starting single query evaluation for: {query[:50]}...")
        logger.info(f"Evaluating query: {query[:100]}...")
        logger.debug(f"  Ground truth: {ground_truth[:100]}...")
        logger.debug(f"  Expected context IDs: {ground_truth_context_ids}")

        # Check if this is baseline evaluation without RAG
        if "baseline_no_rag" in features:
            print(f"[TRACE] Baseline evaluation - skipping retrieval...")
            logger.info(f"Baseline evaluation without RAG context for query: {query[:100]}...")
            retrieved_contexts = []  # No context retrieval for baseline
        else:
            # Normal RAG pipeline - retrieve context
            print(f"[TRACE] Retrieving context...")
            retrieved_contexts = self._retrieve_context(collection, query, features, model_path, is_fine_tuned)
            print(f"[TRACE] Retrieved {len(retrieved_contexts)} contexts")
            logger.info(f"Retrieved {len(retrieved_contexts)} contexts for query")
            if retrieved_contexts:
                logger.debug(f"  First retrieved context preview: {retrieved_contexts[0][:150]}...")

            # Clean contexts to remove table markers and markdown artifacts
            # This improves evaluation quality by removing noise
            if retrieved_contexts:
                logger.debug(f"Original first context: {retrieved_contexts[0][:200]}...")
                retrieved_contexts = clean_contexts_list(retrieved_contexts)
                logger.debug(f"Cleaned first context: {retrieved_contexts[0][:200]}...")
                logger.info(f"Cleaned {len(retrieved_contexts)} contexts (removed table markers)")
        
        # Generate answer
        print(f"[TRACE] Generating answer...")
        generated_answer = self._generate_answer(query, retrieved_contexts, features, model_path)
        print(f"[TRACE] Generated answer: {generated_answer[:50]}...")
        logger.info(f"Generated answer: {generated_answer[:100]}...")

        # Clean generated answer to remove any markdown artifacts
        # This ensures fair comparison with ground truth answers
        original_answer = generated_answer
        generated_answer = clean_llm_response(generated_answer)
        if original_answer != generated_answer:
            logger.debug(f"Cleaned LLM response (removed markdown artifacts)")

        # Calculate metrics
        print(f"[TRACE] Calculating metrics...")
        metrics = {}

        # Get embedding model for similarity-based metrics
        embedding_model = self._embedding_models.get(model_path)

        # ===== NEW: Embedding-based Precision Metrics =====
        # Calculate embedding-based precision if ground truth contexts are available
        # 
        # Precision calculation requires:
        # 1. ground_truth_context_ids: List of chunk IDs or content strings (from query_data['context'])
        # 2. retrieved_contexts: List of retrieved context strings (from vector DB query)
        # 3. embedding_model: Loaded SentenceTransformer model for similarity calculation
        #
        # Failure cases:
        # - No ground truth contexts: Empty context field, conversion failed, or missing chunks
        # - No retrieved contexts: baseline_no_rag feature, retrieval failed, or empty results
        # - No embedding model: Model not loaded, model loading failed, or memory issues
        # - Conversion issues: Chunk IDs not converted to content, wrong chunking method used
        precision_scores = []
        if ground_truth_context_ids and isinstance(ground_truth_context_ids, list):
            print(f"[TRACE] Calculating embedding-based precision...")
            logger.debug(f"🔍 Precision Calculation - Input Diagnostics:")
            logger.debug(f"   Ground truth context IDs: {ground_truth_context_ids}")
            logger.debug(f"   Ground truth context IDs type: {type(ground_truth_context_ids).__name__}")
            logger.debug(f"   Ground truth context IDs length: {len(ground_truth_context_ids)}")
            logger.debug(f"   Retrieved contexts count: {len(retrieved_contexts)}")
            logger.debug(f"   Embedding model available: {embedding_model is not None}")
            
            try:
                # Ground truth contexts were converted from IDs to content in _convert_chunk_ids_to_content
                # They're stored in the context field as strings (content), but may still be integers if conversion failed
                # Validate and convert if needed
                ground_truth_contexts = []
                
                if ground_truth_context_ids and len(ground_truth_context_ids) > 0:
                    # Analyze types of items in ground truth context IDs
                    item_types = [type(item).__name__ for item in ground_truth_context_ids]
                    type_counts = {}
                    for item_type in item_types:
                        type_counts[item_type] = type_counts.get(item_type, 0) + 1
                    logger.debug(f"   Ground truth item types: {type_counts}")
                    
                    # Check if items are strings (already converted) or integers (need conversion)
                    if all(isinstance(item, str) and item.strip() for item in ground_truth_context_ids):
                        # All items are non-empty strings - use directly
                        ground_truth_contexts = [ctx.strip() for ctx in ground_truth_context_ids if ctx and ctx.strip()]
                        logger.debug(f"✅ Using pre-converted ground truth contexts ({len(ground_truth_contexts)} items)")
                        logger.debug(f"   All items are strings - conversion was successful in _convert_chunk_ids_to_content")
                    elif all(isinstance(item, int) for item in ground_truth_context_ids):
                        # All items are integers - need to convert chunk IDs to content
                        logger.warning(f"⚠️  Ground truth contexts are still chunk IDs (integers) - conversion failed earlier!")
                        logger.warning(f"   This indicates _convert_chunk_ids_to_content did not convert these chunk IDs")
                        logger.warning(f"   Attempting emergency conversion now...")
                        if not workflow_id:
                            logger.error(f"❌ Cannot convert chunk IDs to content - workflow_id not provided to _evaluate_single_query")
                            logger.error(f"   This indicates a bug in the calling code - workflow_id should always be passed")
                        else:
                            chunk_mapping = self._load_chunks_for_workflow(workflow_id, chunking_method)
                            if chunk_mapping:
                                logger.info(f"✅ Loaded chunk mapping with {len(chunk_mapping)} chunks for emergency conversion")
                                converted_count = 0
                                for chunk_id in ground_truth_context_ids:
                                    chunk_content = chunk_mapping.get(chunk_id, '')
                                    if chunk_content:
                                        ground_truth_contexts.append(chunk_content)
                                        converted_count += 1
                                    else:
                                        logger.warning(f"  ❌ Chunk ID {chunk_id} not found in chunk mapping for precision evaluation")
                                        # Try string conversion
                                        str_key = str(chunk_id)
                                        chunk_content = chunk_mapping.get(str_key, '')
                                        if chunk_content:
                                            ground_truth_contexts.append(chunk_content)
                                            converted_count += 1
                                            logger.debug(f"  ✓ Found chunk ID {chunk_id} after converting to string '{str_key}'")
                                logger.info(f"✅ Emergency conversion: {converted_count}/{len(ground_truth_context_ids)} chunk IDs converted")
                            else:
                                logger.error(f"❌ Cannot convert chunk IDs to content - chunk mapping not available for workflow {workflow_id}")
                    else:
                        # Mixed types or other issue
                        logger.warning(f"⚠️  Ground truth contexts have mixed or invalid types: {type_counts}")
                        logger.warning(f"   This may indicate partial conversion failure")
                        # Try to extract strings
                        ground_truth_contexts = [str(ctx).strip() for ctx in ground_truth_context_ids if ctx and str(ctx).strip()]
                        logger.debug(f"   Extracted {len(ground_truth_contexts)} string contexts from mixed types")
                else:
                    logger.debug(f"   Ground truth context IDs is empty or invalid: {ground_truth_context_ids}")
                    logger.warning(f"⚠️  No ground truth contexts available for precision calculation!")
                
                # DIAGNOSTIC: Log if we're about to calculate precision on potentially identical data
                if len(ground_truth_contexts) == len(retrieved_contexts[:10]):
                    logger.debug(f"⚠️ UNUSUAL: Ground truth count ({len(ground_truth_contexts)}) equals retrieved count ({len(retrieved_contexts[:10])})")
                    if logger.isEnabledFor(logging.WARNING):
                        logger.warning("   This could indicate data leakage - checking for identical chunks...")
                
                # Enhanced logging for debugging zero precision scores
                logger.debug(f"Ground truth contexts ({len(ground_truth_contexts)} items):")
                if logger.isEnabledFor(logging.DEBUG):
                    for i, ctx in enumerate(ground_truth_contexts[:3]):  # Show first 3
                        logger.debug(f"  GT {i+1}: {ctx[:100]}..." if len(ctx) > 100 else f"  GT {i+1}: {ctx}")
                
                logger.debug(f"Retrieved contexts ({len(retrieved_contexts[:10])} items):")
                if logger.isEnabledFor(logging.DEBUG):
                    for i, ctx in enumerate(retrieved_contexts[:3]):  # Show first 3
                        logger.debug(f"  Retrieved {i+1}: {ctx[:100]}..." if len(ctx) > 100 else f"  Retrieved {i+1}: {ctx}")

                if ground_truth_contexts and embedding_model and retrieved_contexts:
                    precision_scores = self.metrics.evaluate_precision_embedding(
                        query=query,
                        retrieved_contexts=retrieved_contexts[:10],  # Top 10 for precision@10
                        ground_truth_contexts=ground_truth_contexts,
                        model=embedding_model,
                        similarity_threshold=0.75
                    )
                    logger.info(f"Calculated precision scores: {precision_scores}")
                    
                    # Alert on zero precision scores
                    if all(score == 0 for score in precision_scores):
                        logger.warning(f"🚨 ALL ZERO PRECISION SCORES for query: {query[:80]}...")
                        logger.warning(f"   This indicates no retrieved contexts matched ground truth above threshold 0.75")
                        logger.warning(f"   Ground truth count: {len(ground_truth_contexts)}, Retrieved count: {len(retrieved_contexts[:10])}")
                        
                        # Log diagnostic information
                        if ground_truth_contexts and logger.isEnabledFor(logging.WARNING):
                            logger.warning("   Ground truth contexts:")
                            for i, gt_ctx in enumerate(ground_truth_contexts[:2]):  # Show first 2
                                logger.warning(f"     GT {i+1}: {gt_ctx[:150]}..." if len(gt_ctx) > 150 else f"     GT {i+1}: {gt_ctx}")
                            
                            logger.warning("   Retrieved contexts:")
                            for i, ret_ctx in enumerate(retrieved_contexts[:3]):  # Show first 3
                                logger.warning(f"     Ret {i+1}: {ret_ctx[:150]}..." if len(ret_ctx) > 150 else f"     Ret {i+1}: {ret_ctx}")
                        
                        # Try lower threshold for diagnostic purposes
                        diagnostic_precision = self.metrics.evaluate_precision_embedding(
                            query=query,
                            retrieved_contexts=retrieved_contexts[:10],
                            ground_truth_contexts=ground_truth_contexts,
                            model=embedding_model,
                            similarity_threshold=0.5  # Lower threshold
                        )
                        logger.warning(f"   Precision with 0.5 threshold: {diagnostic_precision}")
                    
                    # DIAGNOSTIC: Alert on all perfect scores (potential data leakage or suspicious accuracy)
                    elif all(score == 1 for score in precision_scores):
                        logger.warning(f"🔍 ALL PERFECT PRECISION SCORES (1.0) for query: {query[:80]}...")
                        logger.warning(f"   This is suspicious and worth investigating")
                        logger.warning(f"   Ground truth count: {len(ground_truth_contexts)}, Retrieved count: {len(retrieved_contexts[:10])}")
                        
                        # Check if this happens frequently - first query only
                        if not hasattr(self, '_first_all_ones_logged'):
                            self._first_all_ones_logged = True
                            logger.warning("   This is the FIRST query with all 1s - Detailed diagnostics logged above by evaluate_precision_embedding()")
                elif not retrieved_contexts:
                    logger.warning("No retrieved contexts available - skipping precision evaluation (likely baseline_no_rag scenario)")
                    logger.debug(f"   Query: {query[:80]}...")
                    logger.debug(f"   Features: {features}")
                    precision_scores = []
                else:
                    # Detailed diagnostics for why precision cannot be calculated
                    logger.warning(f"Cannot calculate embedding precision for query: {query[:80]}...")
                    logger.warning(f"   Reasons:")
                    
                    if not ground_truth_contexts:
                        logger.warning(f"   ❌ Ground truth contexts: EMPTY")
                        logger.warning(f"      - Original context IDs: {ground_truth_context_ids}")
                        logger.warning(f"      - Context IDs type: {type(ground_truth_context_ids).__name__}")
                        if ground_truth_context_ids:
                            logger.warning(f"      - First item type: {type(ground_truth_context_ids[0]).__name__}")
                            logger.warning(f"      - First item value: {ground_truth_context_ids[0]}")
                        else:
                            logger.warning(f"      - Context IDs list is empty")
                    else:
                        logger.warning(f"   ✓ Ground truth contexts: {len(ground_truth_contexts)} items")
                    
                    if not embedding_model:
                        logger.warning(f"   ❌ Embedding model: NOT LOADED")
                        logger.warning(f"      - Model path: {model_path}")
                        logger.warning(f"      - Available models: {list(self._embedding_models.keys())}")
                    else:
                        logger.warning(f"   ✓ Embedding model: LOADED")
                    
                    if not retrieved_contexts:
                        logger.warning(f"   ❌ Retrieved contexts: EMPTY (likely baseline_no_rag)")
                    else:
                        logger.warning(f"   ✓ Retrieved contexts: {len(retrieved_contexts)} items")
                    
                    precision_scores = []
                        
            except Exception as e:
                logger.error(f"Error calculating embedding-based precision: {e}")
                logger.error(f"   Query: {query[:100]}...")
                logger.error(f"   GT contexts count: {len(ground_truth_context_ids) if ground_truth_context_ids else 0}")
                logger.error(f"   Retrieved contexts count: {len(retrieved_contexts)}")
                import traceback
                logger.debug(f"   Full traceback: {traceback.format_exc()}")
                precision_scores = []

        # ===== NEW: Calculate ALL Jupyter Notebook IR Metrics =====
        if precision_scores:
            # Calculate comprehensive IR metrics from notebook
            ir_metrics = self.metrics.calculate_all_ir_metrics(precision_scores)
            metrics.update(ir_metrics)

            print(f"[TRACE] IR Metrics calculated:")
            print(f"  - NDCG@10: {metrics['ndcg@10']:.4f} (primary notebook metric)")
            print(f"  - MRR@10: {metrics['mrr@10']:.4f}")
            print(f"  - MAP@100: {metrics['map@100']:.4f}")
            print(f"  - Accuracy@1/3/5/10: {metrics['accuracy@1']:.2f}/{metrics['accuracy@3']:.2f}/{metrics['accuracy@5']:.2f}/{metrics['accuracy@10']:.2f}")

            logger.info(f"Calculated all notebook IR metrics - NDCG@10: {metrics['ndcg@10']:.4f}")

            # Also keep existing metrics for backward compatibility
            metrics["precision_10"] = metrics["precision@10"]  # Alias
            metrics["hit_rate_1"] = metrics["accuracy@1"]  # Alias
            metrics["hit_rate_5"] = metrics["accuracy@5"]  # Alias
            metrics["hit_rate_10"] = metrics["accuracy@10"]  # Alias
            metrics["map_10"] = self.metrics.calculate_map_enhanced(precision_scores[:10])

        else:
            # No precision scores available - cannot calculate IR metrics
            logger.error("No precision scores available - cannot calculate IR metrics (accuracy, precision, recall, ndcg, mrr, map)")
            # Set all IR metrics to 0.0 (not None) to avoid calculation errors
            # Using 0.0 instead of None prevents errors when these values are used in calculations
            metrics.update({
                "accuracy@1": 0.0, "accuracy@3": 0.0, "accuracy@5": 0.0, "accuracy@10": 0.0,
                "precision@1": 0.0, "precision@3": 0.0, "precision@5": 0.0, "precision@10": 0.0,
                "recall@1": 0.0, "recall@3": 0.0, "recall@5": 0.0, "recall@10": 0.0,
                "ndcg@10": 0.0,
                "mrr@10": 0.0,
                "map@100": 0.0,
                # Legacy metrics
                "precision_10": 0.0,
                "hit_rate_1": 0.0,
                "hit_rate_5": 0.0,  # Set to 0.0, not None, to avoid calculation errors
                "hit_rate_10": 0.0,
                "map_10": 0.0
            })
            logger.warning("IR metrics set to 0.0 due to missing precision scores")

        # ===== NEW: Answer Similarity and Exact Match =====
        if embedding_model:
            print(f"[TRACE] Calculating answer similarity and exact match...")
            try:
                answer_similarity, exact_match = self.metrics.evaluate_answer_similarity(
                    query=query,
                    ground_truth=ground_truth,
                    generated_answer=generated_answer,
                    model=embedding_model
                )
                metrics["answer_similarity"] = answer_similarity
                metrics["exact_match"] = exact_match
                print(f"[TRACE] Answer similarity: {answer_similarity}, Exact match: {exact_match}")
                logger.info(f"Answer similarity: {answer_similarity}, Exact match: {exact_match}")
            except Exception as e:
                logger.error(f"Error calculating answer similarity/exact match: {e}")
                metrics["answer_similarity"] = 0.0
                metrics["exact_match"] = 0.0
        else:
            metrics["answer_similarity"] = 0.0
            metrics["exact_match"] = 0.0
            logger.warning("Answer similarity/exact match: 0.0 (no embedding model available)")

        # ===== Existing: LLM-based evaluation metrics =====
        # Answer relevancy - LLM evaluation
        print(f"[TRACE] Calculating answer relevancy (LLM)...")
        answer_relevancy = self._calculate_llm_relevancy(query, ground_truth, generated_answer)
        metrics["answer_relevancy"] = answer_relevancy
        print(f"[TRACE] Answer relevancy: {answer_relevancy}")
        logger.info(f"Answer relevancy: {answer_relevancy}")
        
        # DIAGNOSTIC: Validate relevancy score range
        if answer_relevancy < 0 or answer_relevancy > 10:
            logger.warning(f"⚠️ INVALID RELEVANCY SCORE: {answer_relevancy} (should be 0-10)")
        elif answer_relevancy == 0 and generated_answer and generated_answer.lower() != "no answer":
            logger.debug(f"🔍 ZERO RELEVANCY: Query generated answer but got 0 relevancy")

        # Faithfulness - LLM evaluation
        # Notebook: limit = 10 if chunk == 'propositional', else limit = 5
        # This matches notebook behavior exactly
        print(f"[TRACE] Calculating faithfulness (LLM)...")
        faithfulness_limit = 10 if chunking_method == 'propositional' else 5
        faithfulness_contexts = retrieved_contexts[:faithfulness_limit] if retrieved_contexts else []
        logger.debug(f"Faithfulness evaluation: using {len(faithfulness_contexts)} contexts (limit={faithfulness_limit} for chunking_method={chunking_method})")
        faithfulness = self._calculate_llm_faithfulness(query, faithfulness_contexts, generated_answer)
        metrics["faithfulness"] = faithfulness
        print(f"[TRACE] Faithfulness: {faithfulness}")
        logger.info(f"Faithfulness: {faithfulness}")
        
        # DIAGNOSTIC: Validate faithfulness score range
        if faithfulness < 0 or faithfulness > 10:
            logger.warning(f"⚠️ INVALID FAITHFULNESS SCORE: {faithfulness} (should be 0-10)")

        # Average score (normalize answer_relevancy and faithfulness to 0-1 for per-query average)
        # hit_rate_5 is already 0-1, answer_relevancy and faithfulness are 1-10
        # Ensure all values are floats (handle None cases)
        hit_rate_5 = metrics.get("hit_rate_5", 0.0) or 0.0  # Convert None to 0.0
        normalized_relevancy = (metrics.get("answer_relevancy", 0.0) or 0.0) / 10.0
        normalized_faithfulness = (metrics.get("faithfulness", 0.0) or 0.0) / 10.0
        metrics["average_score"] = (hit_rate_5 + normalized_relevancy + normalized_faithfulness) / 3.0
        print(f"[TRACE] Average score: {metrics['average_score']}")
        logger.info(f"Average score: {metrics['average_score']}")
        
        # DIAGNOSTIC: Validate normalization result
        if metrics["average_score"] < 0 or metrics["average_score"] > 1:
            logger.warning(f"⚠️ INVALID AVERAGE SCORE: {metrics['average_score']} (should be 0-1)")
        elif metrics["average_score"] > 0.95:
            logger.debug(f"🔍 EXTREMELY HIGH AVERAGE: {metrics['average_score']:.3f}")
        print(f"[TRACE] Completed single query evaluation")
        
        return {
            "query": query,
            "ground_truth": ground_truth,
            "generated_answer": generated_answer,
            "retrieved_contexts": retrieved_contexts,
            "metrics": metrics
        }
    
    def _calculate_llm_relevancy(self, query: str, ground_truth: str, generated_answer: str) -> float:
        """Calculate answer relevancy using LLM evaluation with robust error handling

        Returns raw score (1-10 scale) - normalization to 0-1 happens at aggregation step.
        This matches the notebook implementation: sum raw scores, average, then normalize.
        Returns 0.0 for "No Answer" cases.
        """
        if not generated_answer or generated_answer.lower() == "no answer":
            logger.debug(f"Answer relevancy: 0.0 (No Answer generated) for query: {query[:50]}...")
            return 0.0
        
        try:
            from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
            import threading
            
            def llm_relevancy_call():
                from .prompts import ANSWER_RELEVANCY_PROMPT_EN as ANSWER_RELEVANCY_PROMPT
                from AutoRAG.core.prompt_manager import apply_few_shot, normalize_few_shot_examples_for_prompt
                from AutoRAG.evaluation.few_shot_registry import EVAL_BUILTIN_FEWSHOT
                cfg = (self.prompt_customizations or {}).get("evaluation_prompts", {}).get("answer_relevancy", {}) or {}
                mode = str(cfg.get("mode", "append")).lower()
                user_examples = cfg.get("examples", []) or []
                builtin = EVAL_BUILTIN_FEWSHOT.get("answer_relevancy", []) or []
                examples = normalize_few_shot_examples_for_prompt("answer_relevancy", user_examples)
                prompt = apply_few_shot(ANSWER_RELEVANCY_PROMPT, examples)
                _fewshot_debug_dump(
                    "answer_relevancy",
                    prompt,
                    {"query": query, "llm_truth": ground_truth, "llm_answer": generated_answer},
                    mode,
                    len(builtin),
                    len(user_examples),
                )
                return self._query_llm(
                    prompt,
                    {
                        "query": query,
                        "llm_truth": ground_truth,
                        "llm_answer": generated_answer
                    },
                    use_evaluation_model=True
                )
            
            # Use ThreadPoolExecutor with timeout instead of signal
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(llm_relevancy_call)
                try:
                    result = future.result(timeout=120)  # 120 second timeout
                except FuturesTimeoutError:
                    raise TimeoutError("LLM relevancy evaluation timed out")
            
            # Extract score from LLM response
            # Return raw score (1-10) - normalization happens at aggregation step
            if "answer_relevancy_score" in result:
                score = result["answer_relevancy_score"]
                if isinstance(score, (int, float)) and 1 <= score <= 10:
                    return float(score)  # Return raw score (1-10)
                else:
                    raise ValueError(f"Invalid score value in relevancy evaluation: {score}. Expected integer or float between 1-10.")

            # If score not found in expected format, raise exception
            raise ValueError(f"LLM relevancy evaluation failed to return proper score. Expected 'answer_relevancy_score' key with value 1-10. Got: {result}")
                
        except TimeoutError:
            logger.error("LLM relevancy evaluation timed out")
            raise RuntimeError("LLM relevancy evaluation timed out after 30 seconds")
        except Exception as e:
            logger.error(f"Error in LLM relevancy evaluation: {e}")
            raise RuntimeError(f"LLM relevancy evaluation failed: {e}") from e
    
    def _calculate_llm_faithfulness(self, query: str, contexts: List[str], generated_answer: str) -> float:
        """Calculate faithfulness using LLM evaluation with robust error handling

        Returns raw score (1-10 scale) - normalization to 0-1 happens at aggregation step.
        This matches the notebook implementation: sum raw scores, average, then normalize.
        Returns 0.0 for "No Answer" cases.
        """
        if not generated_answer or generated_answer.lower() == "no answer":
            if contexts:
                logger.debug(f"Faithfulness: 0.0 (No Answer despite {len(contexts)} contexts) for query: {query[:50]}...")
            else:
                logger.debug(f"Faithfulness: 0.0 (No Answer, no contexts) for query: {query[:50]}...")
            return 0.0

        if not contexts:
            logger.warning(f"Faithfulness: 0.0 (Answer '{generated_answer[:50]}...' generated without contexts!)")
            return 0.0
        
        try:
            from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
            
            def llm_faithfulness_call():
                from .prompts import FAITHFULNESS_PROMPT_EN as FAITHFULNESS_PROMPT
                from AutoRAG.core.prompt_manager import apply_few_shot, normalize_few_shot_examples_for_prompt
                from AutoRAG.evaluation.few_shot_registry import EVAL_BUILTIN_FEWSHOT
                cfg = (self.prompt_customizations or {}).get("evaluation_prompts", {}).get("faithfulness", {}) or {}
                mode = str(cfg.get("mode", "append")).lower()
                user_examples = cfg.get("examples", []) or []
                builtin = EVAL_BUILTIN_FEWSHOT.get("faithfulness", []) or []
                examples = normalize_few_shot_examples_for_prompt("faithfulness", user_examples)
                prompt = apply_few_shot(FAITHFULNESS_PROMPT, examples)
                _fewshot_debug_dump(
                    "faithfulness",
                    prompt,
                    {"query": query, "retrieved_context": contexts, "llm_answer": generated_answer},
                    mode,
                    len(builtin),
                    len(user_examples),
                )
                return self._query_llm(
                    prompt,
                    {
                        "query": query,
                        "retrieved_context": contexts,
                        "llm_answer": generated_answer
                    },
                    use_evaluation_model=True
                )
            
            # Use ThreadPoolExecutor with timeout instead of signal
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(llm_faithfulness_call)
                try:
                    result = future.result(timeout=120)  # 120 second timeout
                except FuturesTimeoutError:
                    raise TimeoutError("LLM faithfulness evaluation timed out")
            
            # Extract score from LLM response
            # Return raw score (1-10) - normalization happens at aggregation step
            if "faithfulness_score" in result:
                score = result["faithfulness_score"]
                if isinstance(score, (int, float)) and 1 <= score <= 10:
                    return float(score)  # Return raw score (1-10)
                else:
                    raise ValueError(f"Invalid score value in faithfulness evaluation: {score}. Expected integer or float between 1-10.")

            # If score not found in expected format, raise exception
            raise ValueError(f"LLM faithfulness evaluation failed to return proper score. Expected 'faithfulness_score' key with value 1-10. Got: {result}")

        except TimeoutError:
            logger.error("LLM faithfulness evaluation timed out")
            raise RuntimeError("LLM faithfulness evaluation timed out after 30 seconds")
        except Exception as e:
            logger.error(f"Error in LLM faithfulness evaluation: {e}")
            raise RuntimeError(f"LLM faithfulness evaluation failed: {e}") from e

    def _get_reranker_model_for_embedding(self, model_path: str) -> str:
        """
        Determine which reranker model to use based on embedding model.

        Semantic consistency: GTE reranker for GTE embeddings, BGE reranker for BGE embeddings.
        This ensures the reranker and embedding model are semantically aligned.

        Args:
            model_path: Path or name of the embedding model

        Returns:
            Name of the appropriate reranker model
        """
        model_lower = model_path.lower()

        if 'gte' in model_lower or 'alibaba' in model_lower:
            reranker = "Alibaba-NLP/gte-multilingual-reranker-base"
            logger.debug(f"Selected GTE reranker for embedding model: {model_path}")
            return reranker
        elif 'bge' in model_lower or 'baai' in model_lower:
            reranker = "BAAI/bge-reranker-large"
            logger.debug(f"Selected BGE reranker for embedding model: {model_path}")
            return reranker
        else:
            # Default to GTE reranker for other models (like PubMedBERT)
            reranker = "Alibaba-NLP/gte-multilingual-reranker-base"
            logger.warning(f"No specific reranker for {model_path}, using default GTE reranker")
            return reranker

    def _retrieve_context(self, collection, query: str, features: List[str], model_path: str, is_fine_tuned: bool) -> List[str]:
        """Retrieve context using the specified features"""
        # Cache embedding models to avoid repeated loading
        if not hasattr(self, '_embedding_models'):
            self._embedding_models = {}

        # Use model_path as the cache key (it's either a HuggingFace name or local path)
        if model_path not in self._embedding_models:
            try:
                import gc
                import torch

                logger.info(f"Loading embedding model from: {model_path} ({'fine-tuned' if is_fine_tuned else 'base'})")

                # Set environment variable to prevent tokenizer warnings
                import os
                os.environ['TOKENIZERS_PARALLELISM'] = 'false'

                # Use AutoModel-based evaluator instead of SentenceTransformer
                # This avoids multiprocessing issues and gives us better control
                try:
                    from .automodel_evaluator import AutoModelEvaluator

                    # Determine device based on model (same logic as fine-tuning)
                    device = self._get_device_for_model(model_path)
                    
                    # Create evaluator and load the model immediately
                    evaluator = AutoModelEvaluator(device=device)

                    # Load the specific model for this model_path
                    evaluator.load_model_and_tokenizer(model_path)

                    self._embedding_models[model_path] = evaluator
                    logger.info(f"Successfully loaded AutoModel-based evaluator for {model_path} on {device}")

                except ImportError:
                    # AutoModel evaluator not available - raise exception instead of falling back
                    raise ImportError(f"AutoModelEvaluator not available. Cannot load embedding model {model_path} without AutoModel evaluator.")

                # Force garbage collection to clean up any leaked resources
                gc.collect()
                
                # Track last device used
                self._last_eval_device = device

            except Exception as e:
                logger.error(f"Error loading model from {model_path}: {e}", exc_info=True)
                # Raise the original exception instead of trying fallback model
                raise RuntimeError(f"Failed to load embedding model {model_path}: {e}") from e

        embedding_model = self._embedding_models[model_path]
        
        # Apply query enhancement features
        # Start with systematic query enhancement for problematic queries
        enhanced_queries = self._enhance_query_for_retrieval(query)
        
        if "q_expansion" in features:
            try:
                expanded_queries = self.metrics.expand_query(query)
                if expanded_queries:
                    enhanced_queries.extend(expanded_queries)
            except Exception as e:
                logger.warning(f"Query expansion failed: {e}")
        
        if "q_hyde" in features:
            try:
                hyde_answer = self.metrics.generate_hyde_answer(query)
                if hyde_answer:
                    enhanced_queries.append(hyde_answer)
            except Exception as e:
                logger.warning(f"HyDE expansion failed: {e}")
        
        # Retrieve contexts for all enhanced queries
        # UPDATED: Retrieve more contexts if reranking is enabled (30 for reranking, as per notebook pattern)
        if "reranker" in features and self.reranker_manager:
            retrieval_depth = 30  # Retrieve 30 chunks for reranking to filter down to top 10
            logger.debug(f"Reranking enabled: retrieving {retrieval_depth} chunks for cross-encoder scoring")
        else:
            retrieval_depth = 15 if len(enhanced_queries) == 1 else 12  # More if no query expansion

        all_results = []
        all_ids = []  # Track chunk IDs for reranking

        for enhanced_query in enhanced_queries:
            # Encode with explicit batch_size=1 and show_progress_bar=False to prevent multiprocessing
            query_embedding = embedding_model.encode(
                [enhanced_query],
                batch_size=1,
                show_progress_bar=False,
                convert_to_numpy=True
            )
            results = collection.query(
                query_embeddings=query_embedding,
                n_results=retrieval_depth
            )
            if results['documents']:
                all_results.extend(results['documents'][0])
                # Track IDs for reranking (if available)
                if results.get('ids'):
                    all_ids.extend(results['ids'][0])

        # Remove duplicates while preserving order and maintaining ID correspondence
        unique_results = []
        unique_ids = []
        seen = set()
        for i, doc in enumerate(all_results):
            if doc not in seen:
                seen.add(doc)
                unique_results.append(doc)
                if i < len(all_ids):
                    unique_ids.append(all_ids[i])
                else:
                    unique_ids.append(f"doc_{i}")  # Fallback ID if not available

        # Apply reranking if enabled
        if "reranker" in features and self.reranker_manager and len(unique_results) > 0:
            try:
                logger.info(f"Applying cross-encoder reranking to {len(unique_results)} retrieved contexts")

                # Determine appropriate reranker model based on embedding model
                reranker_model_name = self._get_reranker_model_for_embedding(model_path)

                # Load reranker model (cached after first load)
                reranker, reranker_tokenizer = self.reranker_manager.load_reranker_model(reranker_model_name)

                # Prepare item in exact notebook format for rerank_contexts function
                item = {
                    'question': query,
                    'retrieved_context': [{
                        'content': unique_results,
                        'chunk_id': unique_ids
                    }]
                }

                # Rerank using exact notebook function - returns top 10
                reranked_contexts = self.reranker_manager.rerank_contexts(
                    reranker,
                    reranker_tokenizer,
                    item,
                    amount_of_returned_chunks=10  # Top 10 after reranking
                )

                # Extract reranked content in correct order
                final_results = [ctx['content'] for ctx in reranked_contexts]
                logger.info(f"Reranking complete: {len(unique_results)} contexts → {len(final_results)} reranked contexts")

                return final_results

            except Exception as e:
                logger.error(f"Reranking failed: {e}, falling back to original retrieval")
                import traceback
                logger.debug(f"Reranking error traceback: {traceback.format_exc()}")
                # Fallback to non-reranked results
                final_count = min(10, len(unique_results))
                return unique_results[:final_count]
        else:
            # No reranking - return top 10
            final_count = min(10, len(unique_results))
            logger.debug(f"Retrieved {len(all_results)} total, {len(unique_results)} unique, returning top {final_count} (no reranking)")
            return unique_results[:final_count]
    
    def _generate_answer(self, query: str, contexts: List[str], features: List[str], model_path: str = None) -> str:
        """Generate answer using the retrieved contexts with LLM or baseline generation"""
        
        # Check if this is baseline evaluation without RAG
        if "baseline_no_rag" in features:
            try:
                from .prompts import BASELINE_ANSWER_PROMPT_EN as BASELINE_ANSWER_PROMPT
                from AutoRAG.core.prompt_manager import apply_few_shot, normalize_few_shot_examples_for_prompt
                logger.info(f"Generating baseline answer without context for query: {query[:50]}...")

                from AutoRAG.evaluation.few_shot_registry import EVAL_BUILTIN_FEWSHOT
                cfg = (self.prompt_customizations or {}).get("evaluation_prompts", {}).get("baseline_answer", {}) or {}
                mode = str(cfg.get("mode", "append")).lower()
                user_examples = cfg.get("examples", []) or []
                builtin = EVAL_BUILTIN_FEWSHOT.get("baseline_answer", []) or []
                examples = normalize_few_shot_examples_for_prompt("baseline_answer", user_examples)
                prompt = apply_few_shot(BASELINE_ANSWER_PROMPT, examples)
                _fewshot_debug_dump(
                    "baseline_answer",
                    prompt,
                    {"query": query},
                    mode,
                    len(builtin),
                    len(user_examples),
                )
                result = self._query_llm(
                    prompt,
                    {"query": query},
                    use_evaluation_model=False  # Use generation model
                )
                
                # Extract answer from LLM response
                if "answer" in result:
                    answer = result["answer"]
                    
                    # Normalize answer to string (handle lists, dicts, etc.)
                    if isinstance(answer, list):
                        # Convert list to comma-separated string
                        answer = ", ".join(str(item) for item in answer)
                    elif isinstance(answer, dict):
                        # Convert dict to JSON string
                        answer = json.dumps(answer, ensure_ascii=False)
                    elif not isinstance(answer, str):
                        # Convert any other type to string
                        answer = str(answer)
                    
                    if answer and answer.lower() != "no answer":
                        logger.info(f"Generated baseline answer: {answer[:100]}...")
                        return answer
                    else:
                        logger.warning(f"Baseline LLM returned 'No Answer' for query: {query[:50]}...")
                        return "No Answer"
                else:
                    logger.warning(f"Baseline answer generation failed to return proper answer: {result}")
                    return "No Answer"
                    
            except Exception as e:
                logger.error(f"Error in baseline answer generation: {e}")
                return "No Answer"
        
        # Normal RAG answer generation with contexts
        if not contexts:
            return "No Answer"
        
        # Apply model-specific context processing
        if model_path:
            contexts = self._process_contexts_for_model(contexts, model_path)
        
        try:
            from .prompts import CONTEXT_ANSWER_PROMPT_EN as CONTEXT_ANSWER_PROMPT
            from AutoRAG.core.prompt_manager import apply_few_shot, normalize_few_shot_examples_for_prompt
            # Combine contexts for LLM processing
            combined_context = "\n".join([f"Context {i+1}: {ctx}" for i, ctx in enumerate(contexts[:5])])

            from AutoRAG.evaluation.few_shot_registry import EVAL_BUILTIN_FEWSHOT
            cfg = (self.prompt_customizations or {}).get("evaluation_prompts", {}).get("context_answer", {}) or {}
            mode = str(cfg.get("mode", "append")).lower()
            user_examples = cfg.get("examples", []) or []
            builtin = EVAL_BUILTIN_FEWSHOT.get("context_answer", []) or []
            examples = normalize_few_shot_examples_for_prompt("context_answer", user_examples)
            prompt = apply_few_shot(CONTEXT_ANSWER_PROMPT, examples)
            _fewshot_debug_dump(
                "context_answer",
                prompt,
                {"query": query, "the_context": combined_context},
                mode,
                len(builtin),
                len(user_examples),
            )
            result = self._query_llm(
                prompt,
                {
                    "query": query,
                    "the_context": combined_context
                },
                use_evaluation_model=False  # Use generation model
            )
            
            # Extract answer from LLM response
            if "answer" in result:
                answer = result["answer"]
                
                # Normalize answer to string (handle lists, dicts, etc.)
                if isinstance(answer, list):
                    # Convert list to comma-separated string
                    answer = ", ".join(str(item) for item in answer)
                elif isinstance(answer, dict):
                    # Convert dict to JSON string
                    answer = json.dumps(answer, ensure_ascii=False)
                elif not isinstance(answer, str):
                    # Convert any other type to string
                    answer = str(answer)
                
                # Return normalized answer
                return answer if answer and answer.lower() != "no answer" else "No Answer"
            else:
                raise ValueError(f"LLM answer generation failed to return proper answer. Expected 'answer' key in result. Got: {result}")
                
        except Exception as e:
            logger.error(f"Error in LLM answer generation: {e}")
            raise RuntimeError(f"LLM answer generation failed: {e}") from e
    
    def _calculate_hit_rate_5(self, contexts: List[str], ground_truth: str) -> float:
        """Calculate hit rate @ 5 using LLM evaluation with robust error handling

        Returns 1.0 if ANY of the top 5 contexts have a perfect score (score == 10),
        otherwise 0.0. This is per-query; final metric averages across all queries.
        Matches reference notebook: each query gets 0 or 1, then averaged.
        Only score of 10 counts as hit, as pre-testing showed scores below 10 were
        often relevant but did not always contain a direct answer to the query.
        """
        if not contexts:
            return 0.0

        try:
            from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

            def llm_hit_rate_call():
                from .prompts import PRECISION_SCORE_PROMPT
                from AutoRAG.core.prompt_manager import apply_few_shot, normalize_few_shot_examples_for_prompt
                from AutoRAG.evaluation.few_shot_registry import EVAL_BUILTIN_FEWSHOT
                cfg = (self.prompt_customizations or {}).get("evaluation_prompts", {}).get("precision_score", {}) or {}
                mode = str(cfg.get("mode", "append")).lower()
                user_examples = cfg.get("examples", []) or []
                builtin = EVAL_BUILTIN_FEWSHOT.get("precision_score", []) or []
                examples = normalize_few_shot_examples_for_prompt("precision_score", user_examples)
                prompt = apply_few_shot(PRECISION_SCORE_PROMPT, examples)
                _fewshot_debug_dump(
                    "precision_score",
                    prompt,
                    {"query": ground_truth, "retrieved_context": contexts[:10]},
                    mode,
                    len(builtin),
                    len(user_examples),
                )
                return self._query_llm(
                    prompt,
                    {
                        "query": ground_truth,  # Use ground truth as query for relevance
                        "retrieved_context": contexts[:10]  # Evaluate top 10 contexts
                    },
                    use_evaluation_model=True
                )

            # Use ThreadPoolExecutor with timeout instead of signal
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(llm_hit_rate_call)
                try:
                    result = future.result(timeout=120)  # 120 second timeout
                except FuturesTimeoutError:
                    raise TimeoutError("LLM hit rate evaluation timed out")

            # Extract scores from LLM response
            # Per-query: return 1 if ANY top-5 context has score == 10, else 0
            if isinstance(result, list) and len(result) >= 5:
                # Check if ANY of top 5 contexts have perfect relevance (score == 10)
                for i, score_data in enumerate(result[:5]):
                    if isinstance(score_data, dict) and "score" in score_data:
                        score = score_data["score"]
                        if isinstance(score, (int, float)) and score == 10:  # Perfect score threshold (only score of 10 counts as hit)
                            logger.debug(f"Hit @ 5: Found relevant context at position {i+1} with score {score}")
                            return 1.0  # Hit for this query

                # No highly relevant contexts in top 5
                logger.debug(f"Hit @ 5: No highly relevant contexts found in top 5")
                return 0.0  # Miss for this query
            elif isinstance(result, dict) and "score" in result:
                # Single score returned instead of array
                score = result["score"]
                if isinstance(score, (int, float)) and score == 10:
                    return 1.0
                else:
                    return 0.0
            else:
                raise ValueError(f"LLM hit rate evaluation failed to return proper scores. Expected list of score dictionaries with at least 5 items, or single score dict. Got: {result}")

        except TimeoutError:
            logger.error("LLM hit rate evaluation timed out")
            raise RuntimeError("LLM hit rate evaluation timed out after 30 seconds")
        except Exception as e:
            logger.error(f"Error in LLM hit rate evaluation: {e}")
            raise RuntimeError(f"LLM hit rate evaluation failed: {e}") from e
    
    def _calculate_aggregate_metrics(self, query_results: List[Dict[str, Any]]) -> Dict[str, float]:
        """Calculate aggregate metrics across all queries

        For answer_relevancy: sum raw scores (1-10), average, then normalize to 0-1.
        This matches the notebook implementation exactly.

        NEW: All Jupyter Notebook IR metrics included (accuracy, precision, recall, ndcg, mrr, map)
        """
        if not query_results:
            return {
                # Notebook IR metrics
                "accuracy@1": 0.0, "accuracy@3": 0.0, "accuracy@5": 0.0, "accuracy@10": 0.0,
                "precision@1": 0.0, "precision@3": 0.0, "precision@5": 0.0, "precision@10": 0.0,
                "recall@1": 0.0, "recall@3": 0.0, "recall@5": 0.0, "recall@10": 0.0,
                "ndcg@10": 0.0,
                "mrr@10": 0.0,
                "map@100": 0.0,
                # Legacy metrics (aliases)
                "hit_rate_1": 0.0,
                "hit_rate_5": 0.0,
                "hit_rate_10": 0.0,
                "precision_10": 0.0,
                "map_10": 0.0,
                # Generation metrics
                "answer_similarity": 0.0,
                "exact_match": 0.0,
                "answer_relevancy": 0.0,
                "faithfulness": 0.0,
                "average_score": 0.0
            }

        # Extract all metric arrays - Notebook IR metrics
        accuracy_1 = [qr["metrics"].get("accuracy@1", 0.0) for qr in query_results]
        accuracy_3 = [qr["metrics"].get("accuracy@3", 0.0) for qr in query_results]
        accuracy_5 = [qr["metrics"].get("accuracy@5", 0.0) for qr in query_results]
        accuracy_10 = [qr["metrics"].get("accuracy@10", 0.0) for qr in query_results]

        precision_1 = [qr["metrics"].get("precision@1", 0.0) for qr in query_results]
        precision_3 = [qr["metrics"].get("precision@3", 0.0) for qr in query_results]
        precision_5 = [qr["metrics"].get("precision@5", 0.0) for qr in query_results]
        precision_10 = [qr["metrics"].get("precision@10", 0.0) for qr in query_results]

        recall_1 = [qr["metrics"].get("recall@1", 0.0) for qr in query_results]
        recall_3 = [qr["metrics"].get("recall@3", 0.0) for qr in query_results]
        recall_5 = [qr["metrics"].get("recall@5", 0.0) for qr in query_results]
        recall_10 = [qr["metrics"].get("recall@10", 0.0) for qr in query_results]

        ndcg_10 = [qr["metrics"].get("ndcg@10", 0.0) for qr in query_results]
        mrr_10 = [qr["metrics"].get("mrr@10", 0.0) for qr in query_results]
        map_100 = [qr["metrics"].get("map@100", 0.0) for qr in query_results]

        # Legacy metrics
        hit_rates_1 = [qr["metrics"].get("hit_rate_1", 0.0) for qr in query_results]
        hit_rates_5 = [qr["metrics"].get("hit_rate_5", 0.0) for qr in query_results]
        hit_rates_10 = [qr["metrics"].get("hit_rate_10", 0.0) for qr in query_results]
        precision_10_scores = [qr["metrics"].get("precision_10", 0.0) for qr in query_results]
        map_10_scores = [qr["metrics"].get("map_10", 0.0) for qr in query_results]

        # Generation metrics
        answer_similarities = [qr["metrics"].get("answer_similarity", 0.0) for qr in query_results]
        exact_matches = [qr["metrics"].get("exact_match", 0.0) for qr in query_results]
        answer_relevancies = [qr["metrics"]["answer_relevancy"] for qr in query_results]  # Raw scores 1-10
        faithfulness_scores = [qr["metrics"]["faithfulness"] for qr in query_results]  # Raw scores 1-10
        average_scores = [qr["metrics"]["average_score"] for qr in query_results]

        # Answer relevancy: average raw scores, then normalize (matches notebook)
        # Notebook: evaluation_temp['answer_relevancy']= round(sum(temp) / len(temp), 3)/10
        avg_answer_relevancy = sum(answer_relevancies) / len(answer_relevancies) if answer_relevancies else 0.0
        normalized_answer_relevancy = avg_answer_relevancy / 10.0

        # Faithfulness: average raw scores, then normalize (matches notebook)
        # Notebook: evaluation_temp['faithfulness']= round(sum(temp) / len(temp), 3)/10
        avg_faithfulness = sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else 0.0
        normalized_faithfulness = avg_faithfulness / 10.0
        
        # DIAGNOSTIC: Validate normalization
        if normalized_answer_relevancy < 0 or normalized_answer_relevancy > 1:
            logger.warning(f"⚠️ INVALID NORMALIZED ANSWER RELEVANCY: {normalized_answer_relevancy} (should be 0-1), raw avg={avg_answer_relevancy:.1f}")
        if normalized_faithfulness < 0 or normalized_faithfulness > 1:
            logger.warning(f"⚠️ INVALID NORMALIZED FAITHFULNESS: {normalized_faithfulness} (should be 0-1), raw avg={avg_faithfulness:.1f}")

        # Store aggregated metrics and per-query results for visualization
        aggregated_metrics = {
            # Jupyter Notebook IR metrics (accuracy@k)
            "accuracy@1": sum(accuracy_1) / len(accuracy_1),
            "accuracy@3": sum(accuracy_3) / len(accuracy_3),
            "accuracy@5": sum(accuracy_5) / len(accuracy_5),
            "accuracy@10": sum(accuracy_10) / len(accuracy_10),

            # Precision@k
            "precision@1": sum(precision_1) / len(precision_1),
            "precision@3": sum(precision_3) / len(precision_3),
            "precision@5": sum(precision_5) / len(precision_5),
            "precision@10": sum(precision_10) / len(precision_10),

            # Recall@k
            "recall@1": sum(recall_1) / len(recall_1),
            "recall@3": sum(recall_3) / len(recall_3),
            "recall@5": sum(recall_5) / len(recall_5),
            "recall@10": sum(recall_10) / len(recall_10),

            # Primary notebook metrics
            "ndcg@10": sum(ndcg_10) / len(ndcg_10),
            "mrr@10": sum(mrr_10) / len(mrr_10),
            "map@100": sum(map_100) / len(map_100),

            # Legacy metrics (backward compatibility)
            "hit_rate_1": sum(hit_rates_1) / len(hit_rates_1),
            "hit_rate_5": sum(hit_rates_5) / len(hit_rates_5),
            "hit_rate_10": sum(hit_rates_10) / len(hit_rates_10),
            "precision_10": sum(precision_10_scores) / len(precision_10_scores),
            "map_10": sum(map_10_scores) / len(map_10_scores),

            # Embedding-based generation metrics
            "answer_similarity": sum(answer_similarities) / len(answer_similarities),
            "exact_match": sum(exact_matches) / len(exact_matches),

            # LLM-based generation metrics
            "answer_relevancy": normalized_answer_relevancy,
            "faithfulness": normalized_faithfulness,

            # Overall score
            "average_score": sum(average_scores) / len(average_scores),
            
            # Per-query results for visualization
            "per_query_results": query_results
        }
        
        # DIAGNOSTIC: Comprehensive metrics summary
        logger.info("=" * 80)
        logger.info("📊 COMPREHENSIVE METRICS SUMMARY")
        logger.info("=" * 80)
        logger.info(f"Total queries evaluated: {len(query_results)}")
        
        # Count zeros and "No Answer" cases
        no_answer_count = sum(1 for qr in query_results if qr.get("generated_answer", "").lower() == "no answer")
        zero_similarity_count = sum(1 for sim in answer_similarities if sim == 0.0)
        zero_exact_match_count = sum(1 for em in exact_matches if em == 0.0)
        zero_relevancy_count = sum(1 for rel in answer_relevancies if rel == 0.0)
        zero_faithfulness_count = sum(1 for fth in faithfulness_scores if fth == 0.0)
        
        logger.info(f"\n📝 Generation Metrics:")
        logger.info(f"  'No Answer' generated: {no_answer_count}/{len(query_results)} ({100*no_answer_count/max(1,len(query_results)):.1f}%)")
        logger.info(f"  Zero similarity scores: {zero_similarity_count}/{len(query_results)} ({100*zero_similarity_count/max(1,len(query_results)):.1f}%)")
        logger.info(f"  Zero exact match scores: {zero_exact_match_count}/{len(query_results)} ({100*zero_exact_match_count/max(1,len(query_results)):.1f}%)")
        logger.info(f"  Zero relevancy scores: {zero_relevancy_count}/{len(query_results)} ({100*zero_relevancy_count/max(1,len(query_results)):.1f}%)")
        logger.info(f"  Zero faithfulness scores: {zero_faithfulness_count}/{len(query_results)} ({100*zero_faithfulness_count/max(1,len(query_results)):.1f}%)")
        
        # Alert if too many zeros (potential issue)
        if zero_similarity_count / max(1, len(query_results)) > 0.5:
            logger.warning(f"⚠️ HIGH ZERO RATE: {zero_similarity_count}/{len(query_results)} queries have zero similarity (possible data mismatch)")
        
        # Score distributions
        logger.info(f"\n📈 Score Distributions:")
        logger.info(f"  Answer Similarity: avg={aggregated_metrics['answer_similarity']:.3f}, range=[{min(answer_similarities):.3f}, {max(answer_similarities):.3f}]")
        logger.info(f"  Exact Match: avg={aggregated_metrics['exact_match']:.3f}, range=[{min(exact_matches):.3f}, {max(exact_matches):.3f}]")
        logger.info(f"  Answer Relevancy (normalized): avg={aggregated_metrics['answer_relevancy']:.3f}, raw_avg={avg_answer_relevancy:.1f}/10")
        logger.info(f"  Faithfulness (normalized): avg={aggregated_metrics['faithfulness']:.3f}, raw_avg={avg_faithfulness:.1f}/10")
        
        # IR metrics summary
        logger.info(f"\n🔍 Retrieval Metrics:")
        logger.info(f"  Precision@10: {aggregated_metrics['precision_10']:.3f}")
        logger.info(f"  Hit Rate@5: {aggregated_metrics['hit_rate_5']:.3f}")
        logger.info(f"  MAP@10: {aggregated_metrics['map_10']:.3f}")
        logger.info(f"  NDCG@10: {aggregated_metrics['ndcg@10']:.3f}")
        
        # Overall score
        logger.info(f"\n⭐ Overall Performance:")
        logger.info(f"  Average Score: {aggregated_metrics['average_score']:.3f}")
        
        # Alert on suspicious patterns
        if aggregated_metrics['precision_10'] > 0.95:
            logger.warning(f"⚠️ SUSPICIOUS: Precision@10 is {aggregated_metrics['precision_10']:.3f} (>0.95) - verify not due to data leakage")
        if aggregated_metrics['answer_relevancy'] > 0.95:
            logger.warning(f"⚠️ SUSPICIOUS: Answer Relevancy is {aggregated_metrics['answer_relevancy']:.3f} (>0.95) - unusually high")
        
        logger.info("=" * 80)
        
        return aggregated_metrics
    
    def _generate_evaluation_summary(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate summary statistics from evaluation results

        NEW: Includes ALL Jupyter Notebook IR metrics in overall averages
        """
        if not results:
            return {}

        # Extract metrics for analysis
        all_metrics = [r["metrics"] for r in results if "metrics" in r]

        if not all_metrics:
            return {}

        # Calculate overall statistics
        summary = {
            "total_combinations": len(results),
            "successful_evaluations": len(all_metrics),
            "overall_averages": {
                # Jupyter Notebook IR metrics - Accuracy@k
                "accuracy@1": sum(m.get("accuracy@1", 0.0) for m in all_metrics) / len(all_metrics),
                "accuracy@3": sum(m.get("accuracy@3", 0.0) for m in all_metrics) / len(all_metrics),
                "accuracy@5": sum(m.get("accuracy@5", 0.0) for m in all_metrics) / len(all_metrics),
                "accuracy@10": sum(m.get("accuracy@10", 0.0) for m in all_metrics) / len(all_metrics),

                # Precision@k
                "precision@1": sum(m.get("precision@1", 0.0) for m in all_metrics) / len(all_metrics),
                "precision@3": sum(m.get("precision@3", 0.0) for m in all_metrics) / len(all_metrics),
                "precision@5": sum(m.get("precision@5", 0.0) for m in all_metrics) / len(all_metrics),
                "precision@10": sum(m.get("precision@10", 0.0) for m in all_metrics) / len(all_metrics),

                # Recall@k
                "recall@1": sum(m.get("recall@1", 0.0) for m in all_metrics) / len(all_metrics),
                "recall@3": sum(m.get("recall@3", 0.0) for m in all_metrics) / len(all_metrics),
                "recall@5": sum(m.get("recall@5", 0.0) for m in all_metrics) / len(all_metrics),
                "recall@10": sum(m.get("recall@10", 0.0) for m in all_metrics) / len(all_metrics),

                # Primary notebook metrics
                "ndcg@10": sum(m.get("ndcg@10", 0.0) for m in all_metrics) / len(all_metrics),
                "mrr@10": sum(m.get("mrr@10", 0.0) for m in all_metrics) / len(all_metrics),
                "map@100": sum(m.get("map@100", 0.0) for m in all_metrics) / len(all_metrics),

                # Legacy metrics (backward compatibility)
                "hit_rate_1": sum(m.get("hit_rate_1", 0.0) for m in all_metrics) / len(all_metrics),
                "hit_rate_5": sum(m.get("hit_rate_5", 0.0) for m in all_metrics) / len(all_metrics),
                "hit_rate_10": sum(m.get("hit_rate_10", 0.0) for m in all_metrics) / len(all_metrics),
                "precision_10": sum(m.get("precision_10", 0.0) for m in all_metrics) / len(all_metrics),
                "map_10": sum(m.get("map_10", 0.0) for m in all_metrics) / len(all_metrics),

                # Embedding-based generation metrics
                "answer_similarity": sum(m.get("answer_similarity", 0.0) for m in all_metrics) / len(all_metrics),
                "exact_match": sum(m.get("exact_match", 0.0) for m in all_metrics) / len(all_metrics),

                # LLM-based generation metrics
                "answer_relevancy": sum(m.get("answer_relevancy", 0.0) for m in all_metrics) / len(all_metrics),
                "faithfulness": sum(m.get("faithfulness", 0.0) for m in all_metrics) / len(all_metrics),

                # Overall score
                "average_score": sum(m.get("average_score", 0.0) for m in all_metrics) / len(all_metrics)
            }
        }

        return summary
    
    def _create_visualizations(self, results: Dict[str, Any], workflow_id: str):
        """Create visualizations for evaluation results with timeout protection"""
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
        
        def create_visualizations():
            # Create main heatmap (matching notebook Cell 11)
            if "heatmap" in self.config.visualization_types:
                logger.info("Creating main heatmap...")
                self.visualizer.create_main_heatmap(results, workflow_id)
            
            # Create correlation matrix (matching notebook Cell 13)
            if "correlation" in self.config.visualization_types:
                logger.info("Creating correlation matrix...")
                self.visualizer.create_correlation_matrix(results, workflow_id)
            
            # Create per-query heatmaps and summary (matching notebook Cell 12)
            if "metric_comparison" in self.config.visualization_types:
                logger.info("Creating per-query heatmaps...")
                self.visualizer.create_per_query_heatmaps(results, workflow_id)
                logger.info("Creating summary report...")
                self.visualizer.create_summary_report(results, workflow_id)
            
            logger.info(f"Created visualizations for workflow {workflow_id}")
        
        try:
            # Use ThreadPoolExecutor with timeout instead of signal
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(create_visualizations)
                try:
                    future.result(timeout=120)  # 2 minutes timeout
                except FuturesTimeoutError:
                    raise TimeoutError("Visualization creation timed out")
            
        except TimeoutError:
            logger.error(f"Visualization creation timed out for workflow {workflow_id}")
            raise
        except Exception as e:
            logger.error(f"Error creating visualizations: {e}")
            # Clear any matplotlib figures that might be hanging
            try:
                import matplotlib.pyplot as plt
                plt.close('all')
            except:
                pass
            raise
    
    def _save_evaluation_results(self, results: Dict[str, Any], workflow_id: str):
        """Save evaluation results to file"""
        try:
            results_dir = Path(self.config.results_dir)
            results_dir.mkdir(exist_ok=True)
            
            results_file = results_dir / f"evaluation_{workflow_id}.json"
            with open(results_file, 'w') as f:
                json.dump(results, f, indent=2)
            
            logger.info(f"Saved evaluation results to {results_file}")
            
        except Exception as e:
            logger.error(f"Error saving evaluation results: {e}")
    
    def auto_evaluate_workflow(self, workflow_id: str, progress_callback: Optional[callable] = None) -> Dict[str, Any]:
        """Automatically evaluate a workflow after completion"""
        logger.info(f"Starting automatic evaluation for workflow {workflow_id}")
        
        # Check if evaluation should be run
        if not self.config.auto_evaluate_after_workflow:
            logger.info("Auto-evaluation is disabled")
            return {"status": "skipped", "reason": "auto_evaluate_after_workflow is False"}
        
        try:
            # Run evaluation with all combinations
            results = self.run_evaluation(
                workflow_id=workflow_id,
                progress_callback=progress_callback
            )
            
            return {
                "status": "completed",
                "results": results
            }
            
        except Exception as e:
            logger.error(f"Auto-evaluation failed: {e}")
            return {
                "status": "failed",
                "error": str(e)
            }

    def _find_chunks_file(self, workflow_id: str) -> Optional[Path]:
        """Find chunks file for a workflow

        Args:
            workflow_id: Workflow identifier

        Returns:
            Path to chunks file or None if not found
        """
        workflow_dirs = get_workflow_dirs(
            workflow_id,
            base_dir=self.workflow_root,
            create=False,
        )
        chunks_dir = workflow_dirs["chunks_dir"]

        if chunks_dir.exists():
            for chunks_file in [
                "semantic_chunks.json",
                "recursive_chunks.json",
                "propositional_chunks.json",
            ]:
                file_path = chunks_dir / chunks_file
                if file_path.exists():
                    logger.info(f"Found chunks file: {file_path}")
                    return file_path
            # Fallback to any chunk file in directory
            generic_files = sorted(chunks_dir.glob("*_chunks.json"))
            if generic_files:
                logger.info(f"Found chunks file: {generic_files[0]}")
                return generic_files[0]

        logger.warning(f"No chunks file found for workflow {workflow_id}")
        return None

    def _find_synthetic_dataset_file(self, workflow_id: str) -> Optional[Path]:
        """Find synthetic dataset file for a workflow

        Args:
            workflow_id: Workflow identifier

        Returns:
            Path to synthetic dataset file or None if not found
        """
        # FIXED: Try different naming patterns with chunking method suffix
        workflow_dirs = get_workflow_dirs(
            workflow_id,
            base_dir=self.workflow_root,
            create=False,
        )
        synthetic_dir = workflow_dirs["synthetic_dir"]

        if synthetic_dir.exists():
            dataset_patterns = [
                # New format with chunking method
                f"synthetic-questions_{workflow_id}_semantic.json",
                f"evaluation-set_{workflow_id}_semantic.json",
                f"all-questions_{workflow_id}_semantic.json",
                # Legacy format without chunking method
                f"synthetic-questions_{workflow_id}.json",
                f"evaluation-set_{workflow_id}.json",
                f"all-questions_{workflow_id}.json",
            ]

            for pattern in dataset_patterns:
                dataset_file = synthetic_dir / pattern
                if dataset_file.exists():
                    logger.info(f"Found synthetic dataset file: {dataset_file}")
                    return dataset_file

            generic_files = sorted(synthetic_dir.glob("synthetic-questions_*.json"))
            if generic_files:
                logger.info(f"Found synthetic dataset file: {generic_files[0]}")
                return generic_files[0]

        logger.warning(f"No synthetic dataset file found for workflow {workflow_id}")
        return None
