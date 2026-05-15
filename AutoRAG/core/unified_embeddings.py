"""
Unified Embeddings Module for Scientist Interface

This module handles embedding generation for all three models:
1. GTE-Large (Alibaba-NLP/gte-large-en-v1.5)
2. BGE-Large (BAAI/bge-large-en-v1.5)
3. PubMedBERT Embeddings (neuml/pubmedbert-base-embeddings) - fine-tuned for semantic similarity

Provides consistent interface for generating embeddings and integrating with ChromaDB.

Note: We use NeuML's pubmedbert-base-embeddings instead of Microsoft's raw PubMedBERT because:
- NeuML model is fine-tuned specifically for embeddings using contrastive learning
- Uses proper mean pooling (vs [CLS] token which isn't optimized for similarity)
- Outperforms general embedding models on PubMed benchmarks (95.62% avg on MTEB)
- Aligns with the notebook implementation (codes/september-refinement/0_preprocessing_and_chunking.ipynb)
"""

import json
import logging
import hashlib
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import numpy as np

import torch
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer
import chromadb
from tqdm import tqdm

try:
    from ...infrastructure.parsing.unified_chunking import Chunk
except ImportError:
    try:
        from app.infrastructure.parsing.unified_chunking import Chunk
    except ImportError:
        from .unified_chunking import Chunk

try:
    from ..vector_db_manager import VectorDatabaseManager
except ImportError:  # pragma: no cover - fallback for direct execution
    try:
        from AutoRAG.vector_db_manager import VectorDatabaseManager
    except ImportError:
        # Absolute import as last resort
        import sys
        from pathlib import Path
        # Add parent directory to path
        parent_dir = Path(__file__).parent.parent
        if str(parent_dir) not in sys.path:
            sys.path.insert(0, str(parent_dir))
        from vector_db_manager import VectorDatabaseManager


class NumpyJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder for handling numpy types"""

    def default(self, obj):
        """Override default to handle numpy types"""
        # Handle enums
        if hasattr(obj, 'value'):
            return obj.value

        # Handle numpy types
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)

        # Let the base class handle other types or raise TypeError
        return super().default(obj)

logger = logging.getLogger(__name__)


@dataclass
class EmbeddingResult:
    """Result from embedding generation"""
    model_name: str
    chunk_id: str
    embedding: np.ndarray
    metadata: Dict[str, Any]
    created_at: str


class UnifiedEmbeddingEngine:
    """Handles embedding generation for all supported models"""

    # Available embedding models
    MODELS = {
        'gte-large': {
            'model_id': 'Alibaba-NLP/gte-large-en-v1.5',
            'name': 'GTE Large',
            'description': "Alibaba's General Text Embeddings model optimized for general-purpose text understanding",
            'dimensions': 1024,
            'type': 'sentence_transformer'
        },
        'bge-large': {
            'model_id': 'BAAI/bge-large-en-v1.5',
            'name': 'BGE Large',
            'description': "Beijing Academy of AI's embedding model for retrieval-augmented generation",
            'dimensions': 1024,
            'type': 'sentence_transformer'
        },
        'pubmed-bert': {
            'model_id': 'neuml/pubmedbert-base-embeddings',
            'name': 'PubMedBERT Embeddings',
            'description': 'PubMedBERT fine-tuned for embeddings on medical literature (NeuML)',
            'dimensions': 768,
            'type': 'sentence_transformer'  # Uses SentenceTransformer with built-in mean pooling
        },
        'med-gte-hybrid': {
            'model_id': 'MedAI-HS/med-gte-hybrid',
            'name': 'Med-GTE Hybrid',
            'description': 'Medical GTE model fine-tuned on MIMIC-IV clinical texts, combining SimCSE and TSDAE approaches',
            'dimensions': 1024,
            'type': 'sentence_transformer'
        }
    }

    def __init__(self, device: Optional[str] = None, chroma_db_path: str = "./simple_vector_db"):
        """Initialize embedding engine with device selection"""
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Initializing embedding engine on device: {self.device}")

        self.chroma_db_path = Path(chroma_db_path)
        self.chroma_db_path.mkdir(parents=True, exist_ok=True)

        # Initialize ChromaDB client using shared manager to avoid settings conflicts
        try:
            self.chroma_client = VectorDatabaseManager.get_or_create_client(str(self.chroma_db_path))
            logger.debug("Connected to ChromaDB via VectorDatabaseManager client cache")
        except Exception as chroma_error:
            logger.exception("Failed to initialize ChromaDB client: %s", chroma_error)
            raise RuntimeError(
                f"Unable to initialize ChromaDB client at {self.chroma_db_path}: {chroma_error}"
            ) from chroma_error

        # Model storage
        self._models = {}
        self._tokenizers = {}

        # Memory management
        self._current_model = None

    def load_model(self, model_key: str) -> bool:
        """Load a specific embedding model"""
        if model_key not in self.MODELS:
            logger.error(f"Unknown model: {model_key}")
            return False

        model_info = self.MODELS[model_key]
        model_id = model_info['model_id']

        try:
            logger.info(f"Loading model: {model_info['name']} ({model_id})")

            # Clear previous model to free memory
            if self._current_model and self._current_model != model_key:
                self.unload_current_model()

            if model_key not in self._models:
                if model_info['type'] == 'sentence_transformer':
                    # Use sentence transformers for GTE and BGE
                    # GTE models require trust_remote_code=True
                    if 'gte' in model_id.lower() or 'alibaba' in model_id.lower():
                        model = SentenceTransformer(model_id, device=self.device, trust_remote_code=True)
                    else:
                        model = SentenceTransformer(model_id, device=self.device)
                    self._models[model_key] = model

                elif model_info['type'] == 'bert':
                    # Use transformers directly for PubMedBERT
                    tokenizer = AutoTokenizer.from_pretrained(model_id)
                    model = AutoModel.from_pretrained(model_id)
                    model.to(self.device)

                    self._tokenizers[model_key] = tokenizer
                    self._models[model_key] = model

                else:
                    logger.error(f"Unsupported model type: {model_info['type']}")
                    return False

            self._current_model = model_key
            logger.info(f"Successfully loaded {model_info['name']}")
            return True

        except Exception as e:
            logger.error(f"Failed to load model {model_key}: {e}")
            return False

    def unload_current_model(self):
        """Unload current model to free memory"""
        if self._current_model:
            logger.info(f"Unloading model: {self._current_model}")

            # Remove from memory
            if self._current_model in self._models:
                del self._models[self._current_model]
            if self._current_model in self._tokenizers:
                del self._tokenizers[self._current_model]

            # Clear GPU cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            self._current_model = None

    def generate_embeddings(self, chunks: List[Chunk], model_keys: List[str],
                          progress_callback=None) -> Dict[str, List[EmbeddingResult]]:
        """
        Generate embeddings for chunks using specified models

        Args:
            chunks: List of chunks to embed
            model_keys: List of model keys to use
            progress_callback: Optional callback function(current, total, message) for progress updates
        """
        results = {}

        for model_key in model_keys:
            logger.info(f"Generating embeddings with {model_key} for {len(chunks)} chunks")

            # Load model
            if not self.load_model(model_key):
                logger.error(f"Failed to load model {model_key}, skipping")
                continue

            try:
                model_results = []
                model_info = self.MODELS[model_key]

                # Extract texts from chunks
                texts = [chunk.content for chunk in chunks]

                # Generate embeddings based on model type
                if model_info['type'] == 'sentence_transformer':
                    embeddings = self._generate_sentence_transformer_embeddings(
                        model_key, texts, progress_callback)
                elif model_info['type'] == 'bert':
                    embeddings = self._generate_bert_embeddings(
                        model_key, texts, progress_callback)
                else:
                    logger.error(f"Unsupported model type for {model_key}")
                    continue

                # Create embedding results
                for chunk, embedding in zip(chunks, embeddings):
                    if embedding is not None:
                        result = EmbeddingResult(
                            model_name=model_key,
                            chunk_id=chunk.chunk_id,
                            embedding=embedding,
                            metadata={
                                'model_info': model_info,
                                'chunk_method': chunk.method,
                                'document_id': chunk.document_id,
                                'document_name': chunk.document_name,
                                'embedding_dimensions': len(embedding) if embedding is not None else 0,
                                'chunk_content': chunk.content  # Store chunk content for retrieval
                            },
                            created_at=datetime.now().isoformat()
                        )
                        model_results.append(result)

                results[model_key] = model_results
                logger.info(f"Generated {len(model_results)} embeddings with {model_key}")

            except Exception as e:
                logger.error(f"Error generating embeddings with {model_key}: {e}")
                results[model_key] = []

        return results

    def _generate_sentence_transformer_embeddings(self, model_key: str, texts: List[str],
                                                 progress_callback=None) -> List[np.ndarray]:
        """Generate embeddings using sentence transformers (GTE, BGE)"""
        try:
            model = self._models[model_key]

            # Generate embeddings in batches to manage memory
            batch_size = 32
            embeddings = []
            total_batches = (len(texts) + batch_size - 1) // batch_size

            for i in tqdm(range(0, len(texts), batch_size), desc=f"Generating {model_key} embeddings"):
                batch_texts = texts[i:i + batch_size]
                batch_embeddings = model.encode(batch_texts, convert_to_numpy=True)
                embeddings.extend(batch_embeddings)

                # Report progress if callback provided
                if progress_callback:
                    current_batch = (i // batch_size) + 1
                    progress_callback(
                        current_batch,
                        total_batches,
                        f"Processing batch {current_batch}/{total_batches}"
                    )

            return embeddings

        except Exception as e:
            logger.error(f"Sentence transformer embedding generation failed: {e}")
            return [None] * len(texts)

    def _generate_bert_embeddings(self, model_key: str, texts: List[str],
                                 progress_callback=None) -> List[np.ndarray]:
        """Generate embeddings using raw BERT models with [CLS] pooling.

        Note: This method is kept for backwards compatibility with custom BERT models.
        PubMedBERT now uses the NeuML sentence-transformer variant which goes through
        _generate_sentence_transformer_embeddings() instead for better embedding quality.
        """
        try:
            model = self._models[model_key]
            tokenizer = self._tokenizers[model_key]

            embeddings = []
            batch_size = 16  # Smaller batch for BERT
            total_batches = (len(texts) + batch_size - 1) // batch_size

            for i in tqdm(range(0, len(texts), batch_size), desc=f"Generating {model_key} embeddings"):
                batch_texts = texts[i:i + batch_size]

                # Tokenize
                inputs = tokenizer(batch_texts, padding=True, truncation=True,
                                 max_length=512, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                # Generate embeddings
                with torch.no_grad():
                    outputs = model(**inputs)

                # Use [CLS] token or mean pooling
                # For PubMedBERT, use [CLS] token
                cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                embeddings.extend(cls_embeddings)

                # Report progress if callback provided
                if progress_callback:
                    current_batch = (i // batch_size) + 1
                    progress_callback(
                        current_batch,
                        total_batches,
                        f"Processing batch {current_batch}/{total_batches}"
                    )

            return embeddings

        except Exception as e:
            logger.error(f"BERT embedding generation failed: {e}")
            return [None] * len(texts)

    def store_in_chroma(self, embedding_results: Dict[str, List[EmbeddingResult]],
                       workflow_id: str) -> Dict[str, str]:
        """Store embeddings in per-(model, chunk_type) ChromaDB collections."""
        collection_ids = {}

        # Map short model keys to full model identifiers for collection lookup
        MODEL_KEY_TO_FULL_NAME = {
            'gte-large': 'Alibaba-NLP/gte-large-en-v1.5',
            'bge-large': 'BAAI/bge-large-en-v1.5',
            'pubmedbert': 'neuml/pubmedbert-base-embeddings',
            'pubmed-bert': 'neuml/pubmedbert-base-embeddings',
            'med-gte-hybrid': 'MedAI-HS/med-gte-hybrid',
            'Alibaba-NLP/gte-large-en-v1.5': 'Alibaba-NLP/gte-large-en-v1.5',
            'BAAI/bge-large-en-v1.5': 'BAAI/bge-large-en-v1.5',
            'neuml/pubmedbert-base-embeddings': 'neuml/pubmedbert-base-embeddings',
            'MedAI-HS/med-gte-hybrid': 'MedAI-HS/med-gte-hybrid',
        }

        from AutoRAG.vector_db_manager import VectorDatabaseManager

        for model_key, results in embedding_results.items():
            if not results:
                continue

            try:
                full_model_name = MODEL_KEY_TO_FULL_NAME.get(model_key)
                if not full_model_name:
                    logger.warning(f"No model mapping for key: {model_key}. Skipping.")
                    continue

                # Group results by chunk_method so each goes to its own collection
                chunk_groups = {}  # chunk_method -> list of results
                for result in results:
                    cm = result.metadata.get('chunk_method', 'unknown')
                    chunk_groups.setdefault(cm, []).append(result)

                for chunk_method, group_results in chunk_groups.items():
                    # Resolve per-(model, chunk_type) collection name
                    collection_name = VectorDatabaseManager.GLOBAL_COLLECTIONS.get(
                        (full_model_name, chunk_method)
                    )
                    if not collection_name:
                        logger.warning(
                            f"No collection mapping for ({full_model_name}, {chunk_method}). Skipping."
                        )
                        continue

                    logger.info(
                        f"Storing {len(group_results)} embeddings in collection: {collection_name}"
                    )

                    # Get or create collection
                    try:
                        collection = self.chroma_client.get_collection(name=collection_name)
                    except Exception:
                        collection = self.chroma_client.create_collection(
                            name=collection_name,
                            metadata={
                                "type": "per_model_chunk_type",
                                "model": full_model_name,
                                "chunk_type": chunk_method,
                            }
                        )

                    # Prepare data for insertion
                    ids = []
                    embeddings = []
                    metadatas = []
                    documents = []

                    for result in group_results:
                        chunk_content = result.metadata.get('chunk_content', '')

                        original_chunk_id = result.chunk_id
                        chunk_index = (
                            original_chunk_id.split('_')[-1]
                            if '_' in str(original_chunk_id)
                            else str(original_chunk_id)
                        )
                        chroma_id = (
                            f"{workflow_id}_"
                            f"{result.metadata.get('document_id', 'unknown')}_"
                            f"{result.metadata.get('chunk_method', 'unknown')}_"
                            f"{chunk_index}"
                        )

                        ids.append(chroma_id)
                        embeddings.append(result.embedding.tolist())
                        documents.append(chunk_content)

                        metadata = {
                            'model_name': result.model_name,
                            'workflow_id': workflow_id,
                            'chunk_method': result.metadata.get('chunk_method', ''),
                            'document_id': result.metadata.get('document_id', ''),
                            'document_name': result.metadata.get('document_name', ''),
                            'dimensions': result.metadata.get('embedding_dimensions', 0),
                            'created_at': result.created_at,
                            'original_chunk_id': result.chunk_id,
                        }
                        metadatas.append(metadata)

                    # Insert in batches
                    try:
                        batch_size = 128
                        stored = 0

                        for start_idx in range(0, len(ids), batch_size):
                            end_idx = start_idx + batch_size
                            batch_ids = ids[start_idx:end_idx]
                            batch_embeddings = embeddings[start_idx:end_idx]
                            batch_metadatas = metadatas[start_idx:end_idx]
                            batch_documents = documents[start_idx:end_idx]

                            collection.add(
                                ids=batch_ids,
                                embeddings=batch_embeddings,
                                metadatas=batch_metadatas,
                                documents=batch_documents,
                            )

                            stored += len(batch_ids)
                            if stored % (batch_size * 5) == 0 or stored == len(ids):
                                logger.debug(
                                    "Stored %d/%d embeddings for %s into %s",
                                    stored,
                                    len(ids),
                                    model_key,
                                    collection_name,
                                )

                        collection_ids[f"{model_key}_{chunk_method}"] = collection_name
                        logger.info(
                            "Successfully stored %d embeddings in %s",
                            len(group_results),
                            collection_name
                        )

                    except Exception as add_error:
                        logger.exception(
                            "Failed to add embeddings to ChromaDB collection %s (model %s, chunk %s)",
                            collection_name,
                            model_key,
                            chunk_method,
                        )
                        logger.error(f"First few IDs that failed: {ids[:5]}")
                        raise RuntimeError(
                            f"ChromaDB insertion failed for {model_key}/{chunk_method}: {add_error}"
                        ) from add_error

            except Exception as e:
                logger.exception("Failed to store embeddings for %s", model_key)
                # Re-raise to make failures visible instead of silently swallowing
                raise

        return collection_ids

    def _get_chunk_content(self, chunk_id: str, embedding_results: Dict[str, List[EmbeddingResult]]) -> Optional[str]:
        """Helper to get chunk content from embedding results"""
        # This is a simplified approach - in practice you might store chunks separately
        # For now, we'll use a placeholder or try to get from the first available result
        for model_results in embedding_results.values():
            for result in model_results:
                if result.chunk_id == chunk_id:
                    # Try to get content from metadata if available
                    return result.metadata.get('chunk_content', '')
        return None

    def save_embeddings(self, embedding_results: Dict[str, List[EmbeddingResult]],
                       output_dir: str) -> Dict[str, str]:
        """Save embeddings to disk as numpy files"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        saved_files = {}

        for model_key, results in embedding_results.items():
            if not results:
                continue

            try:
                # Prepare data
                embeddings = np.array([result.embedding for result in results])

                # Save embeddings
                embeddings_file = output_path / f"{model_key}_embeddings.npy"
                np.save(embeddings_file, embeddings)

                # Save metadata
                metadata = []
                for result in results:
                    metadata.append({
                        'chunk_id': result.chunk_id,
                        'model_name': result.model_name,
                        'metadata': result.metadata,
                        'created_at': result.created_at
                    })

                metadata_file = output_path / f"{model_key}_metadata.json"
                with open(metadata_file, 'w', encoding='utf-8') as f:
                    json.dump(metadata, f, indent=2, cls=NumpyJSONEncoder)

                saved_files[model_key] = {
                    'embeddings': str(embeddings_file),
                    'metadata': str(metadata_file)
                }

                logger.info(f"Saved {len(results)} embeddings for {model_key} to {embeddings_file}")

            except Exception as e:
                logger.error(f"Failed to save embeddings for {model_key}: {e}")

        return saved_files

    def get_collection_info(self, workflow_id: str) -> Dict[str, Any]:
        """Get information about collections for a workflow"""
        collections = self.chroma_client.list_collections()
        workflow_collections = {}

        for collection in collections:
            if workflow_id in collection.name:
                try:
                    coll = self.chroma_client.get_collection(name=collection.name)
                    count = coll.count()

                    # Extract model name from collection name
                    parts = collection.name.split('_')
                    model_key = '_'.join(parts[2:-2]) if len(parts) > 4 else 'unknown'

                    workflow_collections[model_key] = {
                        'collection_name': collection.name,
                        'count': count,
                        'model_key': model_key
                    }
                except Exception as e:
                    logger.error(f"Error getting info for collection {collection.name}: {e}")

        return workflow_collections

    def cleanup_models(self):
        """Clean up all loaded models"""
        logger.info("Cleaning up embedding models")

        self._models.clear()
        self._tokenizers.clear()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self._current_model = None
