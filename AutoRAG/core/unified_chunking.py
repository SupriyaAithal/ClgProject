"""
Unified Chunking Module for Scientist Interface

This module consolidates all three chunking methods from the original notebook:
1. Recursive Chunking - Using LangChain's RecursiveCharacterTextSplitter (512 chars, 100 overlap)
2. Semantic Chunking - Using GTE-Large embeddings and sentence boundaries (80th percentile threshold)
3. Propositional Chunking - Using fine-tuned propositionizer model (chentong00/propositionizer-wiki-flan-t5-large)
   that outputs atomic propositions in JSON format

Based on codes/september-refinement/0_preprocessing_and_chunking.ipynb
"""

import json
import hashlib
import logging
import re
import time
import gc
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import uuid
import numpy as np
from datetime import datetime

import spacy
import torch
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSeq2SeqLM,
    T5Tokenizer,
    T5ForConditionalGeneration
)
from sklearn.metrics.pairwise import cosine_similarity
import json_repair

# Chunking implementations
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    LANGCHAIN_AVAILABLE = True
except ImportError:
    logger.warning("LangChain not available. Install with: pip install langchain-text-splitters")
    LANGCHAIN_AVAILABLE = False

try:
    from .unified_processor import Document
except ImportError:
    # unified_processor may be in a different location
    try:
        from ...infrastructure.parsing.unified_processor import Document
    except ImportError:
        from app.infrastructure.parsing.unified_processor import Document

logger = logging.getLogger(__name__)

# Load spaCy model for sentence splitting
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    logger.warning("spaCy English model not found. Install with: python -m spacy download en_core_web_sm")
    nlp = None


@dataclass
class Chunk:
    """Unified chunk data class"""
    chunk_id: str
    document_id: str
    document_name: str
    page_number: Optional[int]
    content: str
    method: str
    metadata: Dict[str, Any]
    created_at: str
    workflow_id: Optional[str] = None  # Track which workflow created this chunk


class UnifiedChunkingEngine:
    """Handles all chunking methods in a unified interface"""

    # Available chunking methods
    METHODS = {
        'recursive': {
            'name': 'Recursive Chunking',
            'description': 'Splits text recursively with fixed chunk sizes and overlaps',
            'chunk_size': 512,
            'chunk_overlap': 100
        },
        'semantic': {
            'name': 'Semantic Chunking',
            'description': 'Groups text based on semantic similarity and meaning',
            'chunk_size': 512,
            'chunk_overlap': 100
        },
        'propositional': {
            'name': 'Propositional Chunking',
            'description': 'Extracts atomic propositions using fine-tuned propositionizer model (chentong00/propositionizer-wiki-flan-t5-large)',
            'model': 'chentong00/propositionizer-wiki-flan-t5-large',
            'output_format': 'json'
        }
    }

    def __init__(self, device: Optional[str] = None, propositionizer_model: str = "chentong00/propositionizer-wiki-flan-t5-large"):
        """Initialize chunking engine with device selection and propositionizer model configuration

        Args:
            device: Device to use for model inference ('cuda', 'cpu', or None for auto-detect)
            propositionizer_model: Model for propositional chunking. Default is the fine-tuned
                propositionizer model which outputs JSON-formatted atomic propositions.
                Options:
                - "chentong00/propositionizer-wiki-flan-t5-large" (recommended, fine-tuned for propositions)
                - "google/flan-t5-small" or other T5 models (fallback, uses prompt engineering)
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.propositionizer_model = propositionizer_model  # Fine-tuned propositionizer model
        logger.info(f"Initializing chunking engine on device: {self.device}")

        # Initialize models
        self._init_models()

        # LangChain text splitter for recursive chunking
        if LANGCHAIN_AVAILABLE:
            self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=512,
                chunk_overlap=100,
                length_function=len,
                is_separator_regex=False,
            )

    def _init_models(self):
        """Initialize models for semantic and propositional chunking"""
        # Initialize semantic chunking model (GTE-Large)
        try:
            self.semantic_tokenizer = AutoTokenizer.from_pretrained("Alibaba-NLP/gte-large-en-v1.5")
            self.semantic_model = AutoModel.from_pretrained("Alibaba-NLP/gte-large-en-v1.5", trust_remote_code=True)
            self.semantic_model.to(self.device)
            logger.info("Loaded GTE-Large model for semantic chunking")
        except Exception as e:
            logger.error(f"Failed to load semantic chunking model: {e}")
            self.semantic_tokenizer = None
            self.semantic_model = None

        # Initialize propositional chunking - T5 model will be loaded on first use
        self.prop_tokenizer = None
        self.prop_model = None
        self.prop_fallback_available = True

        # Propositionizer model will be loaded on-demand
        # to avoid unnecessary memory usage if propositional chunking is not used
        logger.info(f"Propositionizer model for propositional chunking will be loaded on-demand: {self.propositionizer_model}")

    def _do_chunk(self, document: Document, method: str) -> List[Chunk]:
        """Dispatch to the appropriate chunking method"""
        if method == 'recursive':
            return self._recursive_chunk(document)
        elif method == 'semantic':
            return self._semantic_chunk(document)
        elif method == 'propositional':
            return self._propositional_chunk(document)
        else:
            return []

    def chunk_document(self, document: Document, methods: List[str]) -> Dict[str, List[Chunk]]:
        """Chunk document using specified methods.

        Matches notebook behavior: when the document has page_contents,
        chunking is performed per-page so that each chunk preserves its
        source page_number and chunks never span page boundaries.
        """
        results = {}

        for method in methods:
            if method not in self.METHODS:
                logger.warning(f"Unknown chunking method: {method}")
                continue

            logger.info(f"Chunking document {document.filename} using {method}")

            try:
                if document.page_contents:
                    # Per-page chunking (matches notebook behavior)
                    all_chunks = []
                    global_index = 0
                    for page_data in document.page_contents:
                        page_content = page_data.get('content', '')
                        page_number = page_data.get('page_number')
                        if not page_content or len(page_content.strip()) < 10:
                            continue
                        # Create a temporary page-level Document for chunking
                        page_doc = Document(
                            id=document.id,
                            filename=document.filename,
                            content=page_content,
                            metadata=document.metadata,
                            source=document.source,
                            processed_at=document.processed_at,
                            workflow_id=document.workflow_id
                        )
                        page_chunks = self._do_chunk(page_doc, method)
                        # Assign page_number and re-index globally
                        for chunk in page_chunks:
                            chunk.page_number = page_number
                            chunk.chunk_id = f"{document.id}_{method}_{global_index}"
                            chunk.metadata['chunk_index'] = global_index
                            global_index += 1
                        all_chunks.extend(page_chunks)
                    results[method] = all_chunks
                    logger.info(f"Created {len(all_chunks)} chunks using {method} (per-page)")
                else:
                    # Whole-document chunking (for PubMed docs without pages)
                    chunks = self._do_chunk(document, method)
                    results[method] = chunks
                    logger.info(f"Created {len(chunks)} chunks using {method}")

            except Exception as e:
                logger.error(f"Error in {method} chunking: {e}")
                results[method] = []

        return results

    def _recursive_chunk(self, document: Document) -> List[Chunk]:
        """Recursive text splitting using LangChain"""
        if not LANGCHAIN_AVAILABLE:
            logger.warning("LangChain not available, using internal recursive chunking fallback")
            return self._fallback_recursive_chunk(document)

        try:
            # Validate input
            if not document.content or len(document.content.strip()) < 10:
                logger.warning("Document content too short for recursive chunking")
                return []

            # Split text into chunks
            texts = self.text_splitter.split_text(document.content)
            
            # Validate splitting results
            if not texts or len(texts) == 0:
                logger.warning("Recursive chunking produced no chunks")
                return self._fallback_recursive_chunk(document)
            
            # Check if splitting actually occurred
            if len(texts) == 1 and len(texts[0]) == len(document.content):
                logger.warning("Recursive chunking did not split the document - content may be too short")
                # Still return the single chunk but with a warning

            chunks = []
            for i, text in enumerate(texts):
                # Validate chunk content
                if not text or len(text.strip()) < 5:
                    logger.warning(f"Skipping empty or too short chunk {i}")
                    continue
                    
                # Generate globally unique chunk ID: {document_id}_{method}_{index}
                chunk_id = f"{document.id}_recursive_{i}"

                chunk = Chunk(
                    chunk_id=chunk_id,
                    document_id=document.id,
                    document_name=document.filename,
                    page_number=None,  # Recursive doesn't preserve page info
                    content=text,
                    method='recursive',
                    metadata={
                        'chunk_index': i,
                        'chunk_size': len(text),
                        'method_config': self.METHODS['recursive'],
                        'total_chunks': len(texts),
                        'original_length': len(document.content)
                    },
                    created_at=datetime.now().isoformat(),
                    workflow_id=getattr(document, 'workflow_id', None)
                )
                chunks.append(chunk)

            logger.info(f"Recursive chunking: {len(document.content)} chars -> {len(chunks)} chunks")
            return chunks
            
        except Exception as e:
            logger.error(f"Recursive chunking failed: {e}")
            return self._fallback_recursive_chunk(document)

    def _fallback_recursive_chunk(self, document: Document) -> List[Chunk]:
        """
        Fallback implementation for recursive chunking when LangChain is unavailable.
        Mimics fixed-size chunking with overlap to maintain similar behaviour.
        """
        try:
            text = document.content or ""
            if len(text.strip()) < 10:
                logger.warning("Fallback recursive chunking skipped – content too short")
                return []

            config = self.METHODS['recursive']
            chunk_size = config.get('chunk_size', 512)
            chunk_overlap = config.get('chunk_overlap', 100)
            step = max(chunk_size - chunk_overlap, 1)

            chunks = []
            index = 0

            for start in range(0, len(text), step):
                end = min(start + chunk_size, len(text))
                chunk_text = text[start:end]
                if len(chunk_text.strip()) < 5:
                    continue

                chunk = Chunk(
                    chunk_id=f"{document.id}_recursive_{index}",
                    document_id=document.id,
                    document_name=document.filename,
                    page_number=None,
                    content=chunk_text,
                    method='recursive',
                    metadata={
                        'chunk_index': index,
                        'chunk_size': len(chunk_text),
                        'method_config': config,
                        'total_chunks': None,  # Set below once known
                        'original_length': len(text),
                        'fallback_used': True
                    },
                    created_at=datetime.now().isoformat(),
                    workflow_id=getattr(document, 'workflow_id', None)
                )
                chunks.append(chunk)
                index += 1

                if end == len(text):
                    break

            total = len(chunks)
            for chunk in chunks:
                chunk.metadata['total_chunks'] = total

            logger.info(f"Fallback recursive chunking: {len(text)} chars -> {total} chunks")
            return chunks
        except Exception as e:
            logger.error(f"Fallback recursive chunking failed: {e}")
            return []

    def _semantic_chunk(self, document: Document) -> List[Chunk]:
        """Semantic chunking based on sentence embeddings and similarity (optimized)"""
        if not self.semantic_model or not self.semantic_tokenizer:
            logger.error("Semantic chunking model not available")
            return []

        try:
            # Validate input
            if not document.content or len(document.content.strip()) < 10:
                logger.warning("Document content too short for semantic chunking")
                return []

            # Split into sentences
            sentences = self._split_sentences(document.content)
            logger.info(f"Semantic chunking: split into {len(sentences)} sentences")
            
            if len(sentences) < 2:
                # If too few sentences, return as single chunk
                logger.info("Too few sentences for semantic chunking, returning single chunk")
                # Generate globally unique chunk ID: {document_id}_{method}_{index}
                chunk_id = f"{document.id}_semantic_0"
                return [Chunk(
                    chunk_id=chunk_id,
                    document_id=document.id,
                    document_name=document.filename,
                    page_number=None,
                    content=document.content,
                    method='semantic',
                    metadata={'chunk_index': 0, 'sentence_count': len(sentences)},
                    created_at=datetime.now().isoformat()
                )]

            # Process all sentences - no limit for complete document processing
            logger.info(f"Processing all {len(sentences)} sentences for semantic chunking")

            # Combine adjacent sentences for context (now optimized)
            combined_sentences = self._combine_sentences(sentences)

            # Generate embeddings with batching
            logger.info("Generating embeddings...")
            embeddings = self._generate_embeddings(combined_sentences)
            
            if embeddings.size == 0:
                logger.error("Failed to generate embeddings")
                return []

            # Calculate distances between consecutive embeddings
            logger.info("Calculating semantic distances...")
            distances = self._calculate_cosine_distances(embeddings)

            # Find breakpoints based on 80th percentile threshold
            breakpoint_threshold = np.percentile(distances, 80)
            breakpoint_indices = [i for i, dist in enumerate(distances) if dist > breakpoint_threshold]
            logger.info(f"Found {len(breakpoint_indices)} breakpoints at threshold {breakpoint_threshold:.3f}")

            # Create chunks based on breakpoints
            chunks = []
            start_index = 0

            for i, breakpoint in enumerate(breakpoint_indices):
                chunk_sentences = sentences[start_index:breakpoint+1]
                chunk_text = ' '.join(chunk_sentences)

                # Generate globally unique chunk ID: {document_id}_{method}_{index}
                chunk_id = f"{document.id}_semantic_{i}"

                chunk = Chunk(
                    chunk_id=chunk_id,
                    document_id=document.id,
                    document_name=document.filename,
                    page_number=None,
                    content=chunk_text,
                    method='semantic',
                    metadata={
                        'chunk_index': i,
                        'sentence_count': len(chunk_sentences),
                        'breakpoint_distance': distances[breakpoint] if breakpoint < len(distances) else 0,
                        'total_sentences': len(sentences)
                    },
                    created_at=datetime.now().isoformat(),
                    workflow_id=getattr(document, 'workflow_id', None)
                )
                chunks.append(chunk)
                start_index = breakpoint + 1

            # Add final chunk if there are remaining sentences
            if start_index < len(sentences):
                chunk_sentences = sentences[start_index:]
                chunk_text = ' '.join(chunk_sentences)

                # Generate globally unique chunk ID: {document_id}_{method}_{index}
                chunk_id = f"{document.id}_semantic_{len(chunks)}"

                chunk = Chunk(
                    chunk_id=chunk_id,
                    document_id=document.id,
                    document_name=document.filename,
                    page_number=None,
                    content=chunk_text,
                    method='semantic',
                    metadata={
                        'chunk_index': len(chunks),
                        'sentence_count': len(chunk_sentences),
                        'is_final_chunk': True,
                        'total_sentences': len(sentences)
                    },
                    created_at=datetime.now().isoformat(),
                    workflow_id=getattr(document, 'workflow_id', None)
                )
                chunks.append(chunk)

            logger.info(f"Semantic chunking: {len(sentences)} sentences -> {len(chunks)} chunks")
            
            # Memory cleanup: free large arrays after chunks are created
            del embeddings
            del distances
            del combined_sentences
            gc.collect()
            # Clear GPU caches if using CUDA/MPS
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                torch.mps.empty_cache()
            
            return chunks

        except Exception as e:
            logger.error(f"Semantic chunking failed: {e}")
            # Cleanup in error path as well
            if 'embeddings' in locals():
                del embeddings
            if 'distances' in locals():
                del distances
            if 'combined_sentences' in locals():
                del combined_sentences
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                torch.mps.empty_cache()
            return []

    def _propositional_chunk(self, document: Document) -> List[Chunk]:
        """Propositional chunking using fine-tuned propositionizer model

        Uses chentong00/propositionizer-wiki-flan-t5-large by default, which is specifically
        fine-tuned to extract atomic propositions from text and output them as JSON.
        """
        logger.info(f"Using propositionizer model: {self.propositionizer_model}")
        return self._propositional_chunk_propositionizer(document)

    def _propositional_chunk_propositionizer(self, document: Document) -> List[Chunk]:
        """
        Propositional chunking using the fine-tuned propositionizer model.

        This implementation uses chentong00/propositionizer-wiki-flan-t5-large which was
        specifically fine-tuned to extract atomic propositions from text. The model outputs
        propositions in JSON format, making parsing more reliable than prompt-based approaches.

        Based on: codes/september-refinement/0_preprocessing_and_chunking.ipynb
        """
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            import json_repair

            logger.info(f"🔄 Propositionizer chunking for {document.filename}")
            start_time = time.time()

            text = document.content
            if not text or not text.strip():
                return []

            # Get model name from instance attribute
            model_name = self.propositionizer_model
            device = self.device

            # Load model and tokenizer (with caching for performance)
            if not hasattr(self, '_propositionizer_model') or not hasattr(self, '_propositionizer_tokenizer'):
                logger.info(f"Loading propositionizer model: {model_name}")
                self._propositionizer_tokenizer = AutoTokenizer.from_pretrained(model_name)
                self._propositionizer_model = AutoModelForSeq2SeqLM.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
                ).to(device)
                self._propositionizer_model.eval()
                logger.info(f"Propositionizer model loaded successfully on {device}")

            chunks = []
            chunk_index = 0

            # Split text into sentences for processing
            sentences = self._split_sentences(text)
            logger.info(f"Processing {len(sentences)} sentences for proposition extraction")

            # Process sentences - the propositionizer works best with sentence-level input
            all_propositions = []
            error_count = 0

            for i, sentence in enumerate(sentences):
                sentence = sentence.strip()

                # Skip very short sentences
                if len(sentence) < 10:
                    continue

                # Check token length to avoid exceeding model limits
                try:
                    # Get actual token count without creating tensors (avoids the warning)
                    token_ids = self._propositionizer_tokenizer.encode(sentence, add_special_tokens=True)

                    if len(token_ids) > 400:
                        # For long sentences, split using recursive chunking and process each part
                        logger.debug(f"Long sentence detected ({len(token_ids)} tokens), splitting...")
                        if LANGCHAIN_AVAILABLE:
                            sub_chunks = self.text_splitter.split_text(sentence)
                            for sub_chunk in sub_chunks:
                                if len(sub_chunk.strip()) > 10:
                                    props = self._extract_propositions_from_text(sub_chunk)
                                    if props:
                                        all_propositions.extend(props)
                        continue
                except Exception as e:
                    logger.debug(f"Token check failed: {e}")

                # Extract propositions from sentence
                props = self._extract_propositions_from_text(sentence)
                if props:
                    all_propositions.extend(props)
                else:
                    error_count += 1

                # Memory cleanup every 50 sentences
                if i > 0 and i % 50 == 0:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                    logger.debug(f"Processed {i}/{len(sentences)} sentences, {len(all_propositions)} propositions extracted")

            # Create chunks from propositions (accept all non-empty, matching notebook)
            for prop in all_propositions:
                if isinstance(prop, str) and len(prop.strip()) > 0:
                    # Generate globally unique chunk ID: {document_id}_{method}_{index}
                    chunk_id = f"{document.id}_propositional_{chunk_index}"

                    chunk = Chunk(
                        chunk_id=chunk_id,
                        document_id=document.id,
                        document_name=document.filename,
                        page_number=None,
                        content=prop.strip(),
                        method='propositional',
                        metadata={ 
                            'chunk_index': chunk_index,
                            'model': model_name,
                            'is_propositionizer': True,
                            'original_length': len(prop),
                            'processing_time_ms': 0  # Will be updated below
                        },
                        created_at=datetime.now().isoformat(),
                        workflow_id=getattr(document, 'workflow_id', None)
                    )
                    chunks.append(chunk)
                    chunk_index += 1

            # Update processing time
            processing_time = time.time() - start_time
            for chunk in chunks:
                chunk.metadata['processing_time_ms'] = round(processing_time * 1000, 2)

            if not chunks:
                logger.warning("Propositionizer produced no propositions; using fallback sentence-based chunks")
                # Memory cleanup before returning
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                return self._propositional_chunk_fallback(document)

            logger.info(f"✅ Generated {len(chunks)} propositional chunks in {processing_time:.3f}s using propositionizer")
            logger.info(f"   Sentences processed: {len(sentences)}, Errors: {error_count}")

            # Memory cleanup
            del all_propositions
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                torch.mps.empty_cache()

            return chunks

        except Exception as e:
            logger.error(f"Propositionizer chunking failed: {e}")
            # Memory cleanup in error path
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                torch.mps.empty_cache()
            # Fallback to sentence-based chunking
            return self._propositional_chunk_fallback(document)

    def _extract_propositions_from_text(self, input_text: str) -> List[str]:
        """
        Extract propositions from text using the propositionizer model.

        Matches notebook: tokenizer(input_text, return_tensors="pt").input_ids
        then model.generate(input_ids, max_new_tokens=1024)

        Args:
            input_text: Text to extract propositions from

        Returns:
            List of proposition strings
        """
        try:
            import json_repair

            # Tokenize and generate (matching notebook — no max_length/truncation)
            input_ids = self._propositionizer_tokenizer(
                input_text,
                return_tensors="pt"
            ).input_ids.to(self.device)

            with torch.no_grad():
                outputs = self._propositionizer_model.generate(
                    input_ids,
                    max_new_tokens=1024
                )

            # Decode output
            output_text = self._propositionizer_tokenizer.decode(
                outputs[0],
                skip_special_tokens=True
            )

            # Parse JSON output - the propositionizer outputs a JSON list
            try:
                prop_list = json_repair.loads(output_text)
                if prop_list and isinstance(prop_list, list):
                    # Accept all non-empty propositions (matches notebook: len > 0)
                    return [p for p in prop_list if isinstance(p, str) and len(p.strip()) > 0]
                else:
                    return []
            except Exception as e:
                logger.debug(f"Failed to parse propositionizer output as JSON: {e}")
                return []

        except Exception as e:
            logger.debug(f"Proposition extraction failed for text: {e}")
            return []

    def _propositional_chunk_t5(self, document: Document) -> List[Chunk]:
        """
        Propositional chunking using T5-based model with proper SentencePiece tokenizer.
        Uses google/flan-t5-base for better instruction following and proposition generation.
        """
        try:
            from transformers import T5Tokenizer, T5ForConditionalGeneration
            import json_repair

            logger.info(f"🔄 T5-based propositional chunking for {document.filename}")
            start_time = time.time()

            text = document.content
            if not text or not text.strip():
                return []

            # Initialize T5 model with SentencePiece tokenizer
            # Using smaller model by default for better performance, can be changed to flan-t5-base for better quality
            model_name = getattr(self, 't5_model_name', "google/flan-t5-small")
            device = "cuda" if torch.cuda.is_available() else "cpu"

            # Load model and tokenizer (with caching for performance)
            if not hasattr(self, '_t5_model') or not hasattr(self, '_t5_tokenizer'):
                logger.info(f"Loading T5 model: {model_name}")
                self._t5_tokenizer = T5Tokenizer.from_pretrained(model_name)
                self._t5_model = T5ForConditionalGeneration.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
                ).to(device)
                self._t5_model.eval()
                logger.info(f"T5 model loaded successfully on {device}")

            chunks = []
            chunk_index = 0

            # Split text into manageable segments for T5 processing
            sentences = self._split_sentences(text)

            # Process in batches for efficiency
            batch_size = 4 if torch.cuda.is_available() else 1
            all_propositions = []

            for i in range(0, len(sentences), batch_size):
                batch = sentences[i:i+batch_size]

                # Create prompts for proposition extraction
                prompts = []
                for sentence in batch:
                    if len(sentence.strip()) < 10:
                        continue
                    prompt = f"Extract propositions from this text. Each proposition should be a single fact or statement: {sentence}"
                    prompts.append(prompt)

                if not prompts:
                    continue

                # Tokenize and generate
                inputs = self._t5_tokenizer(
                    prompts,
                    max_length=512,
                    truncation=True,
                    padding=True,
                    return_tensors="pt"
                ).to(device)

                with torch.no_grad():
                    outputs = self._t5_model.generate(
                        **inputs,
                        max_length=256,
                        num_beams=2,
                        temperature=0.7,
                        do_sample=False
                    )

                # Decode outputs
                for output in outputs:
                    decoded = self._t5_tokenizer.decode(output, skip_special_tokens=True)

                    # Parse the output - Flan-T5 typically returns plain text propositions
                    # Split by periods or semicolons to get individual propositions
                    propositions = []
                    for prop in decoded.split('.'):
                        prop = prop.strip()
                        if prop and len(prop) > 15:
                            propositions.append(prop)

                    all_propositions.extend(propositions)
                
                # Memory cleanup after each batch
                del inputs
                del outputs
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                    torch.mps.empty_cache()

            # Create chunks from propositions
            for prop in all_propositions:
                if prop and len(prop.strip()) >= 15:
                    # Generate globally unique chunk ID: {document_id}_{method}_{index}
                    chunk_id = f"{document.id}_propositional_{chunk_index}"

                    chunk = Chunk(
                        chunk_id=chunk_id,
                        document_id=document.id,
                        document_name=document.filename,
                        page_number=None,
                        content=prop.strip(),
                        method='propositional',
                        metadata={
                            'chunk_index': chunk_index,
                            'model': model_name,
                            'is_t5_generated': True,
                            'original_length': len(prop),
                            'processing_time_ms': 0  # Will be updated below
                        },
                        created_at=datetime.now().isoformat(),
                        workflow_id=getattr(document, 'workflow_id', None)
                    )
                    chunks.append(chunk)
                    chunk_index += 1

            # Update processing time
            processing_time = time.time() - start_time
            for chunk in chunks:
                chunk.metadata['processing_time_ms'] = round(processing_time * 1000, 2)

            if not chunks:
                logger.warning("T5 propositional chunker produced no propositions; using fallback sentence-based chunks")
                # Memory cleanup before returning
                if 'all_propositions' in locals():
                    del all_propositions
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                return self._propositional_chunk_fallback(document)

            logger.info(f"✅ Generated {len(chunks)} propositional chunks in {processing_time:.3f}s using T5 model")
            
            # Memory cleanup: free batch processing data
            del all_propositions
            if 'outputs' in locals():
                del outputs
            if 'inputs' in locals():
                del inputs
            gc.collect()
            # Clear GPU caches if using CUDA/MPS
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                torch.mps.empty_cache()
            
            return chunks

        except Exception as e:
            logger.error(f"T5 propositional chunking failed: {e}")
            # Memory cleanup in error path
            if 'all_propositions' in locals():
                del all_propositions
            if 'outputs' in locals():
                del outputs
            if 'inputs' in locals():
                del inputs
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                torch.mps.empty_cache()
            # Fallback to sentence-based chunking
            return self._propositional_chunk_fallback(document)

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences using enhanced preprocessing"""
        try:
            from .enhanced_preprocessing import enhanced_preprocessor
        except ImportError:
            try:
                from ...infrastructure.parsing.enhanced_preprocessing import enhanced_preprocessor
            except ImportError:
                from app.infrastructure.parsing.enhanced_preprocessing import enhanced_preprocessor
        
        # Use the enhanced preprocessor for sentence splitting
        return enhanced_preprocessor.split_sentences_spacy(text)

    def _combine_sentences(self, sentences: List[str]) -> List[str]:
        """
        Combine each sentence with its neighbors for context.

        Creates a buffer by combining each sentence with its previous and next sentence
        to improve semantic boundary detection through contextual embeddings.

        Args:
            sentences: List of sentences to combine

        Returns:
            List of combined sentences with neighboring context
        """
        combined = []
        for i in range(len(sentences)):
            # Combine with previous and next sentence for better context
            combined_sentence = sentences[i]
            if i > 0:
                combined_sentence = sentences[i-1] + ' ' + combined_sentence
            if i < len(sentences) - 1:
                combined_sentence += ' ' + sentences[i+1]
            combined.append(combined_sentence)

        return combined

    def _generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings using semantic model with batching for performance"""
        try:
            # Process in batches to avoid memory issues and improve performance
            batch_size = 8  # Smaller batch size for CPU processing
            all_embeddings = []
            
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                
                # Tokenize input texts (no max_length — matches notebook)
                inputs = self.semantic_tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    return_tensors="pt"
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                # Generate embeddings
                with torch.no_grad():
                    outputs = self.semantic_model(**inputs)

                # Mean pooling across token embeddings
                attention_mask = inputs["attention_mask"]
                token_embeddings = outputs.last_hidden_state
                mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
                sum_embeddings = torch.sum(token_embeddings * mask_expanded, 1)
                sum_mask = mask_expanded.sum(1)
                mean_embeddings = sum_embeddings / sum_mask

                # Convert to numpy and add to results
                batch_embeddings = mean_embeddings.cpu().numpy()
                all_embeddings.append(batch_embeddings)
                
                # Memory cleanup after each batch
                del inputs
                del outputs
                del token_embeddings
                del mask_expanded
                del sum_embeddings
                del sum_mask
                del mean_embeddings
                
                # Clear GPU memory if using CUDA/MPS
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                
                # Force garbage collection every 10 batches for very large documents
                if (i // batch_size) % 10 == 0:
                    gc.collect()

            # Concatenate all batch results incrementally to avoid large memory spike
            if all_embeddings:
                # For very large arrays, concatenate incrementally
                if len(all_embeddings) > 10:
                    # Start with first batch
                    embeddings = all_embeddings[0].copy()
                    all_embeddings = all_embeddings[1:]  # Remove first element
                    gc.collect()
                    
                    # Concatenate remaining batches incrementally
                    for batch_idx, batch_emb in enumerate(all_embeddings):
                        embeddings = np.vstack([embeddings, batch_emb])
                        # Clear memory every 10 concatenations
                        if (batch_idx + 1) % 10 == 0:
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                                torch.mps.empty_cache()
                else:
                    # For small arrays, use standard concatenation
                    embeddings = np.vstack(all_embeddings)
                
                # Final cleanup
                del all_embeddings
                gc.collect()
                
                num_batches = (len(texts) + batch_size - 1) // batch_size
                logger.info(f"Generated embeddings for {len(texts)} sentences in {num_batches} batches")
                return embeddings
            else:
                return np.array([])

        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            # Cleanup in error path
            if 'all_embeddings' in locals():
                del all_embeddings
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                torch.mps.empty_cache()
            return np.array([])

    def _calculate_cosine_distances(self, embeddings: np.ndarray) -> List[float]:
        """Calculate cosine distances between consecutive embeddings"""
        distances = []
        for i in range(len(embeddings) - 1):
            similarity = cosine_similarity([embeddings[i]], [embeddings[i + 1]])[0][0]
            distance = 1 - similarity
            distances.append(distance)
        return distances

    def _check_token_length(self, text: str, max_tokens: int = 400) -> bool:
        """Check if text exceeds token limit for propositionizer"""
        try:
            tokens = self.prop_tokenizer.encode(text, return_tensors="pt")
            return len(tokens[0]) <= max_tokens
        except:
            return False

    def _generate_propositions(self, input_text: str) -> List[str]:
        """Generate propositions using propositionizer model"""
        try:
            # Use original propositionizer model
            return self._generate_propositions_with_propositionizer(input_text)
        except Exception as e:
            logger.error(f"Proposition generation failed: {e}")
            return []

    def _generate_propositions_with_propositionizer(self, input_text: str) -> List[str]:
        """Generate propositions using the original propositionizer model"""
        try:
            input_ids = self.prop_tokenizer(input_text, return_tensors="pt").input_ids
            input_ids = input_ids.to(self.device)

            outputs = self.prop_model.generate(input_ids, max_new_tokens=1024)
            outputs = outputs.cpu()

            output_text = self.prop_tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Parse JSON output
            try:
                prop_list = json_repair.loads(output_text)
                if isinstance(prop_list, list):
                    return prop_list
                else:
                    return []
            except:
                logger.debug("Failed to parse propositionizer output as JSON")
                return []

        except Exception as e:
            logger.error(f"Propositionizer model failed: {e}")
            return []


    def _propositional_chunk_fallback(self, document: Document) -> List[Chunk]:
        """Fallback propositional chunking using simple sentence splitting"""
        try:
            logger.info("Using sentence-based fallback for propositional chunking")
            
            # Split into sentences
            sentences = self._split_sentences(document.content)
            
            chunks = []
            chunk_index = 0
            
            for sentence in sentences:
                sentence = sentence.strip()
                
                # Skip very short sentences
                if len(sentence) < 10:
                    continue
                
                # Create a chunk for each sentence as a simple proposition
                # Generate globally unique chunk ID: {document_id}_{method}_{index}
                chunk_id = f"{document.id}_propositional_{chunk_index}"

                chunk = Chunk(
                    chunk_id=chunk_id,
                    document_id=document.id,
                    document_name=document.filename,
                    page_number=None,
                    content=sentence,
                    method='propositional',
                    metadata={
                        'chunk_index': chunk_index,
                        'is_fallback': True,
                        'is_sentence_based': True,
                        'original_length': len(sentence)
                    },
                    created_at=datetime.now().isoformat(),
                    workflow_id=getattr(document, 'workflow_id', None)
                )
                chunks.append(chunk)
                chunk_index += 1
            
            logger.info(f"Generated {len(chunks)} propositional chunks using sentence-based fallback")
            return chunks
            
        except Exception as e:
            logger.error(f"Sentence-based fallback failed: {e}")
            return []

    def save_chunks(self, chunks_dict: Dict[str, List[Chunk]], output_dir: str) -> Dict[str, str]:
        """Save chunks to JSON files"""
        from pathlib import Path

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        saved_files = {}

        for method, chunks in chunks_dict.items():
            # Convert chunks to serializable format matching the expected format
            chunk_data = []
            for chunk in chunks:
                chunk_data.append({
                    'chunk_id': chunk.chunk_id,  # Keep as string to support format: {doc_id}_{method}_{idx}
                    'document_id': chunk.document_id,
                    'document_name': chunk.document_name,
                    'file_path': f"uploads/{chunk.document_name}",  # Add file_path field
                    'content': chunk.content,
                    'chunking_method': chunk.method,  # Use chunking_method instead of method
                    'chunk_type': chunk.method,  # Add chunk_type field
                    'created_at': chunk.created_at
                })

            # Save to file
            filename = f"{method}_chunks.json"
            filepath = output_path / filename

            with open(filepath, 'w', encoding='utf-8') as f:
                # Import the encoder from unified_embeddings
                try:
                    try:
                        from ...infrastructure.embeddings.unified_embeddings import NumpyJSONEncoder
                    except ImportError:
                        try:
                            from app.infrastructure.embeddings.unified_embeddings import NumpyJSONEncoder
                        except ImportError:
                            from .unified_embeddings import NumpyJSONEncoder
                    json.dump(chunk_data, f, indent=2, cls=NumpyJSONEncoder)
                except ImportError:
                    # Fallback if encoder not available
                    json.dump(chunk_data, f, indent=2, default=str)

            saved_files[method] = str(filepath)
            logger.info(f"Saved {len(chunks)} {method} chunks to {filepath}")

        return saved_files
