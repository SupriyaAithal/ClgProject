import os
import json
import hashlib
import time
from datetime import datetime
from typing import List, Dict, Optional, Tuple
import chromadb
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForSeq2SeqLM
import pymupdf4llm
import fitz
import spacy
from unidecode import unidecode
import re
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
import json_repair
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Warning: spaCy English model not found. Please install with: python -m spacy download en_core_web_sm")
    nlp = None

class DocumentManager:
    """
    Manages incremental document updates in ChromaDB vector database.
    Supports adding new documents, removing outdated ones, and updating existing documents
    without full corpus reprocessing.
    """
    
    def __init__(self, chroma_db_path: str = None, embedding_model_name: str = "Alibaba-NLP/gte-large-en-v1.5", output_chunks_path: str = None):
        # More robust path resolution
        if chroma_db_path is None:
            # Try to find the chroma directory relative to the current file
            current_dir = os.path.dirname(os.path.abspath(__file__))  # app/backend/
            # Go up one level to app/ and then to chroma/
            chroma_db_path = os.path.abspath(os.path.join(current_dir, '..', 'chroma'))
            #print(f"Debug: Auto-detected chroma_db_path: {chroma_db_path}")
        else:
            print(f"Using provided chroma_db_path: {chroma_db_path}")
        
        self.chroma_db_path = chroma_db_path
        #print(f"Debug: Final chroma_db_path: {self.chroma_db_path}")
        
        # Set up output chunks path (same format as Jupyter notebook)
        if output_chunks_path is None:
            # Default to output/chunks/ directory relative to project root
            current_dir = os.path.dirname(os.path.abspath(__file__))  # app/backend/
            # Go up two levels to project root and then to output/chunks/
            output_chunks_path = os.path.abspath(os.path.join(current_dir, '..', '..', 'output', 'chunks'))
        
        self.output_chunks_path = output_chunks_path
        print(f"Chunks will be saved to: {self.output_chunks_path}")
        
        # Ensure the output chunks directory exists
        os.makedirs(self.output_chunks_path, exist_ok=True)
        
        self.client = chromadb.PersistentClient(path=self.chroma_db_path)
        self.embedding_model_name = embedding_model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize models
        self._initialize_models()
        
        # Document metadata storage - ensure directory exists
        self.metadata_file = os.path.join(self.chroma_db_path, "document_metadata.json")
        print(f"Metadata file path: {self.metadata_file}")
        
        # Ensure the chroma directory exists
        os.makedirs(self.chroma_db_path, exist_ok=True)
        #print(f"Debug: ChromaDB directory created/verified: {self.chroma_db_path}")
        
        self.document_metadata = self._load_metadata()
        print(f"Loaded {len(self.document_metadata)} documents from metadata")
        
        # Chunk types supported
        self.chunk_types = ["recursive", "semantical", "propositional"]
        
        # Text splitter for recursive chunking
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=512,
            chunk_overlap=100,
            length_function=len,
            is_separator_regex=False,
        )
    
    def _initialize_models(self):
        """Initialize embedding and processing models."""
        print("Initializing models...")
        
        try:
            # Main embedding model
            self.embedding_model = AutoModel.from_pretrained(
                self.embedding_model_name, 
                trust_remote_code=True, 
                cache_dir="./embedding_models/hub"
            ).to(self.device)
            self.embedding_tokenizer = AutoTokenizer.from_pretrained(self.embedding_model_name)
            
            # Sentence transformer for semantic chunking
            self.sentence_transformer = SentenceTransformer(
                self.embedding_model_name, 
                trust_remote_code=True
            )
            
            print("Main embedding models loaded successfully.")
        except Exception as e:
            print(f"Error loading embedding models: {e}")
            raise
        
        # Propositionizer model for propositional chunking
        try:
            propositionizer_model = "chentong00/propositionizer-wiki-flan-t5-large"
            self.propositionizer_tokenizer = AutoTokenizer.from_pretrained(propositionizer_model)
            self.propositionizer_model = AutoModelForSeq2SeqLM.from_pretrained(propositionizer_model).to(self.device)
            print("Propositionizer model loaded successfully.")
        except Exception as e:
            print(f"Warning: Could not load propositionizer model: {e}")
            self.propositionizer_model = None
            self.propositionizer_tokenizer = None
        
        print("Model initialization complete.")
    
    def _load_metadata(self) -> Dict:
        """Load document metadata from file."""
        if os.path.exists(self.metadata_file):
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_metadata(self):
        """Save document metadata to file."""
        print(f"Debug: Saving metadata to: {self.metadata_file}")
        print(f"Debug: Metadata contains {len(self.document_metadata)} documents")
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(self.metadata_file), exist_ok=True)
        
        # Save the metadata
        with open(self.metadata_file, 'w') as f:
            json.dump(self.document_metadata, f, indent=2)
        
        print(f"Debug: Metadata saved successfully to {self.metadata_file}")
        # Verify the file was created
        if os.path.exists(self.metadata_file):
            print(f"Debug: Metadata file verified to exist")
        else:
            print(f"Debug: WARNING - Metadata file does not exist after saving!")
    
    def _calculate_file_hash(self, file_path: str) -> str:
        """Calculate MD5 hash of a file for change detection."""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    
    def _get_collection_name(self, embedding_model: str, chunk_type: str) -> str:
        """Generate collection name for given model and chunk type."""
        model_name = embedding_model.lower()
        model_name = re.sub(r'[^a-zA-Z0-9]', '_', model_name)
        return f"{model_name}_{chunk_type}"
    
    def _preprocess_text(self, text: str) -> Dict[str, any]:
        """
        Comprehensive text preprocessing with detailed reporting.
        
        Args:
            text: Raw text content
            
        Returns:
            Dictionary containing processed text and preprocessing statistics
        """
        original_length = len(text)
        preprocessing_stats = {
            "original_length": original_length,
            "steps_applied": [],
            "characters_removed": 0,
            "lines_fixed": 0,
            "citations_removed": 0
        }
        
        # Step 1: Convert to ASCII and handle special characters
        text_before = text
        text = unidecode(text)
        if text != text_before:
            preprocessing_stats["steps_applied"].append("ascii_conversion")
            preprocessing_stats["characters_removed"] += len(text_before) - len(text)
        
        # Step 2: Fix broken lines (merge single newlines within paragraphs)
        paragraphs = text.split('\n\n')
        processed_paragraphs = []
        lines_fixed = 0
        
        for para in paragraphs:
            if '\n' in para:
                lines_fixed += para.count('\n')
                processed_para = para.replace('\n', ' ')
                processed_paragraphs.append(processed_para)
            else:
                processed_paragraphs.append(para)
        
        text = '\n\n'.join(processed_paragraphs)
        if lines_fixed > 0:
            preprocessing_stats["steps_applied"].append("line_break_fixing")
            preprocessing_stats["lines_fixed"] = lines_fixed
        
        # Step 3: Remove academic citations
        text_before_citations = text
        citation_pattern = r'\s*\[\d+(?:-\d+)?(?:,\s?\d+)*\]\s*'
        citations_found = len(re.findall(citation_pattern, text))
        text = re.sub(citation_pattern, ' ', text)  # Replace with single space instead of empty string
        
        if citations_found > 0:
            preprocessing_stats["steps_applied"].append("citation_removal")
            preprocessing_stats["citations_removed"] = citations_found
        
        # Step 4: Normalize whitespace
        text_before_whitespace = text
        text = re.sub(r'\s{2,}', ' ', text)  # Multiple spaces to single space
        text = re.sub(r'([.,!?])([^\s])', r'\1 \2', text)  # Add space after punctuation
        
        if text != text_before_whitespace:
            preprocessing_stats["steps_applied"].append("whitespace_normalization")
        
        # Step 5: Clean up and trim
        text = text.strip()
        
        # Step 6: Additional quality checks
        preprocessing_stats["processed_length"] = len(text)
        preprocessing_stats["length_reduction"] = original_length - len(text)
        preprocessing_stats["word_count"] = len(text.split())
        preprocessing_stats["sentence_count"] = len(re.findall(r'[.!?]+', text))
        preprocessing_stats["paragraph_count"] = len([p for p in text.split('\n\n') if p.strip()])
        
        # Step 7: Content quality assessment
        if len(text.strip()) == 0:
            preprocessing_stats["quality_issues"] = ["empty_content"]
        elif len(text.split()) < 5:
            preprocessing_stats["quality_issues"] = ["very_short_content"]
        else:
            preprocessing_stats["quality_issues"] = []
        
        return {
            "text": text,
            "stats": preprocessing_stats
        }
    
    def _split_sentences_spacy(self, text: str) -> List[str]:
        """Split text into sentences using spaCy."""
        if nlp is None:
            # Fallback to simple sentence splitting
            return [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
        
        doc = nlp(text)
        return [sent.text for sent in doc.sents]
    
    def _generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for list of texts."""
        embeddings_list = []
        
        for text in tqdm(texts, desc="Generating embeddings"):
            inputs = self.embedding_tokenizer([text], padding=True, truncation=True, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                outputs = self.embedding_model(**inputs)
            
            # Use pooler output if available, otherwise mean pooling
            if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
                embedding = outputs.pooler_output
            else:
                token_embeddings = outputs.last_hidden_state
                attention_mask = inputs['attention_mask']
                mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size())
                sum_embeddings = torch.sum(token_embeddings * mask_expanded, 1)
                sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
                embedding = sum_embeddings / sum_mask
            
            embedding = embedding / embedding.norm(dim=1, keepdim=True)
            embeddings_list.append(embedding.cpu().numpy())
        
        return np.vstack(embeddings_list)
    
    def _create_recursive_chunks(self, content: str, doc_name: str, page_number: int, base_chunk_id: int) -> List[Dict]:
        """Create recursive chunks from content."""
        chunks = []
        splitted_texts = self.text_splitter.split_text(content)
        
        for i, text in enumerate(splitted_texts):
            chunks.append({
                "chunk_id": base_chunk_id + i,
                "document_name": doc_name,
                "page_number": page_number,
                "content": text
            })
        
        return chunks
    
    def _create_semantic_chunks(self, content: str, doc_name: str, page_number: int, base_chunk_id: int) -> List[Dict]:
        """Create semantic chunks from content."""
        chunks = []
        
        # Split into sentences
        sentences = self._split_sentences_spacy(content)
        if len(sentences) < 2:
            return [{
                "chunk_id": base_chunk_id,
                "document_name": doc_name,
                "page_number": page_number,
                "content": content
            }]
        
        # Combine adjacent sentences for context
        combined_sentences = []
        for i in range(len(sentences)):
            combined_sentence = sentences[i]
            if i > 0:
                combined_sentence = sentences[i-1] + ' ' + combined_sentence
            if i < len(sentences) - 1:
                combined_sentence += ' ' + sentences[i+1]
            combined_sentences.append(combined_sentence)
        
        # Generate embeddings
        embeddings = self.sentence_transformer.encode(combined_sentences)
        
        # Calculate cosine distances
        distances = []
        for i in range(len(embeddings) - 1):
            similarity = cosine_similarity([embeddings[i]], [embeddings[i + 1]])[0][0]
            distance = 1 - similarity
            distances.append(distance)
        
        # Find breakpoints
        breakpoint_threshold = np.percentile(distances, 80)
        indices_above_thresh = [i for i, distance in enumerate(distances) if distance > breakpoint_threshold]
        
        # Create chunks
        start_index = 0
        chunk_index = 0
        
        for index in indices_above_thresh:
            chunk_content = ' '.join(sentences[start_index:index+1])
            chunks.append({
                "chunk_id": base_chunk_id + chunk_index,
                "document_name": doc_name,
                "page_number": page_number,
                "content": chunk_content
            })
            start_index = index + 1
            chunk_index += 1
        
        # Add remaining sentences
        if start_index < len(sentences):
            chunk_content = ' '.join(sentences[start_index:])
            chunks.append({
                "chunk_id": base_chunk_id + chunk_index,
                "document_name": doc_name,
                "page_number": page_number,
                "content": chunk_content
            })
        
        return chunks
    
    def _create_propositional_chunks(self, content: str, doc_name: str, page_number: int, base_chunk_id: int) -> List[Dict]:
        """Create propositional chunks from content."""
        if not self.propositionizer_model:
            print("Warning: Propositionizer model not available, falling back to recursive chunking")
            return self._create_recursive_chunks(content, doc_name, page_number, base_chunk_id)
        
        chunks = []
        sentences = self._split_sentences_spacy(content)
        chunk_index = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 10:
                continue
            
            try:
                # Check token length
                tokens = self.propositionizer_tokenizer.encode(sentence, return_tensors="pt")
                if len(tokens[0]) <= 400:
                    # Generate propositions
                    input_ids = self.propositionizer_tokenizer(sentence, return_tensors="pt").input_ids
                    outputs = self.propositionizer_model.generate(input_ids.to(self.device), max_new_tokens=1024).cpu()
                    output_text = self.propositionizer_tokenizer.decode(outputs[0], skip_special_tokens=True)
                    
                    try:
                        propositions = json_repair.loads(output_text)
                        if propositions and isinstance(propositions, list):
                            for prop in propositions:
                                if isinstance(prop, str) and len(prop.strip()) > 0:
                                    chunks.append({
                                        "chunk_id": base_chunk_id + chunk_index,
                                        "document_name": doc_name,
                                        "page_number": page_number,
                                        "content": prop.strip()
                                    })
                                    chunk_index += 1
                        else:
                            # Fall back to sentence if propositions failed
                            chunks.append({
                                "chunk_id": base_chunk_id + chunk_index,
                                "document_name": doc_name,
                                "page_number": page_number,
                                "content": sentence
                            })
                            chunk_index += 1
                    except:
                        # Fall back to sentence if JSON parsing failed
                        chunks.append({
                            "chunk_id": base_chunk_id + chunk_index,
                            "document_name": doc_name,
                            "page_number": page_number,
                            "content": sentence
                        })
                        chunk_index += 1
                else:
                    # Fall back to recursive splitting for long sentences
                    sub_chunks = self.text_splitter.split_text(sentence)
                    for sub_chunk in sub_chunks:
                        chunks.append({
                            "chunk_id": base_chunk_id + chunk_index,
                            "document_name": doc_name,
                            "page_number": page_number,
                            "content": sub_chunk.strip()
                        })
                        chunk_index += 1
            except Exception as e:
                print(f"Error processing sentence for propositions: {e}")
                # Fall back to adding the sentence as-is
                chunks.append({
                    "chunk_id": base_chunk_id + chunk_index,
                    "document_name": doc_name,
                    "page_number": page_number,
                    "content": sentence
                })
                chunk_index += 1
        
        return chunks
    
    def _process_document_pages(self, file_path: str) -> Tuple[List[Dict], Dict]:
        """
        Process document and extract pages with content and preprocessing statistics.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Tuple of (pages_list, preprocessing_summary)
        """
        pages = []
        preprocessing_summary = {
            "total_pages_processed": 0,
            "total_pages_with_content": 0,
            "total_preprocessing_steps": 0,
            "total_citations_removed": 0,
            "total_lines_fixed": 0,
            "total_characters_removed": 0,
            "average_processing_reduction": 0,
            "quality_issues_found": 0,
            "steps_applied_summary": {}
        }
        
        try:
            # Try pymupdf4llm first
            data = pymupdf4llm.to_markdown(file_path, page_chunks=True)
            
            for page in data:
                preprocessing_summary["total_pages_processed"] += 1
                
                # Apply comprehensive preprocessing
                preprocessing_result = self._preprocess_text(page['text'])
                content = preprocessing_result['text']
                page_stats = preprocessing_result['stats']
                
                # Collect preprocessing statistics
                preprocessing_summary["total_citations_removed"] += page_stats.get("citations_removed", 0)
                preprocessing_summary["total_lines_fixed"] += page_stats.get("lines_fixed", 0)
                preprocessing_summary["total_characters_removed"] += page_stats.get("characters_removed", 0)
                
                # Track steps applied
                for step in page_stats.get("steps_applied", []):
                    preprocessing_summary["steps_applied_summary"][step] = preprocessing_summary["steps_applied_summary"].get(step, 0) + 1
                
                # Track quality issues
                if page_stats.get("quality_issues"):
                    preprocessing_summary["quality_issues_found"] += len(page_stats["quality_issues"])
                
                if content.strip():  # Only add non-empty pages
                    preprocessing_summary["total_pages_with_content"] += 1
                    pages.append({
                        'page_number': page['metadata']['page'] - 1,
                        'content': content,
                        'preprocessing_stats': page_stats  # Include preprocessing stats for each page
                    })
        
        except Exception as e:
            print(f"Error processing {file_path} with pymupdf4llm: {e}")
            # Could add fallback processing here if needed
        
        # Calculate summary statistics
        if preprocessing_summary["total_pages_processed"] > 0:
            total_original_length = sum(page.get('preprocessing_stats', {}).get('original_length', 0) for page in pages)
            total_processed_length = sum(page.get('preprocessing_stats', {}).get('processed_length', 0) for page in pages)
            
            if total_original_length > 0:
                preprocessing_summary["average_processing_reduction"] = ((total_original_length - total_processed_length) / total_original_length) * 100
        
        return pages, preprocessing_summary
    
    def get_next_chunk_id(self, collection_name: str) -> int:
        """Get the next available chunk ID for a collection."""
        try:
            collection = self.client.get_collection(name=collection_name)
            count = collection.count()
            return count
        except:
            return 0
    
    def _save_chunks_to_json(self, chunks: List[Dict], chunk_type: str) -> str:
        """
        Save chunks to JSON file in the same format as the Jupyter notebook.
        
        Args:
            chunks: List of chunk dictionaries with keys: chunk_id, document_name, page_number, content
            chunk_type: Type of chunking (recursive, semantical, propositional)
            
        Returns:
            Path to the saved JSON file
        """
        # Create directory for this chunk type
        chunk_type_dir = os.path.join(self.output_chunks_path, chunk_type)
        os.makedirs(chunk_type_dir, exist_ok=True)
        
        # File naming convention matches notebook format
        filename = f"{chunk_type}-chunks.json"
        file_path = os.path.join(chunk_type_dir, filename)
        
        # Load existing chunks if file exists
        existing_chunks = []
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    existing_chunks = json.load(f)
                    if not isinstance(existing_chunks, list):
                        existing_chunks = []
            except (json.JSONDecodeError, IOError):
                existing_chunks = []
        
        # Find the maximum chunk_id in existing chunks to continue numbering
        max_chunk_id = -1
        if existing_chunks:
            max_chunk_id = max(chunk.get('chunk_id', -1) for chunk in existing_chunks)
        
        # Renumber new chunks to continue from existing max
        for i, chunk in enumerate(chunks):
            chunk['chunk_id'] = max_chunk_id + 1 + i
        
        # Combine existing and new chunks
        all_chunks = existing_chunks + chunks
        
        # Save to JSON file (same format as notebook)
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(all_chunks, f, ensure_ascii=False, separators=(',', ': '))
        
        print(f"Saved {len(chunks)} new {chunk_type} chunks to {file_path}")
        print(f"Total chunks in {chunk_type} file: {len(all_chunks)}")
        
        return file_path
    
    def add_document(self, file_path: str, document_name: str = None, chunk_types: List[str] = None) -> Dict:
        """
        Add a new document to the vector database.
        
        Args:
            file_path: Path to the document file
            document_name: Name for the document (defaults to filename)
            chunk_types: List of chunk types to create (defaults to all)
        
        Returns:
            Dictionary with processing results
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        document_name = document_name or os.path.basename(file_path)
        chunk_types = chunk_types or self.chunk_types
        
        # Check if document already exists
        if document_name in self.document_metadata:
            print(f"Document {document_name} already exists. Use update_document() to modify it.")
            return {"status": "error", "message": "Document already exists"}
        
        #print(f"Processing Document: {document_name}")
        
        # Calculate file hash
        file_hash = self._calculate_file_hash(file_path)
        
        # Process document pages
        pages, preprocessing_summary = self._process_document_pages(file_path)
        
        if not pages:
            return {"status": "error", "message": "No content extracted from document"}
        
        # Store document metadata
        self.document_metadata[document_name] = {
            "file_path": file_path,
            "file_hash": file_hash,
            "added_date": datetime.now().isoformat(),
            "page_count": len(pages),
            "chunk_types": chunk_types
        }
        
        results = {}
        saved_chunk_files = {}
        
        # Process each chunk type
        for chunk_type in chunk_types:
            collection_name = self._get_collection_name(self.embedding_model_name, chunk_type)
            
            # Get or create collection
            try:
                collection = self.client.get_collection(name=collection_name)
            except:
                collection = self.client.create_collection(name=collection_name)
            
            # Get starting chunk ID
            base_chunk_id = self.get_next_chunk_id(collection_name)
            all_chunks = []
            
            # Process each page
            for page in pages:
                page_base_id = base_chunk_id + len(all_chunks)
                
                if chunk_type == "recursive":
                    chunks = self._create_recursive_chunks(
                        page['content'], document_name, page['page_number'], page_base_id
                    )
                elif chunk_type == "semantical":
                    chunks = self._create_semantic_chunks(
                        page['content'], document_name, page['page_number'], page_base_id
                    )
                elif chunk_type == "propositional":
                    chunks = self._create_propositional_chunks(
                        page['content'], document_name, page['page_number'], page_base_id
                    )
                else:
                    continue
                
                all_chunks.extend(chunks)
            
            # Generate embeddings and add to collection
            if all_chunks:
                contents = [chunk['content'] for chunk in all_chunks]
                embeddings = self._generate_embeddings(contents)
                
                # Add to ChromaDB with proper error handling
                try:
                    for i, chunk in enumerate(tqdm(all_chunks, desc=f"Adding {chunk_type} chunks")):
                        # Ensure embedding is in the correct format for ChromaDB
                        embedding_vector = embeddings[i].tolist()  # Convert numpy array to list
                        
                        collection.add(
                            ids=[str(chunk['chunk_id'])],  # ChromaDB expects list of IDs
                            embeddings=[embedding_vector],  # ChromaDB expects list of embeddings
                            metadatas=[{  # ChromaDB expects list of metadata dicts
                                'chunk_id': chunk['chunk_id'],
                                'page_number': chunk['page_number'],
                                'document_name': chunk['document_name'],
                                'chunk_type': chunk_type
                            }],
                            documents=[chunk['content']]  # ChromaDB expects list of documents
                        )
                    
                    print(f"Successfully added {len(all_chunks)} {chunk_type} chunks to ChromaDB")
                    
                except Exception as e:
                    print(f"Error adding {chunk_type} chunks to ChromaDB: {e}")
                    # Still continue with other chunk types
                    continue
                
                # Save chunks to JSON file (same format as Jupyter notebook)
                saved_file = self._save_chunks_to_json(all_chunks, chunk_type)
                saved_chunk_files[chunk_type] = saved_file
                
                results[chunk_type] = len(all_chunks)
                
                # Update metadata with chunk count
                self.document_metadata[document_name][f"{chunk_type}_chunks"] = len(all_chunks)
        
        # Save metadata
        self._save_metadata()
        
        return {
            "status": "success",
            "document_name": document_name,
            "pages_processed": len(pages),
            "chunks_created": results,
            "chunk_files_saved": saved_chunk_files,
            "preprocessing_summary": preprocessing_summary
        }
    
    def remove_document(self, document_name: str) -> Dict:
        """
        Remove a document from the vector database.
        
        Args:
            document_name: Name of the document to remove
            
        Returns:
            Dictionary with removal results
        """
        if document_name not in self.document_metadata:
            return {"status": "error", "message": "Document not found"}
        
        print(f"Removing document: {document_name}")
        
        doc_metadata = self.document_metadata[document_name]
        results = {}
        
        # Get chunk types to remove from JSON files
        chunk_types = doc_metadata.get("chunk_types", self.chunk_types)
        
        # Remove chunks from JSON files first
        self._remove_chunks_from_json_files(document_name, chunk_types)
        
        # Remove from each chunk type collection in ChromaDB
        for chunk_type in chunk_types:
            collection_name = self._get_collection_name(self.embedding_model_name, chunk_type)
            
            try:
                collection = self.client.get_collection(name=collection_name)
                
                # Find all chunks for this document
                result = collection.get(
                    where={"document_name": document_name}
                )
                
                if result['ids']:
                    # Delete the chunks
                    collection.delete(ids=result['ids'])
                    results[chunk_type] = len(result['ids'])
                    print(f"Removed {len(result['ids'])} {chunk_type} chunks from ChromaDB")
                
            except Exception as e:
                print(f"Error removing {chunk_type} chunks: {e}")
                results[chunk_type] = 0
        
        # Remove from metadata
        del self.document_metadata[document_name]
        self._save_metadata()
        
        return {
            "status": "success",
            "document_name": document_name,
            "chunks_removed": results
        }
    
    def update_document(self, file_path: str, document_name: str = None) -> Dict:
        """
        Update an existing document if it has changed.
        
        Args:
            file_path: Path to the document file
            document_name: Name of the document (defaults to filename)
            
        Returns:
            Dictionary with update results
        """
        document_name = document_name or os.path.basename(file_path)
        
        if document_name not in self.document_metadata:
            return self.add_document(file_path, document_name)
        
        # Check if file has changed
        current_hash = self._calculate_file_hash(file_path)
        stored_hash = self.document_metadata[document_name].get("file_hash")
        
        if current_hash == stored_hash:
            return {"status": "no_change", "message": "Document has not changed"}
        
        print(f"Document {document_name} has changed, updating...")
        
        # Get chunk types from existing metadata
        chunk_types = self.document_metadata[document_name].get("chunk_types", self.chunk_types)
        
        # Remove old chunks from JSON files before removing from ChromaDB
        self._remove_chunks_from_json_files(document_name, chunk_types)
        
        # Remove old version from ChromaDB
        removal_result = self.remove_document(document_name)
        
        if removal_result["status"] != "success":
            return {"status": "error", "message": "Failed to remove old document version"}
        
        # Add new version with the same chunk types
        return self.add_document(file_path, document_name, chunk_types)
    
    def _remove_chunks_from_json_files(self, document_name: str, chunk_types: List[str]):
        """
        Remove chunks for a specific document from JSON files.
        
        Args:
            document_name: Name of the document whose chunks to remove
            chunk_types: List of chunk types to remove from
        """
        for chunk_type in chunk_types:
            chunk_type_dir = os.path.join(self.output_chunks_path, chunk_type)
            filename = f"{chunk_type}-chunks.json"
            file_path = os.path.join(chunk_type_dir, filename)
            
            if os.path.exists(file_path):
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        all_chunks = json.load(f)
                    
                    # Filter out chunks from this document
                    filtered_chunks = [chunk for chunk in all_chunks 
                                     if chunk.get('document_name') != document_name]
                    
                    # Renumber chunk IDs to maintain sequence
                    for i, chunk in enumerate(filtered_chunks):
                        chunk['chunk_id'] = i
                    
                    # Save updated chunks
                    with open(file_path, 'w', encoding='utf-8') as f:
                        json.dump(filtered_chunks, f, ensure_ascii=False, separators=(',', ': '))
                    
                    removed_count = len(all_chunks) - len(filtered_chunks)
                    if removed_count > 0:
                        print(f"Removed {removed_count} {chunk_type} chunks for {document_name} from {file_path}")
                
                except (json.JSONDecodeError, IOError) as e:
                    print(f"Error updating {file_path}: {e}")
    
    def list_documents(self) -> Dict:
        """List all documents in the database."""
        return {
            "documents": list(self.document_metadata.keys()),
            "count": len(self.document_metadata),
            "metadata": self.document_metadata
        }
    
    def get_collection_stats(self) -> Dict:
        """Get statistics about all collections."""
        stats = {}
        
        for chunk_type in self.chunk_types:
            collection_name = self._get_collection_name(self.embedding_model_name, chunk_type)
            try:
                collection = self.client.get_collection(name=collection_name)
                stats[chunk_type] = {
                    "collection_name": collection_name,
                    "total_chunks": collection.count()
                }
            except:
                stats[chunk_type] = {
                    "collection_name": collection_name,
                    "total_chunks": 0
                }
        
        return stats
    
    def cleanup_orphaned_chunks(self) -> Dict:
        """Remove chunks from collections that don't have corresponding document metadata."""
        results = {}
        
        for chunk_type in self.chunk_types:
            collection_name = self._get_collection_name(self.embedding_model_name, chunk_type)
            try:
                collection = self.client.get_collection(name=collection_name)
                
                # Get all chunks
                all_chunks = collection.get()
                orphaned_ids = []
                
                for i, metadata in enumerate(all_chunks['metadatas']):
                    doc_name = metadata.get('document_name')
                    if doc_name not in self.document_metadata:
                        orphaned_ids.append(all_chunks['ids'][i])
                
                if orphaned_ids:
                    collection.delete(ids=orphaned_ids)
                    results[chunk_type] = len(orphaned_ids)
                    print(f"Removed {len(orphaned_ids)} orphaned {chunk_type} chunks")
                else:
                    results[chunk_type] = 0
                    
            except Exception as e:
                print(f"Error cleaning up {chunk_type} chunks: {e}")
                results[chunk_type] = 0
        
        return {
            "status": "success",
            "orphaned_chunks_removed": results
        }


# Convenience functions for easy use
def create_document_manager(chroma_db_path: str = None, embedding_model: str = "Alibaba-NLP/gte-large-en-v1.5", output_chunks_path: str = None) -> DocumentManager:
    """Create a new DocumentManager instance."""
    return DocumentManager(chroma_db_path, embedding_model, output_chunks_path)


def add_document_to_vectordb(file_path: str, document_name: str = None, 
                           chroma_db_path: str = None, chunk_types: List[str] = None,
                           output_chunks_path: str = None) -> Dict:
    """Convenience function to add a single document."""
    manager = create_document_manager(chroma_db_path, output_chunks_path=output_chunks_path)
    return manager.add_document(file_path, document_name, chunk_types)


def remove_document_from_vectordb(document_name: str, chroma_db_path: str = None, output_chunks_path: str = None) -> Dict:
    """Convenience function to remove a single document."""
    manager = create_document_manager(chroma_db_path, output_chunks_path=output_chunks_path)
    return manager.remove_document(document_name)


def update_document_in_vectordb(file_path: str, document_name: str = None, chroma_db_path: str = None, output_chunks_path: str = None) -> Dict:
    """Convenience function to update a single document."""
    manager = create_document_manager(chroma_db_path, output_chunks_path=output_chunks_path)
    return manager.update_document(file_path, document_name) 