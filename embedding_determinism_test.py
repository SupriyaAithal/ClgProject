#!/usr/bin/env python3
"""
Embedding Determinism Test Script

This script tests the determinism of vector embedding generation by:
1. Loading the transplantation_de.pdf document
2. Chunking it using a specified method
3. Generating embeddings 50 times using the same model
4. Comparing embeddings via cosine similarity
5. Generating visualization plots matching the provided format

Usage:
    python embedding_determinism_test.py
"""

import os
import sys
import logging
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List, Dict, Any, Tuple
import json
from datetime import datetime
import torch
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

# Add the AutoRAG to the path
sys.path.append(str(Path(__file__).parent / 'AutoRAG'))

# Import existing working utilities
from preprocessing_utils import extract_text_from_pdf, do_recursive_chunk
from sentence_transformers import SentenceTransformer

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class EmbeddingDeterminismTester:
    """Test embedding determinism across multiple runs."""
    
    def __init__(self, 
                 document_path: str = "Guidelines/Transplantation_de.pdf",
                 chunking_method: str = "recursive",
                 embedding_model: str = "BAAI/bge-large-en-v1.5",
                 num_runs: int = 50):
        """
        Initialize the determinism tester.
        
        Args:
            document_path: Path to the PDF document
            chunking_method: Chunking method to use
            embedding_model: Embedding model to use
            num_runs: Number of runs to perform
        """
        self.document_path = document_path
        self.chunking_method = chunking_method
        self.embedding_model = embedding_model
        self.num_runs = num_runs
        
        # Initialize components
        self.model = None
        
        # Results storage
        self.results = {
            'document_path': document_path,
            'chunking_method': chunking_method,
            'embedding_model': embedding_model,
            'num_runs': num_runs,
            'runs': [],
            'similarity_matrix': None,
            'consecutive_similarities': [],
            'timestamp': datetime.now().isoformat()
        }
        
        logger.info(f"Initialized EmbeddingDeterminismTester with:")
        logger.info(f"  Document: {document_path}")
        logger.info(f"  Chunking: {chunking_method}")
        logger.info(f"  Model: {embedding_model}")
        logger.info(f"  Runs: {num_runs}")
    
    def load_and_chunk_document(self) -> Tuple[str, List[str]]:
        """Load document and create chunks."""
        logger.info("Loading and chunking document...")
        
        # Load document using existing utilities
        pages = extract_text_from_pdf(self.document_path)
        if not pages:
            raise ValueError(f"Failed to load document: {self.document_path}")
        
        # Combine all pages into single text
        full_text = "\n\n".join([page['text'] for page in pages])
        logger.info(f"Loaded document: {self.document_path} ({len(full_text)} characters, {len(pages)} pages)")
        
        # Create chunks using existing utilities
        if self.chunking_method == "recursive":
            chunks = do_recursive_chunk(full_text)
        else:
            # For now, default to recursive chunking
            logger.warning(f"Chunking method '{self.chunking_method}' not implemented, using recursive")
            chunks = do_recursive_chunk(full_text)
        
        if not chunks:
            raise ValueError(f"Failed to create chunks using method: {self.chunking_method}")
        
        logger.info(f"Created {len(chunks)} chunks using {self.chunking_method} method")
        
        return full_text, chunks
    
    def _load_model(self):
        """Load the embedding model."""
        if self.model is None:
            logger.info(f"Loading embedding model: {self.embedding_model}")
            try:
                # Try loading with trust_remote_code for models that require it
                self.model = SentenceTransformer(self.embedding_model, trust_remote_code=True)
                logger.info(f"Model loaded successfully with trust_remote_code=True")
            except Exception as e:
                logger.warning(f"Failed with trust_remote_code=True: {e}")
                try:
                    # Fallback to standard loading
                    self.model = SentenceTransformer(self.embedding_model)
                    logger.info(f"Model loaded successfully with standard loading")
                except Exception as e2:
                    logger.error(f"Failed to load model: {e2}")
                    raise
    
    def generate_embeddings_run(self, chunks: List[str], run_id: int) -> np.ndarray:
        """Generate embeddings for a single run."""
        logger.info(f"Generating embeddings for run {run_id + 1}/{self.num_runs}")
        
        # Load model if not already loaded
        self._load_model()
        
        # Generate embeddings directly
        try:
            vectors = self.model.encode(chunks, convert_to_numpy=True, show_progress_bar=False)
            logger.info(f"Generated {len(vectors)} embeddings for run {run_id + 1}")
            return vectors
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise ValueError(f"Failed to generate embeddings for run {run_id + 1}: {e}")
    
    def run_determinism_test(self) -> Dict[str, Any]:
        """Run the complete determinism test."""
        logger.info("Starting embedding determinism test...")
        
        # Load and chunk document once
        full_text, chunks = self.load_and_chunk_document()
        
        # Store document info
        self.results['document_info'] = {
            'filename': Path(self.document_path).name,
            'content_length': len(full_text),
            'num_chunks': len(chunks),
            'chunk_lengths': [len(chunk) for chunk in chunks]
        }
        
        # Generate embeddings for each run
        all_embeddings = []
        
        for run_id in range(self.num_runs):
            try:
                vectors = self.generate_embeddings_run(chunks, run_id)
                
                # Store run data
                run_data = {
                    'run_id': run_id,
                    'num_embeddings': len(vectors),
                    'embedding_dimension': vectors.shape[1] if len(vectors) > 0 else 0,
                    'vectors': vectors,
                    'timestamp': datetime.now().isoformat()
                }
                
                self.results['runs'].append(run_data)
                all_embeddings.append(vectors)
                
                logger.info(f"Completed run {run_id + 1}/{self.num_runs}")
                
            except Exception as e:
                logger.error(f"Error in run {run_id + 1}: {e}")
                raise
        
        # Calculate similarity matrix
        logger.info("Calculating cosine similarity matrix...")
        self._calculate_similarity_matrix(all_embeddings)
        
        # Calculate consecutive similarities
        logger.info("Calculating consecutive run similarities...")
        self._calculate_consecutive_similarities(all_embeddings)
        
        logger.info("Determinism test completed successfully!")
        return self.results
    
    def _calculate_similarity_matrix(self, all_embeddings: List[np.ndarray]) -> None:
        """Calculate pairwise cosine similarity matrix."""
        num_runs = len(all_embeddings)
        similarity_matrix = np.zeros((num_runs, num_runs))
        
        for i in range(num_runs):
            for j in range(num_runs):
                if i == j:
                    similarity_matrix[i, j] = 1.0
                else:
                    # Calculate average cosine similarity across all chunks
                    similarities = []
                    for chunk_idx in range(min(len(all_embeddings[i]), len(all_embeddings[j]))):
                        sim = cosine_similarity(
                            all_embeddings[i][chunk_idx].reshape(1, -1),
                            all_embeddings[j][chunk_idx].reshape(1, -1)
                        )[0, 0]
                        similarities.append(sim)
                    
                    similarity_matrix[i, j] = np.mean(similarities)
        
        self.results['similarity_matrix'] = similarity_matrix.tolist()
        logger.info(f"Calculated {num_runs}x{num_runs} similarity matrix")
    
    def _calculate_consecutive_similarities(self, all_embeddings: List[np.ndarray]) -> None:
        """Calculate cosine similarities between consecutive runs."""
        consecutive_similarities = []
        
        for i in range(len(all_embeddings) - 1):
            similarities = []
            for chunk_idx in range(min(len(all_embeddings[i]), len(all_embeddings[i + 1]))):
                sim = cosine_similarity(
                    all_embeddings[i][chunk_idx].reshape(1, -1),
                    all_embeddings[i + 1][chunk_idx].reshape(1, -1)
                )[0, 0]
                similarities.append(sim)
            
            avg_similarity = np.mean(similarities)
            consecutive_similarities.append({
                'run_pair': f"{i + 1}-{i + 2}",
                'similarity': avg_similarity
            })
        
        self.results['consecutive_similarities'] = consecutive_similarities
        logger.info(f"Calculated {len(consecutive_similarities)} consecutive similarities")
    
    def generate_visualizations(self, output_dir: str = "embedding_determinism_test_results") -> None:
        """Generate the two main visualization plots matching the screenshot format."""
        logger.info("Generating visualization plots...")
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Set up the plot style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Create figure with two subplots side by side
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot 1: Cosine Similarity Heatmap
        similarity_matrix = np.array(self.results['similarity_matrix'])
        
        im1 = ax1.imshow(similarity_matrix, cmap='RdYlGn', vmin=0.9, vmax=1.0)
        ax1.set_title('Cosine Similarity Between Consecutive Runs', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Run ID')
        ax1.set_ylabel('Run ID')
        
        # Set ticks
        num_runs = len(similarity_matrix)
        ax1.set_xticks(range(num_runs))
        ax1.set_yticks(range(num_runs))
        ax1.set_xticklabels(range(num_runs))
        ax1.set_yticklabels(range(num_runs))
        
        # Add colorbar
        cbar1 = plt.colorbar(im1, ax=ax1)
        cbar1.set_label('Cosine Similarity')
        
        # Add text annotations
        for i in range(num_runs):
            for j in range(num_runs):
                text = ax1.text(j, i, f'{similarity_matrix[i, j]:.3f}',
                               ha="center", va="center", color="black", fontsize=8)
        
        # Plot 2: Consecutive Run Similarities
        consecutive_data = self.results['consecutive_similarities']
        run_pairs = [item['run_pair'] for item in consecutive_data]
        similarities = [item['similarity'] for item in consecutive_data]
        
        ax2.plot(range(len(similarities)), similarities, 'o-', linewidth=2, markersize=8, color='blue')
        ax2.set_title('Cosine Similarity Between Consecutive Runs', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Run Pair')
        ax2.set_ylabel('Cosine Similarity')
        ax2.set_xticks(range(len(run_pairs)))
        ax2.set_xticklabels(run_pairs)
        ax2.set_ylim(0.94, 1.04)
        ax2.grid(True, alpha=0.3)
        
        # Add threshold line
        ax2.axhline(y=0.95, color='red', linestyle='--', linewidth=2, label='Threshold (0.95)')
        ax2.legend()
        
        # Add value annotations
        for i, (x, y) in enumerate(zip(range(len(similarities)), similarities)):
            ax2.annotate(f'{y:.4f}', (x, y), textcoords="offset points", 
                        xytext=(0,10), ha='center', fontsize=9)
        
        plt.tight_layout()
        
        # Save the plot
        plot_path = output_path / 'determinism_comparison.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved visualization to: {plot_path}")
        
        plt.show()
    

    
    def save_results(self, output_dir: str = "embedding_determinism_test_results") -> None:
        """Save test results to JSON file."""
        logger.info("Saving test results...")
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Convert numpy arrays to lists for JSON serialization
        results_copy = self.results.copy()
        for run in results_copy['runs']:
            if 'vectors' in run:
                del run['vectors']  # Remove large arrays from JSON
        
        # Save results
        results_path = output_path / 'determinism_test_results.json'
        with open(results_path, 'w') as f:
            json.dump(results_copy, f, indent=2, default=str)
        
        logger.info(f"Saved results to: {results_path}")
    
    def print_summary(self) -> None:
        """Print a summary of the test results."""
        print("\n" + "="*80)
        print("EMBEDDING DETERMINISM TEST SUMMARY")
        print("="*80)
        
        print(f"Document: {self.results['document_path']}")
        print(f"Chunking Method: {self.results['chunking_method']}")
        print(f"Embedding Model: {self.results['embedding_model']}")
        print(f"Number of Runs: {self.results['num_runs']}")
        
        if 'document_info' in self.results:
            doc_info = self.results['document_info']
            print(f"Document Length: {doc_info['content_length']:,} characters")
            print(f"Number of Chunks: {doc_info['num_chunks']}")
            print(f"Average Chunk Length: {np.mean(doc_info['chunk_lengths']):.1f} characters")
        
        print("\nSimilarity Analysis:")
        if self.results['consecutive_similarities']:
            consecutive_sims = [item['similarity'] for item in self.results['consecutive_similarities']]
            print(f"Consecutive Run Similarities:")
            print(f"  Mean: {np.mean(consecutive_sims):.6f}")
            print(f"  Min:  {np.min(consecutive_sims):.6f}")
            print(f"  Max:  {np.max(consecutive_sims):.6f}")
            print(f"  Std:  {np.std(consecutive_sims):.6f}")
            
            # Check for perfect determinism
            perfect_runs = sum(1 for sim in consecutive_sims if sim >= 0.999999)
            print(f"Perfect Similarity Runs (≥0.999999): {perfect_runs}/{len(consecutive_sims)}")
            
            # Check against threshold
            above_threshold = sum(1 for sim in consecutive_sims if sim >= 0.95)
            print(f"Above Threshold (≥0.95): {above_threshold}/{len(consecutive_sims)}")
        
        print("\nDeterminism Assessment:")
        if self.results['consecutive_similarities']:
            consecutive_sims = [item['similarity'] for item in self.results['consecutive_similarities']]
            if all(sim >= 0.999999 for sim in consecutive_sims):
                print("✓ HIGHLY DETERMINISTIC: All consecutive runs show perfect similarity")
            elif all(sim >= 0.95 for sim in consecutive_sims):
                print("✓ DETERMINISTIC: All consecutive runs above threshold")
            elif any(sim < 0.95 for sim in consecutive_sims):
                print("⚠ NON-DETERMINISTIC: Some runs below threshold")
            else:
                print("? UNCLEAR: Mixed results")
        
        print("="*80)


def main():
    """Main function to run the determinism test."""
    try:
        # Initialize tester
        tester = EmbeddingDeterminismTester(
            document_path="Guidelines/Transplantation_de.pdf",
            chunking_method="recursive",  # Using recursive as it's most deterministic
            embedding_model="BAAI/bge-large-en-v1.5",  # Using BGE Large model
            num_runs=50
        )
        
        # Run the test
        results = tester.run_determinism_test()
        
        # Generate visualizations
        tester.generate_visualizations()
        
        # Save results
        tester.save_results()
        
        # Print summary
        tester.print_summary()
        
        logger.info("Determinism test completed successfully!")
        
    except Exception as e:
        logger.error(f"Test failed: {e}")
        raise


if __name__ == "__main__":
    main()
