#!/usr/bin/env python3
"""
CLI interface for synthetic dataset generation.
"""

import argparse
import os
import sys
from pathlib import Path

# Add current directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from synthetic_dataset_generator import generate_synthetic_dataset

def main():
    parser = argparse.ArgumentParser(description='Generate synthetic medical question-answer dataset')
    parser.add_argument('--chunks', required=True, help='Path to chunks JSON file')
    parser.add_argument('--output', required=True, help='Output directory for generated datasets')
    parser.add_argument('--chunking-method', required=True, choices=['semantic', 'recursive', 'propositional'],
                      help='Method used for chunking')
    parser.add_argument('--llm-model', required=True, help='LLM model to use (e.g., gpt-4o-mini, gpt-4)')
    parser.add_argument('--max-tokens', type=int, default=1500,
                      help='Maximum tokens per batch for LLM input (default: 1500)')
    parser.add_argument('--eval-count', type=int, default=30,
                      help='Max questions per difficulty (moderate/difficult) for evaluation (default: 30)')

    args = parser.parse_args()

    # Ensure output directory exists
    os.makedirs(args.output, exist_ok=True)

    print(f"Starting synthetic dataset generation...")
    print(f"Input chunks: {args.chunks}")
    print(f"Output directory: {args.output}")
    print(f"Chunking method: {args.chunking_method}")
    print(f"LLM model: {args.llm_model}")
    print(f"Max tokens per batch: {args.max_tokens}")
    print(f"Evaluation count per difficulty: {args.eval_count} (moderate + difficult only)")

    try:
        generate_synthetic_dataset(
            chunks_path=args.chunks,
            output_dir=args.output,
            chunking_method=args.chunking_method,
            llm_model=args.llm_model,
            max_tokens_per_batch=args.max_tokens
        )
        print("Synthetic dataset generation completed successfully!")
    except Exception as e:
        print(f"Error generating synthetic dataset: {e}")
        return 1
    
    return 0

if __name__ == '__main__':
    exit(main()) 