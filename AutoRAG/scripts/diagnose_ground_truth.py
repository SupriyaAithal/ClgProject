#!/usr/bin/env python3
"""
Diagnostic script to verify ground truth values are properly set and read.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

def find_evaluation_set_file(workflow_id: str, base_dir: Path = None) -> Optional[Path]:
    """Find evaluation set JSON file for a workflow."""
    if base_dir is None:
        base_dir = Path(__file__).parent.parent / "workflow_results"
    
    workflow_dir = base_dir / workflow_id / "synthetic"
    
    if not workflow_dir.exists():
        print(f"❌ Synthetic directory not found: {workflow_dir}")
        return None
    
    # Try different patterns
    patterns = [
        f"evaluation-set_{workflow_id}_semantic.json",
        f"evaluation-set_{workflow_id}_recursive.json",
        f"evaluation-set_{workflow_id}.json",
    ]
    
    for pattern in patterns:
        file_path = workflow_dir / pattern
        if file_path.exists():
            return file_path
    
    # Fallback: find any evaluation-set file
    eval_files = list(workflow_dir.glob("evaluation-set_*.json"))
    if eval_files:
        return eval_files[0]
    
    return None

def find_chunks_file(workflow_id: str, chunking_method: str = "semantic", base_dir: Path = None) -> Optional[Path]:
    """Find chunks JSON file for a workflow."""
    if base_dir is None:
        base_dir = Path(__file__).parent.parent / "workflow_results"
    
    workflow_dir = base_dir / workflow_id / "chunks"
    
    if not workflow_dir.exists():
        print(f"❌ Chunks directory not found: {workflow_dir}")
        return None
    
    patterns = [
        f"{chunking_method}_chunks.json",
        f"{chunking_method}_chunks_{workflow_id}.json",
    ]
    
    for pattern in patterns:
        file_path = workflow_dir / pattern
        if file_path.exists():
            return file_path
    
    # Fallback: find any chunking method file
    chunk_files = list(workflow_dir.glob("*_chunks.json"))
    if chunk_files:
        return chunk_files[0]
    
    return None

def analyze_ground_truth_values(workflow_id: str) -> Dict[str, Any]:
    """Analyze ground truth values in synthetic dataset and chunk files."""
    
    print(f"🔍 Analyzing ground truth values for workflow: {workflow_id}")
    print("=" * 70)
    
    # Find evaluation set file
    eval_file = find_evaluation_set_file(workflow_id)
    if not eval_file:
        return {"error": "Evaluation set file not found"}
    
    print(f"✅ Found evaluation set: {eval_file}")
    
    # Load evaluation set
    with open(eval_file, 'r', encoding='utf-8') as f:
        eval_dataset = json.load(f)
    
    print(f"✅ Loaded {len(eval_dataset)} questions from evaluation set")
    
    # Analyze context field structure
    context_analysis = {
        "total_questions": len(eval_dataset),
        "questions_with_context": 0,
        "questions_without_context": 0,
        "context_types": {},
        "sample_context_values": [],
        "chunk_id_patterns": set(),
    }
    
    for i, question in enumerate(eval_dataset[:10]):  # Analyze first 10
        context = question.get("context", [])
        
        if context:
            context_analysis["questions_with_context"] += 1
            context_type = type(context).__name__
            context_analysis["context_types"][context_type] = context_analysis["context_types"].get(context_type, 0) + 1
            
            # Sample context values
            if len(context_analysis["sample_context_values"]) < 5:
                context_analysis["sample_context_values"].append({
                    "question_id": question.get("id", i),
                    "question": question.get("question", "")[:50] + "...",
                    "context": context,
                    "context_types": [type(item).__name__ for item in context]
                })
            
            # Analyze chunk ID patterns
            for item in context:
                if isinstance(item, str):
                    if item.startswith("chunk_"):
                        context_analysis["chunk_id_patterns"].add("chunk_*")
                    elif "_" in item:
                        context_analysis["chunk_id_patterns"].add("has_underscore")
                    elif item.isdigit():
                        context_analysis["chunk_id_patterns"].add("numeric")
                    else:
                        context_analysis["chunk_id_patterns"].add("other_string")
                elif isinstance(item, int):
                    context_analysis["chunk_id_patterns"].add("integer")
        else:
            context_analysis["questions_without_context"] += 1
    
    print(f"\n📊 Context Field Analysis:")
    print(f"  - Questions with context: {context_analysis['questions_with_context']}/{context_analysis['total_questions']}")
    print(f"  - Questions without context: {context_analysis['questions_without_context']}/{context_analysis['total_questions']}")
    print(f"  - Context types: {context_analysis['context_types']}")
    print(f"  - Chunk ID patterns: {list(context_analysis['chunk_id_patterns'])}")
    
    print(f"\n📝 Sample Context Values:")
    for sample in context_analysis["sample_context_values"]:
        print(f"  - Q{sample['question_id']}: {sample['context']} (types: {sample['context_types']})")
        print(f"    Question: {sample['question']}")
    
    # Find chunks file
    chunking_method = "semantic"  # Default, could be detected from file
    chunks_file = find_chunks_file(workflow_id, chunking_method)
    
    if not chunks_file:
        print(f"\n⚠️  Chunks file not found - cannot verify chunk ID matching")
        return {
            "error": "Chunks file not found",
            "eval_file": str(eval_file),
            "context_analysis": context_analysis
        }
    
    print(f"\n✅ Found chunks file: {chunks_file}")
    
    # Load chunks
    with open(chunks_file, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    
    print(f"✅ Loaded {len(chunks)} chunks from chunks file")
    
    # Build chunk ID mapping
    chunk_mapping = {}
    chunk_id_patterns_in_file = set()
    
    for chunk in chunks:
        chunk_id = chunk.get("chunk_id") or chunk.get("id")
        chunk_content = chunk.get("content") or chunk.get("text", "")
        
        if chunk_id is not None:
            chunk_mapping[str(chunk_id)] = chunk_content
            chunk_mapping[chunk_id] = chunk_content  # Also store original type
            
            # Analyze ID patterns
            if isinstance(chunk_id, str):
                if chunk_id.startswith("chunk_"):
                    chunk_id_patterns_in_file.add("chunk_*")
                elif "_" in chunk_id:
                    chunk_id_patterns_in_file.add("has_underscore")
                elif chunk_id.isdigit():
                    chunk_id_patterns_in_file.add("numeric")
                else:
                    chunk_id_patterns_in_file.add("other_string")
            elif isinstance(chunk_id, int):
                chunk_id_patterns_in_file.add("integer")
    
    print(f"\n📊 Chunk ID Patterns in Chunks File:")
    print(f"  - Patterns: {list(chunk_id_patterns_in_file)}")
    print(f"  - Total chunks in mapping: {len(chunk_mapping)}")
    
    # Verify matching
    print(f"\n🔗 Verifying Chunk ID Matching:")
    matching_stats = {
        "total_context_items": 0,
        "matched_chunk_ids": 0,
        "unmatched_chunk_ids": 0,
        "matched_after_prefix_removal": 0,
        "sample_matches": [],
        "sample_unmatches": [],
    }
    
    for question in eval_dataset[:20]:  # Check first 20 questions
        context = question.get("context", [])
        for item in context:
            matching_stats["total_context_items"] += 1
            
            item_str = str(item)
            
            # Direct match
            if item_str in chunk_mapping:
                matching_stats["matched_chunk_ids"] += 1
                if len(matching_stats["sample_matches"]) < 3:
                    matching_stats["sample_matches"].append({
                        "context_id": item_str,
                        "matched": True,
                        "chunk_content_preview": chunk_mapping[item_str][:100] + "..." if chunk_mapping[item_str] else "EMPTY"
                    })
            # Try removing "chunk_" prefix
            elif item_str.startswith("chunk_") and item_str[6:] in chunk_mapping:
                matching_stats["matched_chunk_ids"] += 1
                matching_stats["matched_after_prefix_removal"] += 1
                if len(matching_stats["sample_matches"]) < 3:
                    matching_stats["sample_matches"].append({
                        "context_id": item_str,
                        "matched_after_prefix": True,
                        "actual_id": item_str[6:],
                        "chunk_content_preview": chunk_mapping[item_str[6:]][:100] + "..." if chunk_mapping[item_str[6:]] else "EMPTY"
                    })
            else:
                matching_stats["unmatched_chunk_ids"] += 1
                if len(matching_stats["sample_unmatches"]) < 5:
                    matching_stats["sample_unmatches"].append({
                        "context_id": item_str,
                        "question_id": question.get("id", "unknown"),
                        "question": question.get("question", "")[:50] + "..."
                    })
    
    print(f"  - Total context items checked: {matching_stats['total_context_items']}")
    print(f"  - Matched chunk IDs: {matching_stats['matched_chunk_ids']}")
    print(f"  - Matched after prefix removal: {matching_stats['matched_after_prefix_removal']}")
    print(f"  - Unmatched chunk IDs: {matching_stats['unmatched_chunk_ids']}")
    
    if matching_stats['total_context_items'] > 0:
        match_rate = 100 * matching_stats['matched_chunk_ids'] / matching_stats['total_context_items']
        print(f"  - Match rate: {match_rate:.1f}%")
    
    if matching_stats["sample_matches"]:
        print(f"\n  ✅ Sample Matches:")
        for match in matching_stats["sample_matches"]:
            if match.get("matched_after_prefix"):
                print(f"    - '{match['context_id']}' → '{match['actual_id']}' ✓")
            else:
                print(f"    - '{match['context_id']}' ✓")
    
    if matching_stats["sample_unmatches"]:
        print(f"\n  ❌ Sample Unmatched Chunk IDs:")
        for unmatch in matching_stats["sample_unmatches"]:
            print(f"    - '{unmatch['context_id']}' (Q{unmatch['question_id']})")
            print(f"      Question: {unmatch['question']}")
    
    # Summary
    print(f"\n" + "=" * 70)
    print(f"📋 SUMMARY")
    print(f"=" * 70)
    
    if matching_stats['unmatched_chunk_ids'] == 0:
        print(f"✅ All ground truth chunk IDs matched successfully!")
    elif matching_stats['unmatched_chunk_ids'] < matching_stats['total_context_items'] * 0.1:
        print(f"⚠️  {matching_stats['unmatched_chunk_ids']} chunk IDs ({100*matching_stats['unmatched_chunk_ids']/matching_stats['total_context_items']:.1f}%) could not be matched")
        print(f"   This may indicate a chunk ID format mismatch")
    else:
        print(f"❌ {matching_stats['unmatched_chunk_ids']} chunk IDs ({100*matching_stats['unmatched_chunk_ids']/matching_stats['total_context_items']:.1f}%) could not be matched")
        print(f"   This indicates a serious chunk ID mismatch issue")
    
    return {
        "eval_file": str(eval_file),
        "chunks_file": str(chunks_file),
        "context_analysis": context_analysis,
        "matching_stats": matching_stats,
        "chunk_id_patterns": {
            "eval_set": list(context_analysis["chunk_id_patterns"]),
            "chunks_file": list(chunk_id_patterns_in_file)
        }
    }

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python diagnose_ground_truth.py <workflow_id>")
        print("\nExample:")
        print("  python diagnose_ground_truth.py df44e6ce-8aa0-4d8d-abbe-f2b6977de6df")
        sys.exit(1)
    
    workflow_id = sys.argv[1]
    result = analyze_ground_truth_values(workflow_id)
    
    if "error" in result:
        print(f"\n❌ Error: {result['error']}")
        sys.exit(1)

