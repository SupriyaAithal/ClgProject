"""
Migrate workflow synthetic/eval files from chunk-ID context to index-based context.

This aligns existing data with the notebook and evaluation logic that resolve
ground truth by index into the ordered semantic chunk list. After running this,
you only need to re-run evaluation (not chunking, embedding, or synthetic generation).

Usage:
  python -m AutoRAG.scripts.migrate_workflow_context_to_indices [WORKFLOW_ID]
  # Default WORKFLOW_ID: 624c5668-e7a2-4fbb-a0b6-0637fd02198c
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

# Project root (AutoRAG)
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from AutoRAG.utils.workflow_paths import get_root, get_workflow_dirs

DEFAULT_WORKFLOW_ID = "624c5668-e7a2-4fbb-a0b6-0637fd02198c"


def _build_chunk_id_to_index(chunks: List[Dict[str, Any]]) -> Dict[Any, int]:
    """Build mapping from chunk ID (and variants) to list index."""
    id_to_index: Dict[Any, int] = {}
    for i, chunk in enumerate(chunks):
        vid = chunk.get("id", chunk.get("chunk_id", chunk.get("metadata", {}).get("chunk_id", i)))
        id_to_index[vid] = i
        id_to_index[str(vid)] = i
        try:
            id_to_index[int(vid)] = i
        except (ValueError, TypeError):
            pass
    return id_to_index


def _convert_context_to_indices(questions: List[Dict[str, Any]], id_to_index: Dict[Any, int]) -> int:
    """
    Convert each question's context from chunk IDs to list indices (in-place).
    Returns count of questions whose context was modified.
    """
    modified = 0
    for q in questions:
        ctx = q.get("context", [])
        if not ctx:
            continue
        indices = []
        for c in ctx:
            idx = id_to_index.get(c)
            if idx is None:
                idx = id_to_index.get(str(c))
            if idx is not None:
                indices.append(idx)
        new_ctx = list(dict.fromkeys(indices))
        if new_ctx != ctx:
            q["context"] = new_ctx
            modified += 1
    return modified


def _load_semantic_chunks(workflow_id: str, workflow_dirs: Dict[str, Path]) -> List[Dict[str, Any]]:
    """Load semantic chunks using same strategy as evaluation workflow."""
    workflow_dir = workflow_dirs["workflow_dir"]
    chunks_dir = workflow_dirs["chunks_dir"]

    # Strategy 1: workflow_result.json saved_chunk_files
    workflow_result_path = workflow_dir / "workflow_result.json"
    if workflow_result_path.exists():
        with open(workflow_result_path, "r") as f:
            workflow_result = json.load(f)
        saved = workflow_result.get("saved_chunk_files") or {}
        chunk_path = saved.get("semantic") or saved.get("semantical")
        if chunk_path:
            p = Path(chunk_path)
            if p.exists():
                with open(p, "r") as f:
                    return json.load(f)

    # Strategy 2: chunks_dir
    candidates = [
        chunks_dir / "semantic_chunks.json",
        chunks_dir / f"semantic_chunks_{workflow_id}.json",
    ]
    candidates.extend(sorted(chunks_dir.glob("*_chunks.json")))
    for path in candidates:
        if path.exists():
            with open(path, "r") as f:
                return json.load(f)
    return []


def _candidate_base_dirs(base_dir: Path | None) -> List[Path]:
    """Return list of base directories to try (same logic as other lab scripts)."""
    if base_dir is not None:
        return [Path(base_dir)]
    root = get_root(base_dir=None, create=False)
    candidates = [root]
    # When run from Dara repo root, workflow_results may live under AutoRAG
    lab_workflow = _PROJECT_ROOT / "workflow_results"
    if lab_workflow not in candidates:
        candidates.append(lab_workflow)
    return candidates


def migrate_workflow(workflow_id: str, base_dir: Path | None = None) -> bool:
    workflow_dirs = None
    for base in _candidate_base_dirs(base_dir):
        workflow_dirs = get_workflow_dirs(workflow_id, base_dir=base, create=False)
        synthetic_dir = workflow_dirs["synthetic_dir"]
        if synthetic_dir.exists():
            break
        workflow_dirs = None
    if workflow_dirs is None:
        print(
            "Synthetic dir not found. Tried under:\n  - ./workflow_results\n  - AutoRAG/workflow_results\n"
            "Pass --base-dir if your workflow results live elsewhere (e.g. /path/to/workflow_results)."
        )
        return False
    synthetic_dir = workflow_dirs["synthetic_dir"]

    chunks = _load_semantic_chunks(workflow_id, workflow_dirs)
    if not chunks:
        print(f"No semantic chunks found for workflow {workflow_id}")
        return False

    id_to_index = _build_chunk_id_to_index(chunks)
    print(f"Loaded {len(chunks)} chunks, {len(id_to_index)} ID mappings")

    # Files that may contain questions with context
    file_patterns = [
        f"evaluation-set_{workflow_id}.json",
        f"training-set_{workflow_id}.json",
        f"{workflow_id}_test.json",
        f"{workflow_id}_train.json",
        f"easy-questions-evaluation_{workflow_id}.json",
        f"moderate-questions-evaluation_{workflow_id}.json",
        f"difficult-questions-evaluation_{workflow_id}.json",
        f"easy-questions-training_{workflow_id}.json",
        f"moderate-questions-training_{workflow_id}.json",
        f"difficult-questions-training_{workflow_id}.json",
        f"easy-questions_{workflow_id}.json",
        f"moderate-questions_{workflow_id}.json",
        f"difficult-questions_{workflow_id}.json",
        f"synthetic-questions_{workflow_id}.json",
    ]
    migrated = 0
    for name in file_patterns:
        path = synthetic_dir / name
        if not path.exists():
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"  Skip {name}: {e}")
            continue
        if isinstance(data, list):
            questions = data
        elif isinstance(data, dict) and "questions" in data:
            questions = data["questions"]
        else:
            continue
        if not questions or not any(isinstance(q.get("context"), list) for q in questions):
            continue
        n = _convert_context_to_indices(questions, id_to_index)
        if n > 0:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"  Updated {name}: {n} questions")
            migrated += 1
    if migrated == 0:
        print("No files needed updating (context may already be indices or no questions with context).")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate workflow context from chunk IDs to indices.")
    parser.add_argument(
        "workflow_id",
        nargs="?",
        default=DEFAULT_WORKFLOW_ID,
        help=f"Workflow ID (default: {DEFAULT_WORKFLOW_ID})",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=None,
        help="Base directory for workflow_results (default: ./workflow_results)",
    )
    args = parser.parse_args()
    ok = migrate_workflow(args.workflow_id, base_dir=args.base_dir)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
