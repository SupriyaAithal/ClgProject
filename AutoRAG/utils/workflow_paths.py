"""
Utilities for managing workflow output directories and files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional


DEFAULT_ROOT = Path("./workflow_results")


def get_root(base_dir: Optional[Path] = None, create: bool = True) -> Path:
    """
    Return the root directory where workflow outputs are stored.

    Args:
        base_dir: Optional override path.
        create: Whether to create the directory if missing.
    """
    root = DEFAULT_ROOT if base_dir is None else Path(base_dir)
    if create:
        root.mkdir(parents=True, exist_ok=True)
    return root


def get_workflow_dirs(
    workflow_id: str,
    base_dir: Optional[Path] = None,
    create: bool = True,
) -> Dict[str, Path]:
    """
    Return canonical directories for a workflow.

    Keys:
        workflow_dir, chunks_dir, embeddings_dir, synthetic_dir,
        documents_dir, logs_dir.
    """
    root = get_root(base_dir, create=create)
    workflow_dir = root / workflow_id
    chunks_dir = workflow_dir / "chunks"
    embeddings_dir = workflow_dir / "embeddings"
    synthetic_dir = workflow_dir / "synthetic_dataset"
    documents_dir = workflow_dir / "documents"
    logs_dir = workflow_dir / "logs"

    if create:
        for directory in (workflow_dir, chunks_dir, embeddings_dir, synthetic_dir, documents_dir, logs_dir):
            directory.mkdir(parents=True, exist_ok=True)

    return {
        "workflow_dir": workflow_dir,
        "chunks_dir": chunks_dir,
        "embeddings_dir": embeddings_dir,
        "synthetic_dir": synthetic_dir,
        "documents_dir": documents_dir,
        "logs_dir": logs_dir,
    }


def workflow_file(
    workflow_id: str,
    relative_path: str | Path,
    base_dir: Optional[Path] = None,
    create_parent: bool = True,
) -> Path:
    """
    Return the path to a file within a workflow directory.
    """
    dirs = get_workflow_dirs(workflow_id, base_dir=base_dir, create=True)
    file_path = dirs["workflow_dir"] / relative_path
    if create_parent:
        file_path.parent.mkdir(parents=True, exist_ok=True)
    return file_path


def list_workflows(base_dir: Optional[Path] = None) -> Iterable[str]:
    """
    Yield workflow IDs available in the root directory.
    """
    root = get_root(base_dir, create=False)
    if not root.exists():
        return []
    return sorted(
        entry.name
        for entry in root.iterdir()
        if entry.is_dir()
    )

