"""
Bridge module for workflow_progress_manager - provides unified progress tracking interface
"""

import sys
from pathlib import Path
from enum import Enum

# Add AutoRAG directory to path so app/ can be imported
_current_dir = Path(__file__).parent
_project_root = _current_dir.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


class WorkflowStage(Enum):
    """Workflow stages for progress tracking"""
    INITIALIZING = "Initializing workflow"
    LOADING_MODELS = "Loading models"
    PROCESSING_DOCUMENTS = "Processing documents"
    CHUNKING = "Chunking documents"
    GENERATING_EMBEDDINGS = "Generating embeddings"
    STORING_VECTORS = "Storing vectors"
    FINALIZING = "Finalizing results"
    COMPLETED = "Completed"
    FAILED = "Failed"


# Import the singleton progress tracker
# Try both import paths to ensure singleton works regardless of how module is loaded
try:
    from simple_progress_tracker import (
        SimpleProgressTracker,
        get_progress_tracker,
        WorkflowProgress
    )
except ImportError:
    from AutoRAG.simple_progress_tracker import (
        SimpleProgressTracker,
        get_progress_tracker,
        WorkflowProgress
    )

# Alias for compatibility
WorkflowProgressManager = SimpleProgressTracker


def get_progress_manager() -> SimpleProgressTracker:
    """
    Get the global singleton progress manager instance.
    This ensures all parts of the application share the same progress data.
    """
    return get_progress_tracker()


__all__ = ['WorkflowProgressManager', 'get_progress_manager', 'WorkflowStage', 'WorkflowProgress']
