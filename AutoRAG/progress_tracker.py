"""
Progress tracking system for fine-tuning and evaluation workflow.

This module provides a simple file-based progress tracking system that allows
the UI to poll for detailed status updates during fine-tuning and evaluation.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime
from threading import Lock

logger = logging.getLogger(__name__)


class ProgressTracker:
    """
    Tracks fine-tuning and evaluation progress for a workflow.

    Uses a JSON file to store progress that can be read by the UI
    via API endpoints.
    """

    def __init__(self, workflow_id: str, output_dir: str = "./progress"):
        """
        Initialize progress tracker.

        Args:
            workflow_id: Unique workflow identifier
            output_dir: Directory to store progress files
        """
        self.workflow_id = workflow_id
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.progress_file = self.output_dir / f"progress_{workflow_id}.json"
        self._lock = Lock()

        # Initialize progress state
        self._initialize_progress()

    def _initialize_progress(self):
        """Initialize progress file with default state"""
        initial_state = {
            "workflow_id": self.workflow_id,
            "status": "not_started",
            "started_at": None,
            "updated_at": datetime.now().isoformat(),
            "stage": None,
            "model": None,
            "current": 0,
            "total": 0,
            "epoch": 0,
            "total_epochs": 0,
            "models_status": {},
            "evaluation_metrics": {},
            "error": None
        }

        with self._lock:
            with open(self.progress_file, 'w') as f:
                json.dump(initial_state, f, indent=2)

    def update_progress(
        self,
        status: Optional[str] = None,
        stage: Optional[str] = None,
        model: Optional[str] = None,
        current: Optional[int] = None,
        total: Optional[int] = None,
        epoch: Optional[int] = None,
        total_epochs: Optional[int] = None,
        models_status: Optional[Dict[str, str]] = None,
        evaluation_metrics: Optional[Dict] = None,
        error: Optional[str] = None
    ):
        """
        Update progress information.

        Args:
            status: Overall status (not_started, in_progress, completed, error)
            stage: Current stage name (e.g., "Preparing training data")
            model: Current model being processed
            current: Current item number (e.g., model 2)
            total: Total items (e.g., 3 models)
            epoch: Current training epoch
            total_epochs: Total training epochs
            models_status: Status of each model {model_name: status}
            evaluation_metrics: Evaluation metrics by dimension
            error: Error message if status is error
        """
        with self._lock:
            # Read current progress
            try:
                with open(self.progress_file, 'r') as f:
                    progress = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                progress = {}

            # Update fields that are provided
            if status is not None:
                progress['status'] = status
                if status == 'in_progress' and not progress.get('started_at'):
                    progress['started_at'] = datetime.now().isoformat()

            if stage is not None:
                progress['stage'] = stage

            if model is not None:
                progress['model'] = model

            if current is not None:
                progress['current'] = current

            if total is not None:
                progress['total'] = total

            if epoch is not None:
                progress['epoch'] = epoch

            if total_epochs is not None:
                progress['total_epochs'] = total_epochs

            if models_status is not None:
                if 'models_status' not in progress:
                    progress['models_status'] = {}
                progress['models_status'].update(models_status)

            if evaluation_metrics is not None:
                progress['evaluation_metrics'] = evaluation_metrics

            if error is not None:
                progress['error'] = error

            # Always update timestamp
            progress['updated_at'] = datetime.now().isoformat()

            # Write updated progress
            with open(self.progress_file, 'w') as f:
                json.dump(progress, f, indent=2)

    def get_progress(self) -> Dict[str, Any]:
        """
        Get current progress state.

        Returns:
            Dictionary containing current progress information
        """
        with self._lock:
            try:
                with open(self.progress_file, 'r') as f:
                    return json.load(f)
            except (FileNotFoundError, json.JSONDecodeError) as e:
                logger.error(f"Error reading progress file: {e}")
                return {
                    "workflow_id": self.workflow_id,
                    "status": "error",
                    "error": "Could not read progress file"
                }

    def mark_completed(self):
        """Mark the workflow as completed"""
        self.update_progress(
            status="completed",
            stage="Completed"
        )

    def mark_failed(self, error_message: str):
        """Mark the workflow as failed"""
        self.update_progress(
            status="error",
            error=error_message
        )

    def cleanup(self):
        """Remove progress file"""
        try:
            if self.progress_file.exists():
                self.progress_file.unlink()
        except Exception as e:
            logger.error(f"Error cleaning up progress file: {e}")


# Global registry of progress trackers
_progress_trackers: Dict[str, ProgressTracker] = {}
_registry_lock = Lock()


def get_or_create_tracker(workflow_id: str) -> ProgressTracker:
    """
    Get existing tracker or create new one for workflow.

    Args:
        workflow_id: Workflow identifier

    Returns:
        ProgressTracker instance
    """
    with _registry_lock:
        if workflow_id not in _progress_trackers:
            _progress_trackers[workflow_id] = ProgressTracker(workflow_id)
        return _progress_trackers[workflow_id]


def get_tracker(workflow_id: str) -> Optional[ProgressTracker]:
    """
    Get existing tracker for workflow.

    Args:
        workflow_id: Workflow identifier

    Returns:
        ProgressTracker instance or None if not found
    """
    with _registry_lock:
        return _progress_trackers.get(workflow_id)


def cleanup_tracker(workflow_id: str):
    """
    Remove tracker from registry and cleanup files.

    Args:
        workflow_id: Workflow identifier
    """
    with _registry_lock:
        if workflow_id in _progress_trackers:
            _progress_trackers[workflow_id].cleanup()
            del _progress_trackers[workflow_id]
