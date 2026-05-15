#!/usr/bin/env python3
"""
Simplified Progress Tracking System
Provides clean, reliable progress tracking for model comparison workflows
"""

import json
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Callable, List
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class WorkflowProgress:
    """Workflow progress data structure with stage tracking"""
    workflow_id: str
    status: str  # 'queued', 'running', 'completed', 'failed'
    progress_percent: int  # 0-100
    message: str  # Human readable status message
    current_stage: Optional[str] = None  # Current workflow stage name
    stage_progress: int = 0  # Progress within current stage (0-100)
    error: Optional[str] = None
    started_at: Optional[str] = None
    updated_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration: Optional[float] = None
    # Workflow metadata
    chunking_methods: List[str] = field(default_factory=list)
    embedding_models: List[str] = field(default_factory=list)
    uploaded_files: List[str] = field(default_factory=list)
    pubmed_documents: List[Any] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization with frontend-compatible field names"""
        result = {
            'workflow_id': self.workflow_id,
            'status': self.status,
            'progress_percent': self.progress_percent,
            'overall_progress': self.progress_percent,  # Alias for frontend compatibility
            'message': self.message,
            'current_stage': self.current_stage or 'Initializing workflow',
            'stage_progress': self.stage_progress,
            'error': self.error,
            'started_at': self.started_at,
            'updated_at': self.updated_at,
            'completed_at': self.completed_at,
            'duration': self.duration,
            'chunking_methods': self.chunking_methods,
            'embedding_models': self.embedding_models,
            'uploaded_files': self.uploaded_files,
            'pubmed_documents': self.pubmed_documents,
        }
        return result


class SimpleProgressTracker:
    """
    Simplified progress tracking system that focuses on reliability over features.
    Supports workflow stages for detailed UI updates.
    """

    def __init__(self, status_file: str = "./workflow_results/workflow_status.json"):
        self.status_file = Path(status_file)
        self.status_file.parent.mkdir(parents=True, exist_ok=True)
        self._progress_data: Dict[str, WorkflowProgress] = {}
        self._lock = threading.Lock()

        # Load existing status if available
        self._load_status()

    def _load_status(self) -> None:
        """Load existing workflow status from file"""
        if self.status_file.exists():
            try:
                with open(self.status_file, 'r') as f:
                    data = json.load(f)

                # Convert to WorkflowProgress objects
                for workflow_id, workflow_data in data.items():
                    if isinstance(workflow_data, dict):
                        # Extract fields with backward compatibility
                        progress = WorkflowProgress(
                            workflow_id=workflow_id,
                            status=workflow_data.get('status', 'unknown'),
                            progress_percent=int(workflow_data.get('progress_percent',
                                                 workflow_data.get('overall_progress', 0))),
                            message=workflow_data.get('message',
                                   workflow_data.get('progress', 'No status available')),
                            current_stage=workflow_data.get('current_stage'),
                            stage_progress=int(workflow_data.get('stage_progress', 0)),
                            error=workflow_data.get('error'),
                            started_at=workflow_data.get('started_at',
                                      workflow_data.get('created_at')),
                            updated_at=workflow_data.get('updated_at'),
                            completed_at=workflow_data.get('completed_at'),
                            duration=workflow_data.get('duration'),
                            chunking_methods=workflow_data.get('chunking_methods', []),
                            embedding_models=workflow_data.get('embedding_models', []),
                            uploaded_files=workflow_data.get('uploaded_files', []),
                            pubmed_documents=workflow_data.get('pubmed_documents', []),
                        )
                        self._progress_data[workflow_id] = progress

            except Exception as e:
                logger.error(f"Error loading workflow status: {e}")

    def _save_status(self) -> None:
        """Save current progress data to file"""
        try:
            data = {}
            for workflow_id, progress in self._progress_data.items():
                data[workflow_id] = progress.to_dict()

            with open(self.status_file, 'w') as f:
                json.dump(data, f, indent=2, default=str)
        except Exception as e:
            logger.error(f"Error saving workflow status: {e}")

    def create_workflow(self, workflow_id: str, message: str = "Workflow created",
                       chunking_methods: List[str] = None,
                       embedding_models: List[str] = None,
                       uploaded_files: List[str] = None,
                       pubmed_documents: List[Any] = None,
                       **kwargs) -> None:
        """Create a new workflow with initial status and metadata"""
        with self._lock:
            progress = WorkflowProgress(
                workflow_id=workflow_id,
                status='queued',
                progress_percent=0,
                message=message,
                current_stage='Initializing workflow',
                stage_progress=0,
                started_at=datetime.now().isoformat(),
                updated_at=datetime.now().isoformat(),
                chunking_methods=chunking_methods or [],
                embedding_models=embedding_models or [],
                uploaded_files=uploaded_files or [],
                pubmed_documents=pubmed_documents or [],
            )
            self._progress_data[workflow_id] = progress
            self._save_status()
            logger.info(f"Created workflow {workflow_id}: {message}")

    def start_workflow(self, workflow_id: str, message: str = "Starting workflow...") -> None:
        """Mark workflow as started"""
        with self._lock:
            if workflow_id in self._progress_data:
                progress = self._progress_data[workflow_id]
                progress.status = 'running'
                progress.progress_percent = 5
                progress.message = message
                progress.current_stage = 'Loading models'
                progress.stage_progress = 0
                progress.updated_at = datetime.now().isoformat()
                self._save_status()
                logger.info(f"Started workflow {workflow_id}: {message}")
            else:
                # Create workflow if it doesn't exist
                self.create_workflow(workflow_id, message)
                self._progress_data[workflow_id].status = 'running'
                self._save_status()

    def update_progress(self, workflow_id: str, progress_percent: int, message: str,
                       current_stage: str = None) -> None:
        """Update workflow progress with optional stage"""
        with self._lock:
            if workflow_id in self._progress_data:
                progress = self._progress_data[workflow_id]
                progress.status = 'running'
                progress.progress_percent = max(0, min(100, progress_percent))
                progress.message = message
                if current_stage:
                    progress.current_stage = current_stage
                progress.updated_at = datetime.now().isoformat()
                self._save_status()
                logger.info(f"Progress {workflow_id}: {progress_percent}% - {message}")

    def update_stage(self, workflow_id: str, stage: Any, stage_progress: int = 0,
                    message: str = None) -> None:
        """Update the current workflow stage"""
        with self._lock:
            if workflow_id in self._progress_data:
                progress = self._progress_data[workflow_id]
                progress.status = 'running'

                # Handle WorkflowStage enum or string
                stage_name = stage.value if hasattr(stage, 'value') else str(stage)
                progress.current_stage = stage_name
                progress.stage_progress = max(0, min(100, stage_progress))

                if message:
                    progress.message = message
                else:
                    progress.message = f"{stage_name}..."

                # Calculate overall progress based on stage
                stage_order = [
                    'Initializing workflow',
                    'Loading models',
                    'Processing documents',
                    'Chunking documents',
                    'Generating embeddings',
                    'Storing vectors',
                    'Finalizing results',
                    'Completed'
                ]
                try:
                    stage_idx = stage_order.index(stage_name)
                    # Each stage contributes ~12.5% to overall progress
                    base_progress = int((stage_idx / len(stage_order)) * 100)
                    stage_contribution = int((stage_progress / 100) * (100 / len(stage_order)))
                    progress.progress_percent = min(99, base_progress + stage_contribution)
                except ValueError:
                    # Unknown stage, just use stage_progress
                    pass

                progress.updated_at = datetime.now().isoformat()
                self._save_status()
                logger.info(f"Stage {workflow_id}: {stage_name} ({stage_progress}%)")

    def complete_workflow(self, workflow_id: str, message: str = "Workflow completed successfully",
                         duration: float = None) -> None:
        """Mark workflow as completed"""
        with self._lock:
            if workflow_id in self._progress_data:
                progress = self._progress_data[workflow_id]
                progress.status = 'completed'
                progress.progress_percent = 100
                progress.message = message
                progress.current_stage = 'Completed'
                progress.stage_progress = 100
                progress.updated_at = datetime.now().isoformat()
                progress.completed_at = datetime.now().isoformat()
                if duration is not None:
                    progress.duration = duration
                elif progress.started_at:
                    # Calculate duration from start time
                    try:
                        start = datetime.fromisoformat(progress.started_at)
                        progress.duration = (datetime.now() - start).total_seconds()
                    except:
                        pass
                self._save_status()
                logger.info(f"Completed workflow {workflow_id}: {message}")

    def fail_workflow(self, workflow_id: str, error: str, message: str = "Workflow failed") -> None:
        """Mark workflow as failed"""
        with self._lock:
            if workflow_id in self._progress_data:
                progress = self._progress_data[workflow_id]
                progress.status = 'failed'
                progress.message = message
                progress.current_stage = 'Failed'
                progress.error = error
                progress.updated_at = datetime.now().isoformat()
                progress.completed_at = datetime.now().isoformat()
                if progress.started_at:
                    try:
                        start = datetime.fromisoformat(progress.started_at)
                        progress.duration = (datetime.now() - start).total_seconds()
                    except:
                        pass
                self._save_status()
                logger.error(f"Failed workflow {workflow_id}: {error}")

    def get_progress(self, workflow_id: str) -> Optional[WorkflowProgress]:
        """Get current progress for a workflow"""
        with self._lock:
            return self._progress_data.get(workflow_id)

    def get_progress_dict(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        """Get current progress as dictionary with frontend-compatible field names"""
        with self._lock:
            progress = self._progress_data.get(workflow_id)
            return progress.to_dict() if progress else None

    def list_workflows(self) -> Dict[str, WorkflowProgress]:
        """Get all workflow progress data"""
        with self._lock:
            return self._progress_data.copy()

    def create_progress_callback(self, workflow_id: str) -> Callable[[str, int], None]:
        """Create a progress callback function for a workflow"""
        def progress_callback(message: str, progress_percent: int = None) -> None:
            # Infer stage from message content
            stage = None
            if 'initializ' in message.lower():
                stage = 'Initializing workflow'
            elif 'load' in message.lower() and 'model' in message.lower():
                stage = 'Loading models'
            elif 'process' in message.lower() and 'document' in message.lower():
                stage = 'Processing documents'
            elif 'chunk' in message.lower():
                stage = 'Chunking documents'
            elif 'embed' in message.lower() or 'generat' in message.lower():
                stage = 'Generating embeddings'
            elif 'stor' in message.lower() or 'vector' in message.lower() or 'sav' in message.lower():
                stage = 'Storing vectors'
            elif 'final' in message.lower() or 'complet' in message.lower():
                stage = 'Finalizing results'

            if progress_percent is not None:
                self.update_progress(workflow_id, progress_percent, message, stage)
            else:
                # Estimate percentage based on message content
                if 'starting' in message.lower() or 'initializing' in message.lower():
                    percent = 5
                elif 'loading' in message.lower():
                    percent = 10
                elif 'processing' in message.lower():
                    percent = 25
                elif 'chunking' in message.lower():
                    percent = 40
                elif 'embedding' in message.lower() or 'generating' in message.lower():
                    percent = 60
                elif 'storing' in message.lower() or 'saving' in message.lower():
                    percent = 85
                elif 'finalizing' in message.lower():
                    percent = 95
                else:
                    percent = 50  # Default middle progress

                self.update_progress(workflow_id, percent, message, stage)

        return progress_callback


# Global progress tracker instance
_global_tracker: Optional[SimpleProgressTracker] = None
_tracker_lock = threading.Lock()


def get_progress_tracker() -> SimpleProgressTracker:
    """Get or create the global progress tracker instance (thread-safe singleton)"""
    global _global_tracker
    if _global_tracker is None:
        with _tracker_lock:
            # Double-check locking pattern
            if _global_tracker is None:
                _global_tracker = SimpleProgressTracker()
    return _global_tracker


def track_workflow_progress(workflow_id: str, func: Callable, *args, **kwargs) -> Any:
    """
    Decorator/wrapper function to track progress for any workflow function

    Usage:
        result = track_workflow_progress('my_workflow_id', my_function, arg1, arg2)
    """
    tracker = get_progress_tracker()

    try:
        tracker.create_workflow(workflow_id, "Workflow initialized")
        tracker.start_workflow(workflow_id, "Starting workflow execution")

        # Create progress callback and add it to kwargs if the function accepts it
        progress_callback = tracker.create_progress_callback(workflow_id)
        if 'progress_callback' in func.__code__.co_varnames:
            kwargs['progress_callback'] = progress_callback

        # Execute the function
        result = func(*args, **kwargs)

        tracker.complete_workflow(workflow_id, "Workflow completed successfully")
        return result

    except Exception as e:
        tracker.fail_workflow(workflow_id, str(e), "Workflow execution failed")
        raise


if __name__ == "__main__":
    # Simple test
    tracker = SimpleProgressTracker("/tmp/test_progress.json")

    # Test workflow
    workflow_id = "test_123"
    tracker.create_workflow(workflow_id, "Test workflow created",
                           chunking_methods=['recursive', 'semantic'],
                           embedding_models=['model1', 'model2'])
    tracker.start_workflow(workflow_id, "Starting test")

    import time
    stages = ['Processing documents', 'Chunking documents', 'Generating embeddings',
              'Storing vectors', 'Finalizing results']
    for i, stage in enumerate(stages):
        tracker.update_stage(workflow_id, stage, 50, f"Working on {stage}")
        time.sleep(0.5)

    tracker.complete_workflow(workflow_id, "Test completed")

    # Check result
    progress = tracker.get_progress_dict(workflow_id)
    print(f"Final progress: {progress}")
