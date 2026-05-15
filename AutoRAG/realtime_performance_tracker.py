#!/usr/bin/env python3
"""
Real-time Performance Tracker
Tracks vector indexing performance metrics in real-time during workflow execution.
"""

import json
import time
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
import threading

logger = logging.getLogger(__name__)

@dataclass
class PerformanceMetric:
    """Single performance measurement."""
    workflow_id: str
    technology: str
    operation: str  # 'embedding_generation', 'vector_storage', 'index_creation', 'search_test', 'add_vectors', 'search', 'update_vectors', 'delete_vectors'
    model_name: str = "Unknown"  # For embedding models like PubMedBERT, BGE-Large, etc.
    start_time: float = 0.0
    end_time: float = 0.0
    duration: float = 0.0
    vector_count: int = 0
    dimension: int = 0
    batch_size: int = 0
    progress_percent: float = 0.0
    current_vectors: int = 0
    success: bool = True
    error_message: Optional[str] = None
    throughput: Optional[float] = None  # vectors/second
    memory_usage_mb: Optional[float] = None
    cpu_usage_percent: Optional[float] = None
    quality_score: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

class RealTimePerformanceTracker:
    """Real-time performance metrics tracker."""
    
    def __init__(self, output_dir: str = "./realtime_performance"):
        """Initialize performance tracker."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.current_metrics: Dict[str, List[PerformanceMetric]] = {}
        self.active_operations: Dict[str, PerformanceMetric] = {}  # operation_id -> active metric
        self.lock = threading.Lock()
        
        # Current workflow tracking
        self.active_workflows: Dict[str, Dict[str, Any]] = {}
        
        # Vector indexing specific tracking
        self.embedding_progress: Dict[str, Dict[str, Any]] = {}  # workflow_id -> {model -> progress}
        self.vector_storage_progress: Dict[str, Dict[str, Any]] = {}  # workflow_id -> storage progress
        
        logger.info(f"Real-time performance tracker initialized: {self.output_dir}")
    
    def start_workflow_tracking(self, workflow_id: str, enabled_technologies: List[str]) -> None:
        """Start tracking a new workflow."""
        with self.lock:
            self.active_workflows[workflow_id] = {
                'start_time': time.time(),
                'enabled_technologies': enabled_technologies,
                'current_stage': 'initialized',
                'metrics': []
            }
            self.current_metrics[workflow_id] = []
        
        logger.info(f"Started tracking workflow {workflow_id} with technologies: {enabled_technologies}")
    
    def update_workflow_stage(self, workflow_id: str, stage: str) -> None:
        """Update current workflow stage."""
        with self.lock:
            if workflow_id in self.active_workflows:
                self.active_workflows[workflow_id]['current_stage'] = stage
                logger.info(f"Workflow {workflow_id} stage: {stage}")
    
    def start_vector_operation(self, workflow_id: str, operation: str, technology: str,
                              model_name: str, vector_count: int, dimension: int = 0,
                              batch_size: int = 0) -> str:
        """Start monitoring a vector indexing operation."""
        operation_id = f"{workflow_id}_{operation}_{technology}_{model_name}_{int(time.time())}"
        
        metric = PerformanceMetric(
            workflow_id=workflow_id,
            technology=technology,
            operation=operation,
            model_name=model_name,
            start_time=time.time(),
            vector_count=vector_count,
            dimension=dimension,
            batch_size=batch_size,
            metadata={'operation_id': operation_id}
        )
        
        with self.lock:
            self.active_operations[operation_id] = metric
            
            # Initialize progress tracking
            if operation == 'embedding_generation':
                if workflow_id not in self.embedding_progress:
                    self.embedding_progress[workflow_id] = {}
                self.embedding_progress[workflow_id][model_name] = {
                    'operation_id': operation_id,
                    'progress': 0.0,
                    'status': 'started',
                    'current_vectors': 0
                }
        
        logger.info(f"Started monitoring {operation} for {model_name} using {technology}")
        return operation_id
    
    def update_operation_progress(self, operation_id: str, progress_percent: float,
                                 current_vectors: int = 0, memory_usage_mb: float = None,
                                 cpu_usage_percent: float = None) -> None:
        """Update progress of an active operation."""
        with self.lock:
            if operation_id in self.active_operations:
                metric = self.active_operations[operation_id]
                metric.progress_percent = min(100.0, max(0.0, progress_percent))
                metric.current_vectors = current_vectors
                
                if current_vectors > 0:
                    elapsed = time.time() - metric.start_time
                    if elapsed > 0:
                        metric.throughput = current_vectors / elapsed
                
                if memory_usage_mb is not None:
                    metric.memory_usage_mb = memory_usage_mb
                if cpu_usage_percent is not None:
                    metric.cpu_usage_percent = cpu_usage_percent
                
                # Update specific progress tracking
                if metric.operation == 'embedding_generation':
                    workflow_id = metric.workflow_id
                    model_name = metric.model_name
                    if (workflow_id in self.embedding_progress and 
                        model_name in self.embedding_progress[workflow_id]):
                        self.embedding_progress[workflow_id][model_name].update({
                            'progress': progress_percent,
                            'current_vectors': current_vectors,
                            'throughput': metric.throughput,
                            'memory_usage_mb': memory_usage_mb
                        })
        
        # Save progress for real-time access
        self._save_current_metrics()
    
    def complete_vector_operation(self, operation_id: str, success: bool = True,
                                 error_message: str = None, quality_score: float = None) -> None:
        """Complete monitoring of a vector indexing operation."""
        with self.lock:
            if operation_id in self.active_operations:
                metric = self.active_operations[operation_id]
                metric.end_time = time.time()
                metric.duration = metric.end_time - metric.start_time
                metric.success = success
                metric.error_message = error_message
                metric.quality_score = quality_score
                metric.progress_percent = 100.0 if success else metric.progress_percent
                
                # Calculate final throughput
                if metric.duration > 0 and metric.vector_count > 0:
                    metric.throughput = metric.vector_count / metric.duration
                
                # Move to completed metrics
                if metric.workflow_id not in self.current_metrics:
                    self.current_metrics[metric.workflow_id] = []
                self.current_metrics[metric.workflow_id].append(metric)
                
                # Update progress tracking
                if metric.operation == 'embedding_generation':
                    workflow_id = metric.workflow_id
                    model_name = metric.model_name
                    if (workflow_id in self.embedding_progress and 
                        model_name in self.embedding_progress[workflow_id]):
                        self.embedding_progress[workflow_id][model_name].update({
                            'status': 'completed' if success else 'failed',
                            'progress': 100.0 if success else self.embedding_progress[workflow_id][model_name]['progress'],
                            'duration': metric.duration,
                            'throughput': metric.throughput,
                            'quality_score': quality_score
                        })
                
                # Remove from active operations
                del self.active_operations[operation_id]
        
        # Save immediately
        self._save_current_metrics()
        logger.info(f"Completed monitoring {operation_id}: {'success' if success else 'failed'}")
    
    def get_active_operations(self) -> List[Dict[str, Any]]:
        """Get list of currently active operations."""
        with self.lock:
            return [metric.to_dict() for metric in self.active_operations.values()]
    
    def get_embedding_progress(self, workflow_id: str) -> Dict[str, Any]:
        """Get embedding generation progress for a workflow."""
        with self.lock:
            return self.embedding_progress.get(workflow_id, {})
    
    def record_metric(self, workflow_id: str, technology: str, operation: str, 
                     start_time: float, end_time: float, vector_count: int,
                     success: bool = True, error_message: str = None,
                     metadata: Dict[str, Any] = None) -> None:
        """Record a performance metric."""
        
        metric = PerformanceMetric(
            workflow_id=workflow_id,
            technology=technology,
            operation=operation,
            start_time=start_time,
            end_time=end_time,
            duration=end_time - start_time,
            vector_count=vector_count,
            success=success,
            error_message=error_message,
            metadata=metadata or {}
        )
        
        with self.lock:
            if workflow_id not in self.current_metrics:
                self.current_metrics[workflow_id] = []
            
            self.current_metrics[workflow_id].append(metric)
            
            if workflow_id in self.active_workflows:
                self.active_workflows[workflow_id]['metrics'].append(metric)
        
        # Save immediately for real-time access
        self._save_current_metrics()
        
        logger.info(f"Recorded {operation} metric for {technology}: {metric.duration:.3f}s ({vector_count} vectors)")
    
    def get_current_performance_data(self) -> Dict[str, Any]:
        """Get current performance data for dashboard."""
        with self.lock:
            if not self.current_metrics:
                return {
                    "summary": {
                        "avg_search_time": 0.0,
                        "avg_index_time": 0.0,
                        "total_vectors": 0,
                        "avg_accuracy": 0.0
                    },
                    "performance_data": {
                        "search_times": {},
                        "index_times": {}
                    },
                    "rankings": {
                        "search": [],
                        "index": []
                    },
                    "detailed_metrics": [],
                    "active_workflows": {}
                }
            
            # Aggregate metrics from all workflows
            all_metrics = []
            for workflow_metrics in self.current_metrics.values():
                all_metrics.extend(workflow_metrics)
            
            # Process metrics by technology and operation
            tech_data = {}
            for metric in all_metrics:
                if not metric.success:
                    continue
                    
                tech = metric.technology
                if tech not in tech_data:
                    tech_data[tech] = {
                        'add_vectors': [],
                        'search': [],
                        'embedding_generation': [],
                        'vector_storage': [],
                        'index_creation': [],
                        'search_test': [],
                        'total_vectors': 0
                    }
                
                # Ensure the operation key exists
                if metric.operation not in tech_data[tech]:
                    tech_data[tech][metric.operation] = []
                
                tech_data[tech][metric.operation].append(metric.duration)
                tech_data[tech]['total_vectors'] += metric.vector_count
            
            # Calculate averages
            search_times = {}
            index_times = {}
            detailed_metrics = []
            
            for tech, data in tech_data.items():
                # Average search time (search + search_test)
                search_durations = data.get('search', []) + data.get('search_test', [])
                avg_search_time = sum(search_durations) / len(search_durations) if search_durations else 0
                search_times[tech] = avg_search_time
                
                # Average index time (add_vectors + embedding_generation + vector_storage)
                index_durations = (data.get('add_vectors', []) + 
                                 data.get('embedding_generation', []) + 
                                 data.get('vector_storage', []) + 
                                 data.get('index_creation', []))
                avg_index_time = sum(index_durations) / len(index_durations) if index_durations else 0
                index_times[tech] = avg_index_time
                
                # Detailed metrics
                detailed_metrics.append({
                    "technology": tech,
                    "search_time": avg_search_time,
                    "index_time": avg_index_time,
                    "accuracy": 1.0,  # Placeholder - could be calculated from successful operations
                    "reliability": len(index_durations) / max(1, len(data.get('add_vectors', [])) + len(search_durations)),
                    "status": "online",
                    "total_vectors": data['total_vectors']
                })
            
            # Create rankings
            search_rankings = sorted(detailed_metrics, key=lambda x: x["search_time"] if x["search_time"] > 0 else float('inf'))
            index_rankings = sorted(detailed_metrics, key=lambda x: x["index_time"] if x["index_time"] > 0 else float('inf'))
            
            # Calculate summary
            total_vectors = sum(data['total_vectors'] for data in tech_data.values())
            avg_search_time = sum(search_times.values()) / len(search_times) if search_times else 0
            avg_index_time = sum(index_times.values()) / len(index_times) if index_times else 0
            
            return {
                "summary": {
                    "avg_search_time": avg_search_time,
                    "avg_index_time": avg_index_time,
                    "total_vectors": total_vectors,
                    "avg_accuracy": 1.0,
                    "active_operations": len(self.active_operations),
                    "active_workflows": len(self.active_workflows)
                },
                "performance_data": {
                    "search_times": search_times,
                    "index_times": index_times
                },
                "rankings": {
                    "search": [
                        {
                            "technology": m["technology"],
                            "average_time": m["search_time"],
                            "reliability": m["reliability"]
                        }
                        for m in search_rankings
                    ],
                    "index": [
                        {
                            "technology": m["technology"],
                            "average_time": m["index_time"],
                            "reliability": m["reliability"]
                        }
                        for m in index_rankings
                    ]
                },
                "detailed_metrics": detailed_metrics,
                "active_workflows": dict(self.active_workflows),
                "active_operations": [metric.to_dict() for metric in self.active_operations.values()],
                "embedding_progress": dict(self.embedding_progress),
                "vector_storage_progress": dict(self.vector_storage_progress)
            }
    
    def finish_workflow_tracking(self, workflow_id: str) -> None:
        """Finish tracking a workflow."""
        with self.lock:
            if workflow_id in self.active_workflows:
                self.active_workflows[workflow_id]['end_time'] = time.time()
                self.active_workflows[workflow_id]['current_stage'] = 'completed'
        
        # Save final metrics
        self._save_workflow_metrics(workflow_id)
        logger.info(f"Finished tracking workflow {workflow_id}")
    
    def _save_current_metrics(self) -> None:
        """Save current metrics to file for real-time access."""
        try:
            metrics_file = self.output_dir / "current_metrics.json"
            current_data = self.get_current_performance_data()
            
            with open(metrics_file, 'w') as f:
                json.dump(current_data, f, indent=2, default=str)
                
        except Exception as e:
            logger.error(f"Error saving current metrics: {e}")
    
    def _save_workflow_metrics(self, workflow_id: str) -> None:
        """Save individual workflow metrics."""
        try:
            if workflow_id not in self.current_metrics:
                return
                
            workflow_file = self.output_dir / f"workflow_{workflow_id}.json"
            metrics_data = {
                'workflow_id': workflow_id,
                'metrics': [metric.to_dict() for metric in self.current_metrics[workflow_id]],
                'workflow_info': self.active_workflows.get(workflow_id, {}),
                'saved_at': datetime.now().isoformat()
            }
            
            with open(workflow_file, 'w') as f:
                json.dump(metrics_data, f, indent=2, default=str)
                
        except Exception as e:
            logger.error(f"Error saving workflow metrics: {e}")
    
    def clear_old_data(self, keep_last_n_workflows: int = 10) -> None:
        """Clear old workflow data to prevent memory buildup."""
        with self.lock:
            # Keep only the most recent workflows
            if len(self.current_metrics) > keep_last_n_workflows:
                sorted_workflows = sorted(
                    self.active_workflows.items(),
                    key=lambda x: x[1].get('start_time', 0),
                    reverse=True
                )
                
                workflows_to_keep = {wf_id for wf_id, _ in sorted_workflows[:keep_last_n_workflows]}
                
                # Remove old workflows
                workflows_to_remove = set(self.current_metrics.keys()) - workflows_to_keep
                for wf_id in workflows_to_remove:
                    if wf_id in self.current_metrics:
                        del self.current_metrics[wf_id]
                    if wf_id in self.active_workflows:
                        del self.active_workflows[wf_id]
                
                logger.info(f"Cleared {len(workflows_to_remove)} old workflows from memory")

# Global instance
_global_tracker = None

def get_performance_tracker() -> RealTimePerformanceTracker:
    """Get the global performance tracker instance."""
    global _global_tracker
    if _global_tracker is None:
        _global_tracker = RealTimePerformanceTracker()
    return _global_tracker

class PerformanceContext:
    """Context manager for tracking operation performance."""
    
    def __init__(self, workflow_id: str, technology: str, operation: str, 
                 vector_count: int, metadata: Dict[str, Any] = None):
        self.workflow_id = workflow_id
        self.technology = technology
        self.operation = operation
        self.vector_count = vector_count
        self.metadata = metadata or {}
        self.start_time = None
        self.tracker = get_performance_tracker()
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        end_time = time.time()
        success = exc_type is None
        error_message = str(exc_val) if exc_val else None
        
        self.tracker.record_metric(
            workflow_id=self.workflow_id,
            technology=self.technology,
            operation=self.operation,
            start_time=self.start_time,
            end_time=end_time,
            vector_count=self.vector_count,
            success=success,
            error_message=error_message,
            metadata=self.metadata
        )

class VectorOperationContext:
    """Context manager for tracking vector indexing operations with progress."""
    
    def __init__(self, workflow_id: str, operation: str, technology: str,
                 model_name: str, vector_count: int, dimension: int = 0,
                 batch_size: int = 0):
        self.workflow_id = workflow_id
        self.operation = operation
        self.technology = technology
        self.model_name = model_name
        self.vector_count = vector_count
        self.dimension = dimension
        self.batch_size = batch_size
        self.operation_id = None
        self.tracker = get_performance_tracker()
    
    def __enter__(self):
        self.operation_id = self.tracker.start_vector_operation(
            self.workflow_id, self.operation, self.technology,
            self.model_name, self.vector_count, self.dimension, self.batch_size
        )
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        success = exc_type is None
        error_message = str(exc_val) if exc_val else None
        self.tracker.complete_vector_operation(
            self.operation_id, success, error_message
        )
    
    def update_progress(self, progress_percent: float, current_vectors: int = 0,
                       memory_usage_mb: float = None, cpu_usage_percent: float = None):
        """Update operation progress."""
        self.tracker.update_operation_progress(
            self.operation_id, progress_percent, current_vectors, 
            memory_usage_mb, cpu_usage_percent
        ) 