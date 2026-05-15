"""Monitoring and logging utilities for evaluation process"""

import time
import logging
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path

logger = logging.getLogger(__name__)

@dataclass
class MetricStats:
    """Statistics for a single metric"""
    total_time: float = 0.0
    count: int = 0
    errors: int = 0
    min_time: float = float('inf')
    max_time: float = 0.0
    
    @property
    def average_time(self) -> float:
        """Calculate average processing time"""
        return self.total_time / self.count if self.count > 0 else 0.0
    
    def update(self, duration: float, error: bool = False):
        """Update statistics with new measurement"""
        self.total_time += duration
        self.count += 1
        if error:
            self.errors += 1
        self.min_time = min(self.min_time, duration)
        self.max_time = max(self.max_time, duration)
        
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "total_time": round(self.total_time, 3),
            "count": self.count,
            "errors": self.errors,
            "min_time": round(self.min_time, 3),
            "max_time": round(self.max_time, 3),
            "average_time": round(self.average_time, 3),
            "error_rate": round(self.errors / self.count * 100, 2) if self.count > 0 else 0
        }

@dataclass
class EvaluationMonitor:
    """Monitors evaluation process performance and progress"""
    
    workflow_id: str
    output_dir: str = "evaluation_results"
    start_time: float = field(default_factory=time.time)
    metrics: Dict[str, MetricStats] = field(default_factory=dict)
    current_model: str = ""
    current_step: int = 0
    total_steps: int = 0
    
    def __post_init__(self):
        """Initialize monitoring directory"""
        self.monitor_dir = Path(self.output_dir) / "monitoring"
        self.monitor_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize metric stats
        for metric in [
            "retrieval",
            "answer_generation",
            "precision",
            "answer_relevancy",
            "faithfulness",
            "answer_similarity",
            "visualization"
        ]:
            self.metrics[metric] = MetricStats()
            
        self._save_status()
    
    def start_model_evaluation(self, model_name: str, current: int, total: int):
        """Start evaluation for a new model"""
        self.current_model = model_name
        self.current_step = current
        self.total_steps = total
        logger.info(f"Starting evaluation of {model_name} ({current}/{total})")
        self._save_status()
    
    def record_metric(self, metric: str, duration: float, error: bool = False):
        """Record metric measurement"""
        if metric not in self.metrics:
            self.metrics[metric] = MetricStats()
        
        self.metrics[metric].update(duration, error)
        self._save_status()
        
        if error:
            logger.error(f"Error in {metric} for {self.current_model}")
        else:
            logger.debug(f"{metric} completed in {duration:.3f}s for {self.current_model}")
    
    def get_progress(self) -> Dict[str, Any]:
        """Get current progress"""
        elapsed = time.time() - self.start_time
        return {
            "workflow_id": self.workflow_id,
            "current_model": self.current_model,
            "progress": {
                "current": self.current_step,
                "total": self.total_steps,
                "percent": round(self.current_step / self.total_steps * 100, 1) if self.total_steps > 0 else 0
            },
            "timing": {
                "elapsed": round(elapsed, 1),
                "estimated_remaining": round(
                    (elapsed / self.current_step * self.total_steps - elapsed)
                    if self.current_step > 0 else 0,
                    1
                )
            },
            "metrics": {
                name: stats.to_dict()
                for name, stats in self.metrics.items()
            }
        }
    
    def _save_status(self):
        """Save current status to file"""
        status_file = self.monitor_dir / f"{self.workflow_id}_status.json"
        with open(status_file, 'w') as f:
            json.dump(self.get_progress(), f, indent=2)
    
    def complete(self):
        """Mark evaluation as complete"""
        logger.info(f"Evaluation completed in {time.time() - self.start_time:.1f}s")
        self._save_status()
        
        # Save final report
        report = {
            "workflow_id": self.workflow_id,
            "timing": {
                "start_time": datetime.fromtimestamp(self.start_time).isoformat(),
                "end_time": datetime.fromtimestamp(time.time()).isoformat(),
                "duration": round(time.time() - self.start_time, 1)
            },
            "metrics": {
                name: stats.to_dict()
                for name, stats in self.metrics.items()
            },
            "summary": {
                "total_operations": sum(m.count for m in self.metrics.values()),
                "total_errors": sum(m.errors for m in self.metrics.values()),
                "total_time": round(time.time() - self.start_time, 1)
            }
        }
        
        report_file = self.monitor_dir / f"{self.workflow_id}_report.json"
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)

def time_metric(metric: str):
    """Decorator to time and record metric execution"""
    def decorator(func):
        def wrapper(self, *args, **kwargs):
            start = time.time()
            error = False
            try:
                result = func(self, *args, **kwargs)
                return result
            except Exception as e:
                error = True
                raise
            finally:
                duration = time.time() - start
                if hasattr(self, 'monitor'):
                    self.monitor.record_metric(metric, duration, error)
        return wrapper
    return decorator 