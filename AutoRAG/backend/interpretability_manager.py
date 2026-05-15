"""
Interpretability Manager for the Unified System.
Provides insights into system behavior, decision-making, and performance.
"""

import logging
import json
import time
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter

@dataclass
class InterpretabilityConfig:
    """Configuration for interpretability features."""
    enabled: bool = True
    save_decision_logs: bool = True
    save_performance_metrics: bool = True
    generate_visualizations: bool = True
    log_model_selections: bool = True
    log_document_operations: bool = True
    log_query_patterns: bool = True
    interpretability_dir: str = "interpretability"
    max_log_entries: int = 10000

@dataclass
class DecisionLog:
    """Log of a system decision."""
    timestamp: str
    decision_type: str
    context: Dict[str, Any]
    options: List[Any]
    selected_option: Any
    reasoning: str
    confidence: float
    performance_impact: Optional[float] = None

@dataclass
class PerformanceMetric:
    """Performance metric record."""
    timestamp: str
    metric_name: str
    value: float
    context: Dict[str, Any]
    model_used: Optional[str] = None

class InterpretabilityManager:
    """
    Manages interpretability features for the unified system.
    Provides insights into decision-making, performance, and system behavior.
    """
    
    def __init__(self, config: InterpretabilityConfig = None):
        """
        Initialize the interpretability manager.
        
        Args:
            config: Interpretability configuration
        """
        self.config = config or InterpretabilityConfig()
        self.logger = logging.getLogger(__name__)
        
        # Initialize data structures
        self.decision_logs: List[DecisionLog] = []
        self.performance_metrics: List[PerformanceMetric] = []
        self.query_patterns: List[Dict[str, Any]] = []
        self.model_selections: List[Dict[str, Any]] = []
        self.document_operations: List[Dict[str, Any]] = []
        
        # Create interpretability directory
        if self.config.enabled:
            self.interpretability_dir = Path(self.config.interpretability_dir)
            self.interpretability_dir.mkdir(parents=True, exist_ok=True)
    
    def log_decision(self, decision_type: str, context: Dict[str, Any], 
                    options: List[Any], selected_option: Any, 
                    reasoning: str, confidence: float, 
                    performance_impact: Optional[float] = None):
        """
        Log a system decision.
        
        Args:
            decision_type: Type of decision made
            context: Context in which decision was made
            options: Available options
            selected_option: Selected option
            reasoning: Reasoning behind the decision
            confidence: Confidence in the decision (0-1)
            performance_impact: Expected performance impact
        """
        if not self.config.enabled or not self.config.save_decision_logs:
            return
        
        decision = DecisionLog(
            timestamp=datetime.now().isoformat(),
            decision_type=decision_type,
            context=context,
            options=options,
            selected_option=selected_option,
            reasoning=reasoning,
            confidence=confidence,
            performance_impact=performance_impact
        )
        
        self.decision_logs.append(decision)
        
        # Limit log size
        if len(self.decision_logs) > self.config.max_log_entries:
            self.decision_logs = self.decision_logs[-self.config.max_log_entries:]
    
    def log_performance_metric(self, metric_name: str, value: float, 
                             context: Dict[str, Any] = None, 
                             model_used: Optional[str] = None):
        """
        Log a performance metric.
        
        Args:
            metric_name: Name of the metric
            value: Metric value
            context: Additional context
            model_used: Model used for the operation
        """
        if not self.config.enabled or not self.config.save_performance_metrics:
            return
        
        metric = PerformanceMetric(
            timestamp=datetime.now().isoformat(),
            metric_name=metric_name,
            value=value,
            context=context or {},
            model_used=model_used
        )
        
        self.performance_metrics.append(metric)
        
        # Limit metrics size
        if len(self.performance_metrics) > self.config.max_log_entries:
            self.performance_metrics = self.performance_metrics[-self.config.max_log_entries:]
    
    def log_model_selection(self, available_models: List[str], 
                          selected_model: str, selection_criteria: Dict[str, Any],
                          evaluation_scores: Dict[str, float]):
        """
        Log model selection decision.
        
        Args:
            available_models: List of available models
            selected_model: Selected model
            selection_criteria: Criteria used for selection
            evaluation_scores: Evaluation scores for each model
        """
        if not self.config.enabled or not self.config.log_model_selections:
            return
        
        selection_log = {
            'timestamp': datetime.now().isoformat(),
            'available_models': available_models,
            'selected_model': selected_model,
            'selection_criteria': selection_criteria,
            'evaluation_scores': evaluation_scores,
            'selection_confidence': max(evaluation_scores.values()) if evaluation_scores else 0.0
        }
        
        self.model_selections.append(selection_log)
        
        # Limit log size
        if len(self.model_selections) > self.config.max_log_entries:
            self.model_selections = self.model_selections[-self.config.max_log_entries:]
    
    def log_document_operation(self, operation_type: str, document_count: int,
                             operation_details: Dict[str, Any], 
                             processing_time: float):
        """
        Log document operation.
        
        Args:
            operation_type: Type of operation (add, remove, update)
            document_count: Number of documents processed
            operation_details: Details of the operation
            processing_time: Time taken for the operation
        """
        if not self.config.enabled or not self.config.log_document_operations:
            return
        
        operation_log = {
            'timestamp': datetime.now().isoformat(),
            'operation_type': operation_type,
            'document_count': document_count,
            'operation_details': operation_details,
            'processing_time': processing_time
        }
        
        self.document_operations.append(operation_log)
        
        # Limit log size
        if len(self.document_operations) > self.config.max_log_entries:
            self.document_operations = self.document_operations[-self.config.max_log_entries:]
    
    def log_query_pattern(self, query: str, query_type: str, 
                         results_count: int, processing_time: float,
                         model_used: str, query_success: bool):
        """
        Log query pattern.
        
        Args:
            query: Query string
            query_type: Type of query
            results_count: Number of results returned
            processing_time: Time taken for query processing
            model_used: Model used for the query
            query_success: Whether query was successful
        """
        if not self.config.enabled or not self.config.log_query_patterns:
            return
        
        query_log = {
            'timestamp': datetime.now().isoformat(),
            'query': query,
            'query_type': query_type,
            'results_count': results_count,
            'processing_time': processing_time,
            'model_used': model_used,
            'query_success': query_success
        }
        
        self.query_patterns.append(query_log)
        
        # Limit log size
        if len(self.query_patterns) > self.config.max_log_entries:
            self.query_patterns = self.query_patterns[-self.config.max_log_entries:]
    
    def generate_interpretability_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive interpretability report.
        
        Returns:
            Interpretability report
        """
        if not self.config.enabled:
            return {'error': 'Interpretability is disabled'}
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'system_overview': self._generate_system_overview(),
            'decision_analysis': self._analyze_decisions(),
            'performance_analysis': self._analyze_performance(),
            'model_selection_analysis': self._analyze_model_selections(),
            'document_operation_analysis': self._analyze_document_operations(),
            'query_pattern_analysis': self._analyze_query_patterns(),
            'trends_and_insights': self._generate_trends_and_insights()
        }
        
        # Save report
        report_file = self.interpretability_dir / f"interpretability_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        # Generate visualizations if enabled
        if self.config.generate_visualizations:
            self._generate_visualizations()
        
        return report
    
    def _generate_system_overview(self) -> Dict[str, Any]:
        """Generate system overview."""
        return {
            'total_decisions_logged': len(self.decision_logs),
            'total_performance_metrics': len(self.performance_metrics),
            'total_model_selections': len(self.model_selections),
            'total_document_operations': len(self.document_operations),
            'total_queries_logged': len(self.query_patterns),
            'data_collection_period': self._get_data_collection_period()
        }
    
    def _analyze_decisions(self) -> Dict[str, Any]:
        """Analyze decision patterns."""
        if not self.decision_logs:
            return {'error': 'No decision logs available'}
        
        # Group decisions by type
        decision_types = Counter(log.decision_type for log in self.decision_logs)
        
        # Analyze confidence levels
        confidence_levels = [log.confidence for log in self.decision_logs]
        
        # Analyze performance impact
        performance_impacts = [log.performance_impact for log in self.decision_logs 
                             if log.performance_impact is not None]
        
        return {
            'decision_types': dict(decision_types),
            'confidence_analysis': {
                'average_confidence': np.mean(confidence_levels),
                'confidence_distribution': self._get_distribution(confidence_levels, 10)
            },
            'performance_impact_analysis': {
                'average_impact': np.mean(performance_impacts) if performance_impacts else None,
                'impact_distribution': self._get_distribution(performance_impacts, 10) if performance_impacts else None
            },
            'recent_decisions': [
                {
                    'timestamp': log.timestamp,
                    'type': log.decision_type,
                    'confidence': log.confidence,
                    'reasoning': log.reasoning
                }
                for log in self.decision_logs[-10:]  # Last 10 decisions
            ]
        }
    
    def _analyze_performance(self) -> Dict[str, Any]:
        """Analyze performance metrics."""
        if not self.performance_metrics:
            return {'error': 'No performance metrics available'}
        
        # Group metrics by name
        metric_groups = defaultdict(list)
        for metric in self.performance_metrics:
            metric_groups[metric.metric_name].append(metric.value)
        
        # Analyze each metric
        metric_analysis = {}
        for metric_name, values in metric_groups.items():
            metric_analysis[metric_name] = {
                'count': len(values),
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'trend': self._calculate_trend(values)
            }
        
        # Analyze model-specific performance
        model_performance = defaultdict(list)
        for metric in self.performance_metrics:
            if metric.model_used:
                model_performance[metric.model_used].append(metric.value)
        
        model_analysis = {}
        for model, values in model_performance.items():
            model_analysis[model] = {
                'average_performance': np.mean(values),
                'performance_count': len(values)
            }
        
        return {
            'metric_analysis': metric_analysis,
            'model_performance': model_analysis,
            'performance_trends': self._analyze_performance_trends()
        }
    
    def _analyze_model_selections(self) -> Dict[str, Any]:
        """Analyze model selection patterns."""
        if not self.model_selections:
            return {'error': 'No model selections logged'}
        
        # Count model selections
        model_counts = Counter(selection['selected_model'] for selection in self.model_selections)
        
        # Analyze selection confidence
        confidence_levels = [selection['selection_confidence'] for selection in self.model_selections]
        
        # Analyze evaluation scores
        all_scores = []
        for selection in self.model_selections:
            all_scores.extend(selection['evaluation_scores'].values())
        
        return {
            'model_selection_counts': dict(model_counts),
            'average_selection_confidence': np.mean(confidence_levels),
            'evaluation_score_analysis': {
                'average_score': np.mean(all_scores),
                'score_distribution': self._get_distribution(all_scores, 10)
            },
            'recent_selections': self.model_selections[-5:]  # Last 5 selections
        }
    
    def _analyze_document_operations(self) -> Dict[str, Any]:
        """Analyze document operation patterns."""
        if not self.document_operations:
            return {'error': 'No document operations logged'}
        
        # Group by operation type
        operation_counts = Counter(op['operation_type'] for op in self.document_operations)
        
        # Analyze processing times
        processing_times = [op['processing_time'] for op in self.document_operations]
        
        # Analyze document counts
        document_counts = [op['document_count'] for op in self.document_operations]
        
        return {
            'operation_counts': dict(operation_counts),
            'processing_time_analysis': {
                'average_time': np.mean(processing_times),
                'time_distribution': self._get_distribution(processing_times, 10)
            },
            'document_count_analysis': {
                'average_count': np.mean(document_counts),
                'total_documents_processed': sum(document_counts)
            },
            'recent_operations': self.document_operations[-5:]  # Last 5 operations
        }
    
    def _analyze_query_patterns(self) -> Dict[str, Any]:
        """Analyze query patterns."""
        if not self.query_patterns:
            return {'error': 'No query patterns logged'}
        
        # Analyze query types
        query_types = Counter(query['query_type'] for query in self.query_patterns)
        
        # Analyze processing times
        processing_times = [query['processing_time'] for query in self.query_patterns]
        
        # Analyze success rates
        success_rate = sum(1 for query in self.query_patterns if query['query_success']) / len(self.query_patterns)
        
        # Analyze model usage
        model_usage = Counter(query['model_used'] for query in self.query_patterns)
        
        # Analyze result counts
        result_counts = [query['results_count'] for query in self.query_patterns]
        
        return {
            'query_type_distribution': dict(query_types),
            'processing_time_analysis': {
                'average_time': np.mean(processing_times),
                'time_distribution': self._get_distribution(processing_times, 10)
            },
            'success_rate': success_rate,
            'model_usage': dict(model_usage),
            'result_count_analysis': {
                'average_results': np.mean(result_counts),
                'result_distribution': self._get_distribution(result_counts, 10)
            },
            'recent_queries': self.query_patterns[-5:]  # Last 5 queries
        }
    
    def _generate_trends_and_insights(self) -> Dict[str, Any]:
        """Generate trends and insights."""
        insights = {
            'performance_trends': self._analyze_performance_trends(),
            'decision_patterns': self._analyze_decision_patterns(),
            'system_efficiency': self._analyze_system_efficiency(),
            'recommendations': self._generate_recommendations()
        }
        
        return insights
    
    def _analyze_performance_trends(self) -> Dict[str, Any]:
        """Analyze performance trends over time."""
        if not self.performance_metrics:
            return {'error': 'No performance metrics available'}
        
        # Group metrics by time periods
        recent_metrics = [m for m in self.performance_metrics 
                         if datetime.fromisoformat(m.timestamp) > datetime.now() - timedelta(days=7)]
        
        if not recent_metrics:
            return {'error': 'No recent performance metrics'}
        
        # Calculate trends for each metric type
        metric_trends = {}
        for metric_name in set(m.metric_name for m in recent_metrics):
            metric_values = [m.value for m in recent_metrics if m.metric_name == metric_name]
            if len(metric_values) > 1:
                metric_trends[metric_name] = self._calculate_trend(metric_values)
        
        return {
            'recent_performance_trends': metric_trends,
            'performance_stability': self._assess_performance_stability()
        }
    
    def _analyze_decision_patterns(self) -> Dict[str, Any]:
        """Analyze decision patterns over time."""
        if not self.decision_logs:
            return {'error': 'No decision logs available'}
        
        # Analyze decision frequency
        recent_decisions = [d for d in self.decision_logs 
                           if datetime.fromisoformat(d.timestamp) > datetime.now() - timedelta(days=7)]
        
        decision_frequency = Counter(d.decision_type for d in recent_decisions)
        
        # Analyze confidence trends
        confidence_trends = [d.confidence for d in recent_decisions]
        
        return {
            'recent_decision_frequency': dict(decision_frequency),
            'confidence_trend': self._calculate_trend(confidence_trends) if confidence_trends else None
        }
    
    def _analyze_system_efficiency(self) -> Dict[str, Any]:
        """Analyze overall system efficiency."""
        if not self.performance_metrics or not self.query_patterns:
            return {'error': 'Insufficient data for efficiency analysis'}
        
        # Calculate average query processing time
        query_times = [q['processing_time'] for q in self.query_patterns]
        avg_query_time = np.mean(query_times) if query_times else 0
        
        # Calculate document operation efficiency
        doc_times = [d['processing_time'] for d in self.document_operations]
        avg_doc_time = np.mean(doc_times) if doc_times else 0
        
        # Calculate success rates
        query_success_rate = sum(1 for q in self.query_patterns if q['query_success']) / len(self.query_patterns)
        
        return {
            'average_query_time': avg_query_time,
            'average_document_operation_time': avg_doc_time,
            'query_success_rate': query_success_rate,
            'efficiency_score': self._calculate_efficiency_score()
        }
    
    def _generate_recommendations(self) -> List[str]:
        """Generate system recommendations."""
        recommendations = []
        
        # Analyze performance and generate recommendations
        if self.performance_metrics:
            avg_performance = np.mean([m.value for m in self.performance_metrics])
            if avg_performance < 0.7:
                recommendations.append("Consider optimizing model performance")
        
        # Analyze decision confidence
        if self.decision_logs:
            avg_confidence = np.mean([d.confidence for d in self.decision_logs])
            if avg_confidence < 0.8:
                recommendations.append("Consider improving decision-making criteria")
        
        # Analyze query patterns
        if self.query_patterns:
            success_rate = sum(1 for q in self.query_patterns if q['query_success']) / len(self.query_patterns)
            if success_rate < 0.9:
                recommendations.append("Consider improving query processing reliability")
        
        return recommendations
    
    def _get_distribution(self, values: List[float], bins: int) -> Dict[str, int]:
        """Get distribution of values."""
        if not values:
            return {}
        
        hist, bin_edges = np.histogram(values, bins=bins)
        distribution = {}
        for i in range(len(hist)):
            bin_label = f"{bin_edges[i]:.2f}-{bin_edges[i+1]:.2f}"
            distribution[bin_label] = int(hist[i])
        
        return distribution
    
    def _calculate_trend(self, values: List[float]) -> str:
        """Calculate trend of values."""
        if len(values) < 2:
            return "insufficient_data"
        
        # Simple linear trend calculation
        x = np.arange(len(values))
        slope = np.polyfit(x, values, 1)[0]
        
        if slope > 0.01:
            return "increasing"
        elif slope < -0.01:
            return "decreasing"
        else:
            return "stable"
    
    def _assess_performance_stability(self) -> str:
        """Assess performance stability."""
        if not self.performance_metrics:
            return "unknown"
        
        recent_metrics = [m.value for m in self.performance_metrics[-20:]]  # Last 20 metrics
        if len(recent_metrics) < 5:
            return "insufficient_data"
        
        std_dev = np.std(recent_metrics)
        mean_val = np.mean(recent_metrics)
        coefficient_of_variation = std_dev / mean_val if mean_val > 0 else 0
        
        if coefficient_of_variation < 0.1:
            return "very_stable"
        elif coefficient_of_variation < 0.2:
            return "stable"
        elif coefficient_of_variation < 0.3:
            return "moderate"
        else:
            return "unstable"
    
    def _calculate_efficiency_score(self) -> float:
        """Calculate overall system efficiency score."""
        if not self.performance_metrics and not self.query_patterns:
            return 0.0
        
        scores = []
        
        # Performance score
        if self.performance_metrics:
            avg_performance = np.mean([m.value for m in self.performance_metrics])
            scores.append(avg_performance)
        
        # Query success score
        if self.query_patterns:
            success_rate = sum(1 for q in self.query_patterns if q['query_success']) / len(self.query_patterns)
            scores.append(success_rate)
        
        # Decision confidence score
        if self.decision_logs:
            avg_confidence = np.mean([d.confidence for d in self.decision_logs])
            scores.append(avg_confidence)
        
        return np.mean(scores) if scores else 0.0
    
    def _get_data_collection_period(self) -> Dict[str, str]:
        """Get data collection period."""
        all_timestamps = []
        
        for log in self.decision_logs:
            all_timestamps.append(datetime.fromisoformat(log.timestamp))
        for metric in self.performance_metrics:
            all_timestamps.append(datetime.fromisoformat(metric.timestamp))
        
        if not all_timestamps:
            return {'start': 'unknown', 'end': 'unknown'}
        
        return {
            'start': min(all_timestamps).isoformat(),
            'end': max(all_timestamps).isoformat()
        }
    
    def _generate_visualizations(self):
        """Generate visualizations for interpretability."""
        if not self.config.generate_visualizations:
            return
        
        try:
            # Set up plotting style
            plt.style.use('seaborn-v0_8')
            
            # Create visualizations directory
            viz_dir = self.interpretability_dir / "visualizations"
            viz_dir.mkdir(exist_ok=True)
            
            # Generate performance trends plot
            if self.performance_metrics:
                self._plot_performance_trends(viz_dir)
            
            # Generate decision confidence plot
            if self.decision_logs:
                self._plot_decision_confidence(viz_dir)
            
            # Generate model selection plot
            if self.model_selections:
                self._plot_model_selections(viz_dir)
            
            # Generate query patterns plot
            if self.query_patterns:
                self._plot_query_patterns(viz_dir)
            
        except Exception as e:
            self.logger.error(f"Failed to generate visualizations: {e}")
    
    def _plot_performance_trends(self, viz_dir: Path):
        """Plot performance trends."""
        # Group metrics by time
        metric_data = defaultdict(list)
        timestamps = []
        
        for metric in self.performance_metrics[-50:]:  # Last 50 metrics
            timestamps.append(datetime.fromisoformat(metric.timestamp))
            metric_data[metric.metric_name].append(metric.value)
        
        if not metric_data:
            return
        
        plt.figure(figsize=(12, 8))
        
        for metric_name, values in metric_data.items():
            plt.plot(timestamps[-len(values):], values, label=metric_name, marker='o')
        
        plt.title('Performance Trends Over Time')
        plt.xlabel('Time')
        plt.ylabel('Performance Value')
        plt.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        plt.savefig(viz_dir / 'performance_trends.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_decision_confidence(self, viz_dir: Path):
        """Plot decision confidence distribution."""
        confidence_values = [log.confidence for log in self.decision_logs]
        
        plt.figure(figsize=(10, 6))
        plt.hist(confidence_values, bins=20, alpha=0.7, edgecolor='black')
        plt.title('Decision Confidence Distribution')
        plt.xlabel('Confidence Level')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        
        plt.savefig(viz_dir / 'decision_confidence.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_model_selections(self, viz_dir: Path):
        """Plot model selection frequency."""
        model_counts = Counter(selection['selected_model'] for selection in self.model_selections)
        
        if not model_counts:
            return
        
        plt.figure(figsize=(10, 6))
        models = list(model_counts.keys())
        counts = list(model_counts.values())
        
        plt.bar(models, counts, alpha=0.7)
        plt.title('Model Selection Frequency')
        plt.xlabel('Model')
        plt.ylabel('Selection Count')
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        plt.savefig(viz_dir / 'model_selections.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_query_patterns(self, viz_dir: Path):
        """Plot query processing times."""
        processing_times = [query['processing_time'] for query in self.query_patterns]
        
        if not processing_times:
            return
        
        plt.figure(figsize=(10, 6))
        plt.hist(processing_times, bins=20, alpha=0.7, edgecolor='black')
        plt.title('Query Processing Time Distribution')
        plt.xlabel('Processing Time (seconds)')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        
        plt.savefig(viz_dir / 'query_processing_times.png', dpi=300, bbox_inches='tight')
        plt.close() 