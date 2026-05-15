"""
Robustness Manager for the Unified System.
Ensures robust operation with error handling, retries, and graceful degradation.
"""

import logging
import time
import traceback
from typing import Dict, List, Any, Optional, Callable, Union
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
import json
import threading
from pathlib import Path
import queue
import signal
import sys

@dataclass
class RobustnessConfig:
    """Configuration for robustness features."""
    enabled: bool = True
    max_retries: int = 3
    retry_delay: float = 1.0
    exponential_backoff: bool = True
    timeout_seconds: float = 30.0
    circuit_breaker_enabled: bool = True
    circuit_breaker_threshold: int = 5
    circuit_breaker_timeout: float = 60.0
    graceful_degradation: bool = True
    health_check_interval: float = 30.0
    log_failures: bool = True
    failure_log_file: str = "robustness_failures.json"

@dataclass
class FailureRecord:
    """Record of a system failure."""
    timestamp: str
    operation: str
    error_type: str
    error_message: str
    retry_count: int
    resolved: bool
    resolution_time: Optional[str] = None

@dataclass
class CircuitBreakerState:
    """State of a circuit breaker."""
    operation: str
    failure_count: int
    last_failure_time: Optional[str]
    state: str  # 'closed', 'open', 'half_open'
    next_attempt_time: Optional[str]

class RobustnessManager:
    """
    Manages robustness features for the unified system.
    Provides error handling, retries, circuit breakers, and graceful degradation.
    """
    
    def __init__(self, config: RobustnessConfig = None):
        """
        Initialize the robustness manager.
        
        Args:
            config: Robustness configuration
        """
        self.config = config or RobustnessConfig()
        self.logger = logging.getLogger(__name__)
        
        # Initialize failure tracking
        self.failures: List[FailureRecord] = []
        self.circuit_breakers: Dict[str, CircuitBreakerState] = {}
        
        # Initialize health monitoring
        self.health_status = {
            'overall_health': 'healthy',
            'last_check': datetime.now().isoformat(),
            'component_health': {}
        }
        
        # Initialize monitoring thread
        self.monitoring_thread = None
        self.stop_monitoring = False
        
        if self.config.enabled:
            self._start_monitoring()
    
    def _start_monitoring(self):
        """Start health monitoring (synchronous version - no threading)."""
        if self.config.health_check_interval > 0:
            # Perform initial health check
            self._check_system_health()
    
    def _monitor_health(self):
        """Monitor system health (synchronous version - no threading)."""
        # This method is not used in synchronous version
        pass
    
    def _check_system_health(self):
        """Check overall system health."""
        # Check circuit breakers
        circuit_breaker_health = 'healthy'
        open_circuits = 0
        
        for operation, circuit in self.circuit_breakers.items():
            if circuit.state == 'open':
                open_circuits += 1
        
        if open_circuits > 0:
            circuit_breaker_health = f'degraded ({open_circuits} open circuits)'
        
        # Check recent failures
        recent_failures = self._get_recent_failures(hours=1)
        failure_health = 'healthy'
        
        if len(recent_failures) > 10:
            failure_health = 'poor'
        elif len(recent_failures) > 5:
            failure_health = 'degraded'
        
        # Update overall health
        if circuit_breaker_health == 'healthy' and failure_health == 'healthy':
            overall_health = 'healthy'
        elif circuit_breaker_health == 'healthy' or failure_health == 'healthy':
            overall_health = 'degraded'
        else:
            overall_health = 'poor'
        
        self.health_status.update({
            'overall_health': overall_health,
            'last_check': datetime.now().isoformat(),
            'component_health': {
                'circuit_breakers': circuit_breaker_health,
                'recent_failures': failure_health
            }
        })
    
    def retry_operation(self, operation_name: str, operation_func: Callable, 
                       *args, **kwargs) -> Any:
        """
        Execute an operation with retry logic.
        
        Args:
            operation_name: Name of the operation
            operation_func: Function to execute
            *args: Arguments for the function
            **kwargs: Keyword arguments for the function
            
        Returns:
            Result of the operation
            
        Raises:
            Exception: If operation fails after all retries
        """
        if not self.config.enabled:
            return operation_func(*args, **kwargs)
        
        # Check circuit breaker
        if self._is_circuit_open(operation_name):
            raise Exception(f"Circuit breaker is open for operation: {operation_name}")
        
        last_exception = None
        
        for attempt in range(self.config.max_retries + 1):
            try:
                # Execute operation with timeout
                if self.config.timeout_seconds > 0:
                    result = self._execute_with_timeout(
                        operation_func, self.config.timeout_seconds, *args, **kwargs
                    )
                else:
                    result = operation_func(*args, **kwargs)
                
                # Operation succeeded
                self._record_success(operation_name)
                return result
                
            except Exception as e:
                last_exception = e
                self._record_failure(operation_name, e, attempt)
                
                # Check if we should stop retrying
                if attempt == self.config.max_retries:
                    break
                
                # Wait before retry
                delay = self._calculate_retry_delay(attempt)
                self.logger.warning(f"Operation {operation_name} failed (attempt {attempt + 1}), "
                                  f"retrying in {delay} seconds...")
                time.sleep(delay)
        
        # All retries failed
        self._record_circuit_failure(operation_name)
        raise last_exception
    
    def _execute_with_timeout(self, func: Callable, timeout: float, *args, **kwargs) -> Any:
        """Execute function with timeout."""
        import concurrent.futures
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(func, *args, **kwargs)
            try:
                return future.result(timeout=timeout)
            except concurrent.futures.TimeoutError:
                raise Exception(f"Operation timed out after {timeout} seconds")
    
    def _calculate_retry_delay(self, attempt: int) -> float:
        """Calculate delay before next retry."""
        if self.config.exponential_backoff:
            return self.config.retry_delay * (2 ** attempt)
        else:
            return self.config.retry_delay
    
    def _record_failure(self, operation: str, error: Exception, retry_count: int):
        """Record a failure."""
        failure = FailureRecord(
            timestamp=datetime.now().isoformat(),
            operation=operation,
            error_type=type(error).__name__,
            error_message=str(error),
            retry_count=retry_count,
            resolved=False
        )
        
        self.failures.append(failure)
        
        # Log failure if enabled
        if self.config.log_failures:
            self._log_failure(failure)
        
        # Update circuit breaker
        self._update_circuit_breaker(operation, True)
    
    def _record_success(self, operation: str):
        """Record a successful operation."""
        # Mark recent failures as resolved
        for failure in self.failures[-10:]:  # Check last 10 failures
            if failure.operation == operation and not failure.resolved:
                failure.resolved = True
                failure.resolution_time = datetime.now().isoformat()
        
        # Update circuit breaker
        self._update_circuit_breaker(operation, False)
    
    def _record_circuit_failure(self, operation: str):
        """Record a circuit breaker failure."""
        failure = FailureRecord(
            timestamp=datetime.now().isoformat(),
            operation=operation,
            error_type="CircuitBreakerFailure",
            error_message=f"Operation failed after {self.config.max_retries} retries",
            retry_count=self.config.max_retries,
            resolved=False
        )
        
        self.failures.append(failure)
        
        if self.config.log_failures:
            self._log_failure(failure)
    
    def _log_failure(self, failure: FailureRecord):
        """Log failure to file."""
        try:
            log_file = Path(self.config.failure_log_file)
            log_file.parent.mkdir(parents=True, exist_ok=True)
            
            # Load existing failures
            failures_data = []
            if log_file.exists():
                with open(log_file, 'r') as f:
                    failures_data = json.load(f)
            
            # Add new failure
            failures_data.append(asdict(failure))
            
            # Keep only recent failures (last 100)
            if len(failures_data) > 100:
                failures_data = failures_data[-100:]
            
            # Save to file
            with open(log_file, 'w') as f:
                json.dump(failures_data, f, indent=2)
                
        except Exception as e:
            self.logger.error(f"Failed to log failure: {e}")
    
    def _update_circuit_breaker(self, operation: str, failed: bool):
        """Update circuit breaker state."""
        if not self.config.circuit_breaker_enabled:
            return
        
        if operation not in self.circuit_breakers:
            self.circuit_breakers[operation] = CircuitBreakerState(
                operation=operation,
                failure_count=0,
                last_failure_time=None,
                state='closed',
                next_attempt_time=None
            )
        
        circuit = self.circuit_breakers[operation]
        
        if failed:
            circuit.failure_count += 1
            circuit.last_failure_time = datetime.now().isoformat()
            
            # Check if circuit should open
            if circuit.failure_count >= self.config.circuit_breaker_threshold:
                circuit.state = 'open'
                circuit.next_attempt_time = (
                    datetime.now() + timedelta(seconds=self.config.circuit_breaker_timeout)
                ).isoformat()
                self.logger.warning(f"Circuit breaker opened for operation: {operation}")
        else:
            # Reset on success
            circuit.failure_count = 0
            circuit.state = 'closed'
            circuit.next_attempt_time = None
    
    def _is_circuit_open(self, operation: str) -> bool:
        """Check if circuit breaker is open."""
        if not self.config.circuit_breaker_enabled:
            return False
        
        if operation not in self.circuit_breakers:
            return False
        
        circuit = self.circuit_breakers[operation]
        
        if circuit.state == 'closed':
            return False
        
        if circuit.state == 'open':
            # Check if timeout has passed
            if circuit.next_attempt_time:
                next_attempt = datetime.fromisoformat(circuit.next_attempt_time)
                if datetime.now() >= next_attempt:
                    # Move to half-open state
                    circuit.state = 'half_open'
                    circuit.next_attempt_time = None
                    return False
            return True
        
        # Half-open state - allow one attempt
        circuit.state = 'closed'
        return False
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get current health status."""
        return self.health_status.copy()
    
    def get_failure_summary(self, hours: int = 24) -> Dict[str, Any]:
        """Get summary of recent failures."""
        recent_failures = self._get_recent_failures(hours)
        
        # Group by operation
        operation_failures = {}
        for failure in recent_failures:
            if failure.operation not in operation_failures:
                operation_failures[failure.operation] = []
            operation_failures[failure.operation].append(failure)
        
        # Calculate statistics
        total_failures = len(recent_failures)
        resolved_failures = len([f for f in recent_failures if f.resolved])
        resolution_rate = resolved_failures / total_failures if total_failures > 0 else 0
        
        return {
            'total_failures': total_failures,
            'resolved_failures': resolved_failures,
            'resolution_rate': resolution_rate,
            'operation_failures': {
                op: len(failures) for op, failures in operation_failures.items()
            },
            'circuit_breaker_status': {
                op: circuit.state for op, circuit in self.circuit_breakers.items()
            }
        }
    
    def _get_recent_failures(self, hours: int) -> List[FailureRecord]:
        """Get failures from the last N hours."""
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        recent_failures = []
        for failure in self.failures:
            failure_time = datetime.fromisoformat(failure.timestamp)
            if failure_time >= cutoff_time:
                recent_failures.append(failure)
        
        return recent_failures
    
    def graceful_degradation(self, primary_operation: Callable, 
                           fallback_operation: Callable, *args, **kwargs) -> Any:
        """
        Execute operation with graceful degradation.
        
        Args:
            primary_operation: Primary operation to try
            fallback_operation: Fallback operation if primary fails
            *args: Arguments for operations
            **kwargs: Keyword arguments for operations
            
        Returns:
            Result from primary or fallback operation
        """
        if not self.config.graceful_degradation:
            return primary_operation(*args, **kwargs)
        
        try:
            return self.retry_operation("primary", primary_operation, *args, **kwargs)
        except Exception as e:
            self.logger.warning(f"Primary operation failed, using fallback: {e}")
            try:
                return self.retry_operation("fallback", fallback_operation, *args, **kwargs)
            except Exception as fallback_error:
                self.logger.error(f"Both primary and fallback operations failed: {fallback_error}")
                raise fallback_error
    
    def cleanup_old_failures(self, days: int = 7):
        """Clean up old failure records."""
        cutoff_time = datetime.now() - timedelta(days=days)
        
        # Remove old failures from memory
        self.failures = [
            failure for failure in self.failures
            if datetime.fromisoformat(failure.timestamp) >= cutoff_time
        ]
        
        # Clean up failure log file
        if self.config.log_failures:
            try:
                log_file = Path(self.config.failure_log_file)
                if log_file.exists():
                    with open(log_file, 'r') as f:
                        failures_data = json.load(f)
                    
                    # Keep only recent failures
                    recent_failures = []
                    for failure_dict in failures_data:
                        failure_time = datetime.fromisoformat(failure_dict['timestamp'])
                        if failure_time >= cutoff_time:
                            recent_failures.append(failure_dict)
                    
                    with open(log_file, 'w') as f:
                        json.dump(recent_failures, f, indent=2)
                        
            except Exception as e:
                self.logger.error(f"Failed to cleanup failure log: {e}")
    
    def reset_circuit_breaker(self, operation: str):
        """Reset circuit breaker for an operation."""
        if operation in self.circuit_breakers:
            circuit = self.circuit_breakers[operation]
            circuit.failure_count = 0
            circuit.state = 'closed'
            circuit.next_attempt_time = None
            self.logger.info(f"Reset circuit breaker for operation: {operation}")
    
    def reset_all_circuit_breakers(self):
        """Reset all circuit breakers."""
        for operation in self.circuit_breakers:
            self.reset_circuit_breaker(operation)
    
    def shutdown(self):
        """Shutdown the robustness manager."""
        self.stop_monitoring = True
        if self.monitoring_thread and self.monitoring_thread.is_alive():
            self.monitoring_thread.join(timeout=5.0)
        
        # Cleanup old failures
        self.cleanup_old_failures()
        
        self.logger.info("Robustness manager shutdown complete") 