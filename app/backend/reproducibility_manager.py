"""
Reproducibility Manager for the Unified System.
Ensures reproducible results across model comparisons and document processing.
"""

import os
import json
import logging
import hashlib
import pickle
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from pathlib import Path
import random
import numpy as np
import torch
from dataclasses import dataclass, asdict

@dataclass
class ReproducibilityConfig:
    """Configuration for reproducibility features."""
    enabled: bool = True
    seed: int = 42
    save_environment: bool = True
    save_model_states: bool = True
    save_data_hashes: bool = True
    save_random_states: bool = True
    reproducibility_dir: str = "reproducibility"
    max_saved_states: int = 10

@dataclass
class ExperimentState:
    """State of an experiment for reproducibility."""
    experiment_id: str
    timestamp: str
    seed: int
    environment_info: Dict[str, Any]
    model_states: Dict[str, Any]
    data_hashes: Dict[str, str]
    random_states: Dict[str, Any]
    config: Dict[str, Any]
    results: Dict[str, Any]

class ReproducibilityManager:
    """
    Manages reproducibility features for the unified system.
    Ensures consistent results across runs and enables experiment reproduction.
    """
    
    def __init__(self, config: ReproducibilityConfig = None):
        """
        Initialize the reproducibility manager.
        
        Args:
            config: Reproducibility configuration
        """
        self.config = config or ReproducibilityConfig()
        self.logger = logging.getLogger(__name__)
        
        if self.config.enabled:
            self._setup_reproducibility()
    
    def _setup_reproducibility(self):
        """Setup reproducibility features."""
        # Create reproducibility directory
        self.reproducibility_dir = Path(self.config.reproducibility_dir)
        self.reproducibility_dir.mkdir(parents=True, exist_ok=True)
        
        # Set random seeds
        self._set_random_seeds(self.config.seed)
        
        # Save environment information
        if self.config.save_environment:
            self._save_environment_info()
    
    def _set_random_seeds(self, seed: int):
        """Set random seeds for all libraries."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        
        # Set Python hash seed
        os.environ['PYTHONHASHSEED'] = str(seed)
    
    def _save_environment_info(self):
        """Save environment information for reproducibility."""
        import sys
        import platform
        
        env_info = {
            'python_version': sys.version,
            'platform': platform.platform(),
            'processor': platform.processor(),
            'timestamp': datetime.now().isoformat(),
            'seed': self.config.seed
        }
        
        # Save package versions
        try:
            import pkg_resources
            installed_packages = [f"{d.project_name}=={d.version}" 
                                for d in pkg_resources.working_set]
            env_info['installed_packages'] = installed_packages
        except Exception as e:
            self.logger.warning(f"Could not get package versions: {e}")
        
        # Save CUDA information
        if torch.cuda.is_available():
            env_info['cuda_version'] = torch.version.cuda
            env_info['cuda_device_count'] = torch.cuda.device_count()
            env_info['cuda_device_names'] = [torch.cuda.get_device_name(i) 
                                           for i in range(torch.cuda.device_count())]
        
        env_file = self.reproducibility_dir / "environment.json"
        with open(env_file, 'w') as f:
            json.dump(env_info, f, indent=2)
    
    def start_experiment(self, experiment_name: str, config: Dict[str, Any]) -> str:
        """
        Start a new experiment and return experiment ID.
        
        Args:
            experiment_name: Name of the experiment
            config: Experiment configuration
            
        Returns:
            Experiment ID
        """
        if not self.config.enabled:
            return "reproducibility_disabled"
        
        experiment_id = f"{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Create experiment directory
        experiment_dir = self.reproducibility_dir / experiment_id
        experiment_dir.mkdir(exist_ok=True)
        
        # Save experiment configuration
        config_file = experiment_dir / "config.json"
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
        
        # Save random states
        random_states = {}
        if self.config.save_random_states:
            random_states = {
                'python_random': random.getstate(),
                'numpy_random': np.random.get_state(),
                'torch_random': torch.get_rng_state()
            }
            if torch.cuda.is_available():
                random_states['torch_cuda_random'] = torch.cuda.get_rng_state()
        
        # Create experiment state
        experiment_state = ExperimentState(
            experiment_id=experiment_id,
            timestamp=datetime.now().isoformat(),
            seed=self.config.seed,
            environment_info=self._load_environment_info(),
            model_states={},
            data_hashes={},
            random_states=random_states,
            config=config,
            results={}
        )
        
        # Save initial state
        self._save_experiment_state(experiment_state)
        
        self.logger.info(f"Started experiment: {experiment_id}")
        return experiment_id
    
    def save_model_state(self, experiment_id: str, model_name: str, 
                        model_state: Any, model_config: Dict[str, Any] = None):
        """
        Save model state for reproducibility.
        
        Args:
            experiment_id: ID of the experiment
            model_name: Name of the model
            model_state: Model state to save
            model_config: Model configuration
        """
        if not self.config.enabled or not self.config.save_model_states:
            return
        
        experiment_dir = self.reproducibility_dir / experiment_id
        if not experiment_dir.exists():
            self.logger.warning(f"Experiment directory not found: {experiment_id}")
            return
        
        # Load current experiment state
        state = self._load_experiment_state(experiment_id)
        
        # Save model state
        model_dir = experiment_dir / "models"
        model_dir.mkdir(exist_ok=True)
        
        model_file = model_dir / f"{model_name}.pkl"
        with open(model_file, 'wb') as f:
            pickle.dump(model_state, f)
        
        # Update experiment state
        state.model_states[model_name] = {
            'file_path': str(model_file),
            'config': model_config or {},
            'timestamp': datetime.now().isoformat()
        }
        
        self._save_experiment_state(state)
    
    def save_data_hash(self, experiment_id: str, data_name: str, data: Any):
        """
        Save hash of data for reproducibility.
        
        Args:
            experiment_id: ID of the experiment
            data_name: Name of the data
            data: Data to hash
        """
        if not self.config.enabled or not self.config.save_data_hashes:
            return
        
        experiment_dir = self.reproducibility_dir / experiment_id
        if not experiment_dir.exists():
            self.logger.warning(f"Experiment directory not found: {experiment_id}")
            return
        
        # Load current experiment state
        state = self._load_experiment_state(experiment_id)
        
        # Calculate hash
        if isinstance(data, str):
            data_bytes = data.encode('utf-8')
        elif isinstance(data, (list, dict)):
            data_bytes = json.dumps(data, sort_keys=True).encode('utf-8')
        else:
            data_bytes = str(data).encode('utf-8')
        
        data_hash = hashlib.sha256(data_bytes).hexdigest()
        
        # Update experiment state
        state.data_hashes[data_name] = {
            'hash': data_hash,
            'timestamp': datetime.now().isoformat()
        }
        
        self._save_experiment_state(state)
    
    def save_experiment_results(self, experiment_id: str, results: Dict[str, Any]):
        """
        Save experiment results.
        
        Args:
            experiment_id: ID of the experiment
            results: Experiment results
        """
        if not self.config.enabled:
            return
        
        experiment_dir = self.reproducibility_dir / experiment_id
        if not experiment_dir.exists():
            self.logger.warning(f"Experiment directory not found: {experiment_id}")
            return
        
        # Load current experiment state
        state = self._load_experiment_state(experiment_id)
        
        # Update results
        state.results.update(results)
        state.results['final_timestamp'] = datetime.now().isoformat()
        
        self._save_experiment_state(state)
        
        # Save results separately for easy access
        results_file = experiment_dir / "results.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
    
    def _save_experiment_state(self, state: ExperimentState):
        """Save experiment state to file."""
        experiment_dir = self.reproducibility_dir / state.experiment_id
        state_file = experiment_dir / "experiment_state.json"
        
        # Convert state to dict, handling non-serializable objects
        state_dict = asdict(state)
        
        # Convert random states to serializable format
        if 'random_states' in state_dict:
            for key, value in state_dict['random_states'].items():
                if hasattr(value, 'tolist'):
                    state_dict['random_states'][key] = value.tolist()
        
        with open(state_file, 'w') as f:
            json.dump(state_dict, f, indent=2)
    
    def _load_experiment_state(self, experiment_id: str) -> ExperimentState:
        """Load experiment state from file."""
        experiment_dir = self.reproducibility_dir / experiment_id
        state_file = experiment_dir / "experiment_state.json"
        
        if not state_file.exists():
            # Create new state if file doesn't exist
            return ExperimentState(
                experiment_id=experiment_id,
                timestamp=datetime.now().isoformat(),
                seed=self.config.seed,
                environment_info=self._load_environment_info(),
                model_states={},
                data_hashes={},
                random_states={},
                config={},
                results={}
            )
        
        with open(state_file, 'r') as f:
            state_dict = json.load(f)
        
        return ExperimentState(**state_dict)
    
    def _load_environment_info(self) -> Dict[str, Any]:
        """Load environment information."""
        env_file = self.reproducibility_dir / "environment.json"
        if env_file.exists():
            with open(env_file, 'r') as f:
                return json.load(f)
        return {}
    
    def reproduce_experiment(self, experiment_id: str, 
                           output_dir: str = None) -> Dict[str, Any]:
        """
        Reproduce an experiment from saved state.
        
        Args:
            experiment_id: ID of the experiment to reproduce
            output_dir: Output directory for reproduction
            
        Returns:
            Reproduction results
        """
        if not self.config.enabled:
            return {'error': 'Reproducibility is disabled'}
        
        experiment_dir = self.reproducibility_dir / experiment_id
        if not experiment_dir.exists():
            return {'error': f'Experiment not found: {experiment_id}'}
        
        # Load experiment state
        state = self._load_experiment_state(experiment_id)
        
        # Set random seeds to match original experiment
        self._set_random_seeds(state.seed)
        
        # Create output directory
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
        else:
            output_path = self.reproducibility_dir / f"reproduction_{experiment_id}"
            output_path.mkdir(exist_ok=True)
        
        # Copy experiment files
        import shutil
        shutil.copytree(experiment_dir, output_path / "original_experiment", dirs_exist_ok=True)
        
        reproduction_info = {
            'original_experiment_id': experiment_id,
            'reproduction_timestamp': datetime.now().isoformat(),
            'original_timestamp': state.timestamp,
            'seed': state.seed,
            'config': state.config,
            'output_directory': str(output_path)
        }
        
        # Save reproduction info
        reproduction_file = output_path / "reproduction_info.json"
        with open(reproduction_file, 'w') as f:
            json.dump(reproduction_info, f, indent=2)
        
        self.logger.info(f"Reproduced experiment: {experiment_id}")
        return reproduction_info
    
    def list_experiments(self) -> List[Dict[str, Any]]:
        """
        List all experiments.
        
        Returns:
            List of experiment information
        """
        if not self.config.enabled:
            return []
        
        experiments = []
        
        for experiment_dir in self.reproducibility_dir.iterdir():
            if experiment_dir.is_dir() and experiment_dir.name != "__pycache__":
                state_file = experiment_dir / "experiment_state.json"
                if state_file.exists():
                    try:
                        with open(state_file, 'r') as f:
                            state_dict = json.load(f)
                        
                        experiments.append({
                            'experiment_id': state_dict['experiment_id'],
                            'timestamp': state_dict['timestamp'],
                            'config': state_dict.get('config', {}),
                            'has_results': bool(state_dict.get('results')),
                            'model_count': len(state_dict.get('model_states', {})),
                            'data_count': len(state_dict.get('data_hashes', {}))
                        })
                    except Exception as e:
                        self.logger.warning(f"Failed to load experiment {experiment_dir.name}: {e}")
        
        # Sort by timestamp
        experiments.sort(key=lambda x: x['timestamp'], reverse=True)
        return experiments
    
    def cleanup_old_experiments(self, max_experiments: int = None):
        """
        Clean up old experiments to save space.
        
        Args:
            max_experiments: Maximum number of experiments to keep
        """
        if not self.config.enabled:
            return
        
        max_experiments = max_experiments or self.config.max_saved_states
        
        experiments = self.list_experiments()
        
        if len(experiments) <= max_experiments:
            return
        
        # Remove oldest experiments
        experiments_to_remove = experiments[max_experiments:]
        
        for experiment in experiments_to_remove:
            experiment_dir = self.reproducibility_dir / experiment['experiment_id']
            if experiment_dir.exists():
                import shutil
                shutil.rmtree(experiment_dir)
                self.logger.info(f"Removed old experiment: {experiment['experiment_id']}")
    
    def get_experiment_summary(self, experiment_id: str) -> Dict[str, Any]:
        """
        Get summary of an experiment.
        
        Args:
            experiment_id: ID of the experiment
            
        Returns:
            Experiment summary
        """
        if not self.config.enabled:
            return {'error': 'Reproducibility is disabled'}
        
        experiment_dir = self.reproducibility_dir / experiment_id
        if not experiment_dir.exists():
            return {'error': f'Experiment not found: {experiment_id}'}
        
        state = self._load_experiment_state(experiment_id)
        
        return {
            'experiment_id': state.experiment_id,
            'timestamp': state.timestamp,
            'seed': state.seed,
            'config': state.config,
            'model_count': len(state.model_states),
            'data_count': len(state.data_hashes),
            'has_results': bool(state.results),
            'results_summary': self._summarize_results(state.results)
        }
    
    def _summarize_results(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Summarize experiment results."""
        if not results:
            return {}
        
        summary = {
            'result_count': len(results),
            'result_keys': list(results.keys())
        }
        
        # Add specific result summaries if available
        if 'best_model' in results:
            summary['best_model'] = results['best_model']
        
        if 'overall_score' in results:
            summary['overall_score'] = results['overall_score']
        
        return summary
    
    def verify_reproducibility(self, experiment_id: str, 
                             new_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Verify that new results match original experiment results.
        
        Args:
            experiment_id: ID of the original experiment
            new_results: New results to compare
            
        Returns:
            Verification results
        """
        if not self.config.enabled:
            return {'error': 'Reproducibility is disabled'}
        
        # Load original results
        experiment_dir = self.reproducibility_dir / experiment_id
        results_file = experiment_dir / "results.json"
        
        if not results_file.exists():
            return {'error': f'No results found for experiment: {experiment_id}'}
        
        with open(results_file, 'r') as f:
            original_results = json.load(f)
        
        # Compare results
        comparison = {
            'experiment_id': experiment_id,
            'verification_timestamp': datetime.now().isoformat(),
            'matches': original_results == new_results,
            'differences': self._find_differences(original_results, new_results)
        }
        
        return comparison
    
    def _find_differences(self, original: Dict[str, Any], 
                         new: Dict[str, Any]) -> Dict[str, Any]:
        """Find differences between two result dictionaries."""
        differences = {}
        
        # Check for missing keys
        original_keys = set(original.keys())
        new_keys = set(new.keys())
        
        missing_in_new = original_keys - new_keys
        extra_in_new = new_keys - original_keys
        
        if missing_in_new:
            differences['missing_in_new'] = list(missing_in_new)
        
        if extra_in_new:
            differences['extra_in_new'] = list(extra_in_new)
        
        # Check for value differences in common keys
        common_keys = original_keys & new_keys
        value_differences = {}
        
        for key in common_keys:
            if original[key] != new[key]:
                value_differences[key] = {
                    'original': original[key],
                    'new': new[key]
                }
        
        if value_differences:
            differences['value_differences'] = value_differences
        
        return differences 