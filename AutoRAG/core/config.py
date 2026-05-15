"""
Configuration management for the model comparison system.
"""

import os
import json
import logging
from typing import Dict, Any, Optional
from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    import pathlib
    env_path = pathlib.Path(__file__).parent.parent / '.env'
    load_dotenv(env_path)
    print(f"[DEBUG] Loading .env from: {env_path}")
except ImportError:
    pass

logger = logging.getLogger(__name__)

@dataclass
class ChunkingConfig:
    """Configuration for text chunking."""
    chunk_size: int = 512
    chunk_overlap: int = 100
    min_chunk_length: int = 10
    max_chunk_length: int = 4096
    min_content_ratio: float = 0.1
    enable_validation: bool = True
    enable_deduplication: bool = True

@dataclass
class EmbeddingConfig:
    """Configuration for embedding generation."""
    batch_size: int = 32
    max_retries: int = 3
    retry_delay: float = 1.0
    retry_backoff: float = 2.0
    enable_caching: bool = True
    memory_warning_threshold: float = 85.0
    memory_critical_threshold: float = 95.0
    max_model_cache_size: int = 2
    adaptive_batch_size_min: int = 8
    adaptive_batch_size_max: int = 64

@dataclass
class VectorDBConfig:
    """Configuration for vector database operations."""
    enable_transactions: bool = True
    max_backup_files: int = 10
    collection_timeout: int = 30
    batch_insert_size: int = 100

@dataclass
class SystemConfig:
    """Main system configuration."""
    chunking: ChunkingConfig
    embedding: EmbeddingConfig
    vector_db: VectorDBConfig
    log_level: str = "INFO"
    enable_monitoring: bool = True
    
    @classmethod
    def load_from_file(cls, config_path: Path) -> 'SystemConfig':
        """Load configuration from JSON file."""
        try:
            if not config_path.exists():
                logger.info(f"Config file not found at {config_path}, using defaults")
                return cls.default()
            
            with open(config_path, 'r') as f:
                config_data = json.load(f)
            
            # Parse nested configurations
            chunking_config = ChunkingConfig(**config_data.get('chunking', {}))
            embedding_config = EmbeddingConfig(**config_data.get('embedding', {}))
            vector_db_config = VectorDBConfig(**config_data.get('vector_db', {}))
            
            return cls(
                chunking=chunking_config,
                embedding=embedding_config,
                vector_db=vector_db_config,
                log_level=config_data.get('log_level', 'INFO'),
                enable_monitoring=config_data.get('enable_monitoring', True)
            )
            
        except Exception as e:
            logger.error(f"Error loading config from {config_path}: {e}")
            logger.info("Using default configuration")
            return cls.default()
    
    @classmethod
    def load_from_env(cls) -> 'SystemConfig':
        """Load configuration from environment variables."""
        try:
            # Chunking configuration
            chunking_config = ChunkingConfig(
                chunk_size=int(os.getenv('CHUNK_SIZE', 512)),
                chunk_overlap=int(os.getenv('CHUNK_OVERLAP', 100)),
                min_chunk_length=int(os.getenv('MIN_CHUNK_LENGTH', 10)),
                max_chunk_length=int(os.getenv('MAX_CHUNK_LENGTH', 4096)),
                min_content_ratio=float(os.getenv('MIN_CONTENT_RATIO', 0.1)),
                enable_validation=os.getenv('ENABLE_CHUNK_VALIDATION', 'true').lower() == 'true',
                enable_deduplication=os.getenv('ENABLE_CHUNK_DEDUP', 'true').lower() == 'true'
            )
            
            # Embedding configuration
            embedding_config = EmbeddingConfig(
                batch_size=int(os.getenv('EMBEDDING_BATCH_SIZE', 32)),
                max_retries=int(os.getenv('EMBEDDING_MAX_RETRIES', 3)),
                retry_delay=float(os.getenv('EMBEDDING_RETRY_DELAY', 1.0)),
                retry_backoff=float(os.getenv('EMBEDDING_RETRY_BACKOFF', 2.0)),
                enable_caching=os.getenv('ENABLE_EMBEDDING_CACHE', 'true').lower() == 'true',
                memory_warning_threshold=float(os.getenv('MEMORY_WARNING_THRESHOLD', 85.0)),
                memory_critical_threshold=float(os.getenv('MEMORY_CRITICAL_THRESHOLD', 95.0)),
                max_model_cache_size=int(os.getenv('MAX_MODEL_CACHE_SIZE', 2)),
                adaptive_batch_size_min=int(os.getenv('ADAPTIVE_BATCH_SIZE_MIN', 8)),
                adaptive_batch_size_max=int(os.getenv('ADAPTIVE_BATCH_SIZE_MAX', 64))
            )
            
            # Vector DB configuration
            vector_db_config = VectorDBConfig(
                enable_transactions=os.getenv('ENABLE_VECTOR_DB_TRANSACTIONS', 'true').lower() == 'true',
                max_backup_files=int(os.getenv('MAX_BACKUP_FILES', 10)),
                collection_timeout=int(os.getenv('COLLECTION_TIMEOUT', 30)),
                batch_insert_size=int(os.getenv('BATCH_INSERT_SIZE', 100))
            )
            
            return cls(
                chunking=chunking_config,
                embedding=embedding_config,
                vector_db=vector_db_config,
                log_level=os.getenv('LOG_LEVEL', 'INFO'),
                enable_monitoring=os.getenv('ENABLE_MONITORING', 'true').lower() == 'true'
            )
            
        except Exception as e:
            logger.error(f"Error loading config from environment: {e}")
            logger.info("Using default configuration")
            return cls.default()
    
    @classmethod
    def default(cls) -> 'SystemConfig':
        """Create default configuration."""
        return cls(
            chunking=ChunkingConfig(),
            embedding=EmbeddingConfig(),
            vector_db=VectorDBConfig()
        )
    
    def save_to_file(self, config_path: Path) -> None:
        """Save configuration to JSON file."""
        try:
            config_path.parent.mkdir(parents=True, exist_ok=True)
            
            config_data = asdict(self)
            config_data['saved_at'] = datetime.now().isoformat()
            
            with open(config_path, 'w') as f:
                json.dump(config_data, f, indent=2)
            
            logger.info(f"Configuration saved to {config_path}")
            
        except Exception as e:
            logger.error(f"Error saving config to {config_path}: {e}")
    
    def update_from_dict(self, updates: Dict[str, Any]) -> None:
        """Update configuration from dictionary."""
        try:
            if 'chunking' in updates:
                for key, value in updates['chunking'].items():
                    if hasattr(self.chunking, key):
                        setattr(self.chunking, key, value)
            
            if 'embedding' in updates:
                for key, value in updates['embedding'].items():
                    if hasattr(self.embedding, key):
                        setattr(self.embedding, key, value)
            
            if 'vector_db' in updates:
                for key, value in updates['vector_db'].items():
                    if hasattr(self.vector_db, key):
                        setattr(self.vector_db, key, value)
            
            # Update top-level settings
            for key in ['log_level', 'enable_monitoring']:
                if key in updates:
                    setattr(self, key, updates[key])
                    
        except Exception as e:
            logger.error(f"Error updating configuration: {e}")


class ConfigManager:
    """Manages system configuration with hot-reloading support."""
    
    def __init__(self, config_path: Optional[Path] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path or Path("./config/system_config.json")
        self._config = None
        self._last_modified = None
        
    @property
    def config(self) -> SystemConfig:
        """Get current configuration with hot-reloading."""
        if self._config is None:
            self._load_config()
        elif self._should_reload():
            logger.info("Configuration file changed, reloading...")
            self._load_config()
        
        return self._config
    
    def _load_config(self) -> None:
        """Load configuration from file or environment."""
        try:
            # Try loading from file first
            if self.config_path.exists():
                self._config = SystemConfig.load_from_file(self.config_path)
                self._last_modified = self.config_path.stat().st_mtime
            else:
                # Fall back to environment variables
                self._config = SystemConfig.load_from_env()
                
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            self._config = SystemConfig.default()
    
    def _should_reload(self) -> bool:
        """Check if configuration file has been modified."""
        try:
            if not self.config_path.exists():
                return False
            
            current_modified = self.config_path.stat().st_mtime
            return current_modified != self._last_modified
            
        except Exception:
            return False
    
    def save_config(self) -> None:
        """Save current configuration to file."""
        if self._config:
            self._config.save_to_file(self.config_path)
            self._last_modified = self.config_path.stat().st_mtime
    
    def update_config(self, updates: Dict[str, Any]) -> None:
        """Update configuration and save to file."""
        if self._config:
            self._config.update_from_dict(updates)
            self.save_config()


# Global configuration manager instance
_config_manager = None

def get_config_manager(config_path: Optional[Path] = None) -> ConfigManager:
    """Get global configuration manager instance."""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager(config_path)
    return _config_manager

def get_config() -> SystemConfig:
    """Get current system configuration."""
    return get_config_manager().config