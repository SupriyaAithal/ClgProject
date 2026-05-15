import logging
from typing import Optional

_DEFAULT_LOG_LEVEL = logging.INFO

# Configure root logger only once
logging.basicConfig(level=_DEFAULT_LOG_LEVEL,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a module-level logger with standard formatting."""
    return logging.getLogger(name or __name__) 