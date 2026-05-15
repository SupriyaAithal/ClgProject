"""
Core package for document processing, embedding, and workflow management.
"""

from pathlib import Path

# Base paths
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / 'data'
UPLOAD_DIR = ROOT_DIR / 'uploads'
RESULTS_DIR = ROOT_DIR / 'results'
VECTOR_DIR = ROOT_DIR / 'vectors'

# Ensure directories exist
for directory in [DATA_DIR, UPLOAD_DIR, RESULTS_DIR, VECTOR_DIR]:
    directory.mkdir(exist_ok=True)

# Version
__version__ = '2.0.0' 