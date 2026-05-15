"""Model comparison lab package"""

# Try to import SimpleModelComparisonWorkflow, but don't fail if it's not available
# This allows the package to be imported even if dependencies aren't fully configured
try:
    from .simple_model_comparison_workflow import SimpleModelComparisonWorkflow
    __all__ = ['SimpleModelComparisonWorkflow']
except (ImportError, ValueError) as e:
    # If import fails (e.g., due to missing environment variables), 
    # still allow the package to be imported
    SimpleModelComparisonWorkflow = None
    __all__ = []

__version__ = '0.1.0'
