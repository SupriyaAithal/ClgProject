"""
API routes for feature orchestration functionality
Provides REST endpoints for managing and testing RAG feature combinations.
"""

import os
import sys
import json
import uuid
import time
from typing import Dict, List, Any, Optional
from pathlib import Path

# Add app/ directory to path to access modules
_current_dir = Path(__file__).parent
_project_root = _current_dir.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
if str(_project_root / 'app') not in sys.path:
    sys.path.insert(0, str(_project_root / 'app'))

from flask import Blueprint, jsonify, request, send_file

# Import evaluation components
try:
    # Try app/ structure first
    from app.application.use_cases.evaluation.config import EvaluationConfig
    from app.application.services.feature_orchestrator import FeatureOrchestrator, create_feature_orchestrator
    from app.application.use_cases.evaluation.validation import (
        EvaluationError,
        InputValidationError,
        FeatureCombinationRequest,
        FeatureOrchestrationRequest,
        validate_feature_combination,
        safe_json_loads
    )
    from app.shared.utils.logging import get_logger
except ImportError:
    # Fallback to root-level modules
    try:
        from evaluation.config import EvaluationConfig
        from evaluation.feature_orchestrator import FeatureOrchestrator, create_feature_orchestrator
        from evaluation.validation import (
            EvaluationError,
            InputValidationError,
            FeatureCombinationRequest,
            FeatureOrchestrationRequest,
            validate_feature_combination,
            safe_json_loads
        )
        from utils.logging import get_logger
    except ImportError:
        # Last fallback - try AutoRAG prefix
        from AutoRAG.evaluation.config import EvaluationConfig
        from AutoRAG.evaluation.feature_orchestrator import FeatureOrchestrator, create_feature_orchestrator
        from AutoRAG.evaluation.validation import (
            EvaluationError,
            InputValidationError,
            FeatureCombinationRequest,
            FeatureOrchestrationRequest,
            validate_feature_combination,
            safe_json_loads
        )
        from AutoRAG.utils.logging import get_logger

logger = get_logger(__name__)

# Create blueprint
feature_orchestration_bp = Blueprint('feature_orchestration', __name__)

# Global orchestrator cache
_orchestrator_cache: Dict[str, FeatureOrchestrator] = {}


def get_orchestrator(config_data: Optional[Dict] = None) -> FeatureOrchestrator:
    """Get or create feature orchestrator instance"""
    try:
        # Create cache key based on config
        config_key = json.dumps(config_data or {}, sort_keys=True)
        
        if config_key not in _orchestrator_cache:
            config = EvaluationConfig(**(config_data or {}))
            orchestrator = create_feature_orchestrator(config)
            _orchestrator_cache[config_key] = orchestrator
            logger.debug(f"Created new orchestrator instance")
        
        return _orchestrator_cache[config_key]
        
    except Exception as e:
        logger.error(f"Failed to create orchestrator: {e}")
        raise EvaluationError(f"Orchestrator creation failed: {e}")


@feature_orchestration_bp.route('/api/feature-orchestration/combinations', methods=['GET'])
def get_feature_combinations():
    """Get all available feature combinations"""
    try:
        # Parse query parameters
        include_baseline = request.args.get('include_baseline', 'true').lower() == 'true'
        max_features = int(request.args.get('max_features', '3'))
        custom_features = request.args.getlist('custom_features')
        
        # Get configuration from request
        config_data = request.args.get('config')
        if config_data:
            config_data = safe_json_loads(config_data)
        
        # Get orchestrator
        orchestrator = get_orchestrator(config_data)
        
        # Generate combinations
        combinations = orchestrator.generate_feature_combinations(
            include_baseline=include_baseline,
            max_features=max_features,
            custom_features=custom_features if custom_features else None
        )
        
        # Convert to serializable format
        combinations_data = []
        for combo in combinations:
            combinations_data.append({
                'features': combo.features,
                'name': combo.name,
                'description': combo.description,
                'dependencies': combo.dependencies,
                'compatible_models': combo.compatible_models,
                'compatible_chunks': combo.compatible_chunks,
                'is_valid': combo.is_valid,
                'validation_error': combo.validation_error
            })
        
        return jsonify({
            'status': 'success',
            'combinations': combinations_data,
            'total': len(combinations_data),
            'parameters': {
                'include_baseline': include_baseline,
                'max_features': max_features,
                'custom_features': custom_features
            }
        })
        
    except Exception as e:
        logger.error(f"Error getting feature combinations: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@feature_orchestration_bp.route('/api/feature-orchestration/validate', methods=['POST'])
def validate_features():
    """Validate a specific feature combination"""
    try:
        data = request.get_json()
        if not data or 'features' not in data:
            return jsonify({
                'status': 'error',
                'message': 'Features list is required'
            }), 400
        
        features = data['features']
        
        # Validate the combination
        is_valid, error_message = validate_feature_combination(features)
        
        return jsonify({
            'status': 'success',
            'features': features,
            'is_valid': is_valid,
            'error_message': error_message,
            'validation_details': {
                'feature_count': len(features),
                'has_baseline': 'baseline' in features,
                'has_conflicting_features': ('q_hyde' in features and 'q_expansion' in features),
                'has_future_features': 'agentic_rag' in features
            }
        })
        
    except Exception as e:
        logger.error(f"Error validating features: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@feature_orchestration_bp.route('/api/feature-orchestration/test-combination', methods=['POST'])
def test_feature_combination():
    """Test a specific feature combination"""
    try:
        # Validate request data
        data = request.get_json()
        if not data:
            return jsonify({
                'status': 'error',
                'message': 'Request data is required'
            }), 400
        
        # Validate using Pydantic model
        try:
            request_model = FeatureCombinationRequest(**data)
        except Exception as e:
            return jsonify({
                'status': 'error',
                'message': f'Invalid request data: {e}'
            }), 400
        
        # Get orchestrator
        config_data = data.get('config', {})
        orchestrator = get_orchestrator(config_data)
        
        # Generate workflow ID if not provided
        workflow_id = request_model.workflow_id or f"feature_test_{int(time.time())}"
        
        # Start testing
        logger.info(f"Starting feature combination test: {request_model.features}")
        
        results = orchestrator.test_feature_combination(
            features=request_model.features,
            models=request_model.models,
            chunks=request_model.chunks,
            test_queries=request_model.test_queries,
            workflow_id=workflow_id
        )
        
        # Convert results to serializable format
        serializable_results = {}
        for combo_key, combo_results in results.items():
            serializable_results[combo_key] = []
            for result in combo_results:
                serializable_results[combo_key].append({
                    'combination': {
                        'features': result.combination.features,
                        'name': result.combination.name,
                        'description': result.combination.description
                    },
                    'model_name': result.model_name,
                    'chunk_method': result.chunk_method,
                    'metrics': result.metrics,
                    'execution_time': result.execution_time,
                    'error': result.error,
                    'timestamp': result.timestamp
                })
        
        return jsonify({
            'status': 'success',
            'workflow_id': workflow_id,
            'features_tested': request_model.features,
            'results': serializable_results,
            'summary': {
                'total_combinations': len(results),
                'successful_tests': sum(1 for combo_results in results.values() 
                                       for result in combo_results if result.error is None),
                'failed_tests': sum(1 for combo_results in results.values() 
                                   for result in combo_results if result.error is not None)
            }
        })
        
    except Exception as e:
        logger.error(f"Error testing feature combination: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@feature_orchestration_bp.route('/api/feature-orchestration/test-all', methods=['POST'])
def test_all_combinations():
    """Test all valid feature combinations"""
    try:
        # Validate request data
        data = request.get_json()
        if not data:
            return jsonify({
                'status': 'error',
                'message': 'Request data is required'
            }), 400
        
        # Validate using Pydantic model
        try:
            request_model = FeatureOrchestrationRequest(**data)
        except Exception as e:
            return jsonify({
                'status': 'error',
                'message': f'Invalid request data: {e}'
            }), 400
        
        # Get orchestrator
        config_data = data.get('config', {})
        orchestrator = get_orchestrator(config_data)
        
        # Generate workflow ID if not provided
        workflow_id = request_model.workflow_id or f"feature_orchestration_{int(time.time())}"
        
        logger.info(f"Starting comprehensive feature orchestration: {workflow_id}")
        
        # Generate all valid combinations
        combinations = orchestrator.generate_feature_combinations(
            include_baseline=request_model.include_baseline,
            max_features=request_model.max_features
        )
        
        logger.info(f"Testing {len(combinations)} feature combinations")
        
        # Test each combination
        all_results = {}
        successful_combinations = 0
        failed_combinations = 0
        
        for combo in combinations:
            if not combo.is_valid:
                logger.warning(f"Skipping invalid combination: {combo.name} - {combo.validation_error}")
                continue
                
            try:
                combo_results = orchestrator.test_feature_combination(
                    features=combo.features,
                    models=request_model.models,
                    chunks=request_model.chunks,
                    test_queries=request_model.test_queries,
                    workflow_id=f"{workflow_id}_{combo.name.replace(' ', '_')}"
                )
                
                # Merge results
                for key, value in combo_results.items():
                    if key not in all_results:
                        all_results[key] = []
                    all_results[key].extend(value)
                
                successful_combinations += 1
                
            except Exception as e:
                logger.error(f"Failed to test combination {combo.name}: {e}")
                failed_combinations += 1
        
        # Convert results to serializable format
        serializable_results = {}
        for combo_key, combo_results in all_results.items():
            serializable_results[combo_key] = []
            for result in combo_results:
                serializable_results[combo_key].append({
                    'combination': {
                        'features': result.combination.features,
                        'name': result.combination.name,
                        'description': result.combination.description
                    },
                    'model_name': result.model_name,
                    'chunk_method': result.chunk_method,
                    'metrics': result.metrics,
                    'execution_time': result.execution_time,
                    'error': result.error,
                    'timestamp': result.timestamp
                })
        
        return jsonify({
            'status': 'success',
            'workflow_id': workflow_id,
            'results': serializable_results,
            'summary': {
                'total_combinations_tested': successful_combinations,
                'failed_combinations': failed_combinations,
                'total_test_results': sum(len(results) for results in all_results.values()),
                'models_tested': request_model.models,
                'chunks_tested': request_model.chunks,
                'max_features': request_model.max_features,
                'include_baseline': request_model.include_baseline
            }
        })
        
    except Exception as e:
        logger.error(f"Error in comprehensive feature testing: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@feature_orchestration_bp.route('/api/feature-orchestration/matrix', methods=['POST'])
def generate_feature_matrix():
    """Generate feature comparison matrix"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({
                'status': 'error',
                'message': 'Request data is required'
            }), 400
        
        # Get results data
        results_data = data.get('results')
        if not results_data:
            return jsonify({
                'status': 'error',
                'message': 'Results data is required'
            }), 400
        
        metrics = data.get('metrics', ['precision', 'answer_relevancy', 'faithfulness', 'answer_similarity'])
        
        # Get orchestrator
        config_data = data.get('config', {})
        orchestrator = get_orchestrator(config_data)
        
        # Convert results data to FeatureTestResult objects
        from AutoRAG.evaluation.feature_orchestrator import FeatureTestResult, FeatureCombination
        
        test_results = []
        for combo_key, combo_results in results_data.items():
            for result_data in combo_results:
                combination = FeatureCombination(
                    features=result_data['combination']['features'],
                    name=result_data['combination']['name'],
                    description=result_data['combination']['description'],
                    dependencies=[]
                )
                
                test_result = FeatureTestResult(
                    combination=combination,
                    model_name=result_data['model_name'],
                    chunk_method=result_data['chunk_method'],
                    metrics=result_data['metrics'],
                    execution_time=result_data['execution_time'],
                    error=result_data.get('error'),
                    timestamp=result_data['timestamp']
                )
                
                test_results.append(test_result)
        
        # Generate matrix
        matrix = orchestrator.generate_feature_matrix(test_results, metrics)
        
        # Convert to serializable format
        if hasattr(matrix, 'to_dict'):
            matrix_data = matrix.to_dict('records')
        else:
            matrix_data = matrix.to_dict() if hasattr(matrix, 'to_dict') else str(matrix)
        
        return jsonify({
            'status': 'success',
            'matrix': matrix_data,
            'metrics': metrics,
            'shape': list(matrix.shape) if hasattr(matrix, 'shape') else None
        })
        
    except Exception as e:
        logger.error(f"Error generating feature matrix: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@feature_orchestration_bp.route('/api/feature-orchestration/export', methods=['POST'])
def export_results():
    """Export feature orchestration results"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({
                'status': 'error',
                'message': 'Request data is required'
            }), 400
        
        results_data = data.get('results')
        export_format = data.get('format', 'json')
        filename = data.get('filename')
        
        if not results_data:
            return jsonify({
                'status': 'error',
                'message': 'Results data is required'
            }), 400
        
        # Get orchestrator
        config_data = data.get('config', {})
        orchestrator = get_orchestrator(config_data)
        
        # Export results
        export_path = orchestrator.export_results(
            results=results_data,
            format=export_format,
            filename=filename
        )
        
        # Return file for download
        if os.path.exists(export_path):
            return send_file(
                export_path,
                as_attachment=True,
                download_name=os.path.basename(export_path)
            )
        else:
            return jsonify({
                'status': 'error',
                'message': 'Export file not found'
            }), 404
        
    except Exception as e:
        logger.error(f"Error exporting results: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@feature_orchestration_bp.route('/api/feature-orchestration/ui-components', methods=['GET'])
def get_ui_components():
    """Get HTML UI components for feature selection"""
    try:
        # Get configuration from request
        config_data = request.args.get('config')
        if config_data:
            config_data = safe_json_loads(config_data)
        
        # Get orchestrator
        orchestrator = get_orchestrator(config_data)
        
        # Generate UI components
        ui_components = orchestrator.get_ui_components()
        
        return jsonify({
            'status': 'success',
            'components': ui_components
        })
        
    except Exception as e:
        logger.error(f"Error getting UI components: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@feature_orchestration_bp.route('/api/feature-orchestration/notebook-workflow', methods=['POST'])
def run_notebook_workflow():
    """Run the complete notebook workflow replication"""
    try:
        data = request.get_json() or {}
        
        models = data.get('models')
        chunks = data.get('chunks')
        use_step = data.get('use_step')
        
        # Get orchestrator
        config_data = data.get('config', {})
        orchestrator = get_orchestrator(config_data)
        
        logger.info("Starting notebook workflow replication")
        
        # Run notebook workflow
        results = orchestrator.run_notebook_workflow(
            models=models,
            chunks=chunks,
            use_step=use_step
        )
        
        return jsonify({
            'status': 'success',
            'workflow_type': 'notebook_replication',
            'results': results
        })
        
    except Exception as e:
        logger.error(f"Error in notebook workflow: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@feature_orchestration_bp.route('/api/feature-orchestration/status/<workflow_id>', methods=['GET'])
def get_workflow_status(workflow_id):
    """Get status of a feature orchestration workflow"""
    try:
        # Try to get status from monitoring system
        orchestrator = get_orchestrator()
        
        # Check if orchestrator has monitoring capabilities
        if hasattr(orchestrator, 'monitor') and orchestrator.monitor:
            try:
                status_data = orchestrator.monitor.get_workflow_status(workflow_id)
                if status_data:
                    return jsonify({
                        'status': 'success',
                        'workflow_id': workflow_id,
                        'workflow_status': status_data
                    })
            except Exception as e:
                logger.debug(f"Monitor status retrieval failed: {e}")
        
        # Fallback to file-based status
        status_file = Path(f"./feature_orchestration_results/monitoring/{workflow_id}_status.json")
        
        if status_file.exists():
            with open(status_file, 'r') as f:
                status_data = json.load(f)
            
            return jsonify({
                'status': 'success',
                'workflow_id': workflow_id,
                'workflow_status': status_data
            })
        else:
            return jsonify({
                'status': 'success',
                'workflow_id': workflow_id,
                'workflow_status': {
                    'status': 'not_found',
                    'message': 'Workflow status not found'
                }
            })
        
    except Exception as e:
        logger.error(f"Error getting workflow status: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@feature_orchestration_bp.route('/api/feature-orchestration/health', methods=['GET'])
def health_check():
    """Health check endpoint for feature orchestration service"""
    try:
        # Basic health check - ensure orchestrator can be created
        orchestrator = get_orchestrator()
        
        # Check if required components are available
        health_status = {
            'orchestrator': 'healthy',
            'rag_features': 'healthy' if orchestrator.rag_features else 'unavailable',
            'evaluation_workflow': 'healthy' if orchestrator.evaluation_workflow else 'unavailable',
            'cache_size': len(_orchestrator_cache),
            'available_features': orchestrator.SPECIFIC_FEATURES
        }
        
        return jsonify({
            'status': 'healthy',
            'service': 'feature_orchestration',
            'details': health_status
        })
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return jsonify({
            'status': 'unhealthy',
            'service': 'feature_orchestration',
            'error': str(e)
        }), 503


# Error handlers for the blueprint
@feature_orchestration_bp.errorhandler(EvaluationError)
def handle_evaluation_error(error):
    """Handle evaluation errors"""
    logger.error(f"Evaluation error: {error}")
    return jsonify({
        'status': 'error',
        'error_type': 'evaluation_error',
        'message': str(error)
    }), 400


@feature_orchestration_bp.errorhandler(InputValidationError)
def handle_validation_error(error):
    """Handle input validation errors"""
    logger.error(f"Validation error: {error}")
    return jsonify({
        'status': 'error',
        'error_type': 'validation_error',
        'message': str(error)
    }), 400


@feature_orchestration_bp.errorhandler(500)
def handle_internal_error(error):
    """Handle internal server errors"""
    logger.error(f"Internal error: {error}")
    return jsonify({
        'status': 'error',
        'error_type': 'internal_error',
        'message': 'An internal server error occurred'
    }), 500


if __name__ == "__main__":
    """Test the API routes"""
    from flask import Flask
    
    app = Flask(__name__)
    app.register_blueprint(feature_orchestration_bp)
    
    print("Feature Orchestration API routes registered")
    print("Available routes:")
    for rule in app.url_map.iter_rules():
        if 'feature-orchestration' in rule.rule:
            print(f"  {rule.methods} {rule.rule}")