#!/usr/bin/env python3
"""
Vector Indexing Technology Routes
Flask routes for the vector indexing technology comparison and configuration system.
"""

import logging
import json
from datetime import datetime
from typing import Dict, List, Any, Optional

from flask import Blueprint, request, jsonify, render_template, redirect, url_for, flash
from jinja2 import TemplateNotFound

# Import vector indexing system
import sys
from pathlib import Path

# Add AutoRAG directory to path so app/ can be imported
_current_dir = Path(__file__).parent
_project_root = _current_dir.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

try:
    # Direct imports from original structure
    from AutoRAG.config.vector_indexing_config import (
        VectorIndexingConfig,
        VectorIndexingTechnology,
    )
    from AutoRAG.vector_indexing.manager import (
        VectorIndexingManager,
        get_vector_indexing_manager,
        create_test_documents,
        run_quick_evaluation
    )
    VECTOR_INDEXING_AVAILABLE = True
except ImportError:
    # Fallback
    try:
        from AutoRAG.vector_indexing import (
            VectorIndexingConfig,
            VectorIndexingTechnology,
            VectorIndexingManager,
            VectorIndexingEvaluator,
            get_vector_indexing_manager,
            create_test_documents,
            run_quick_evaluation
        )
        VECTOR_INDEXING_AVAILABLE = True
    except ImportError as e:
        logging.warning(f"Vector indexing system not available: {e}")
        VECTOR_INDEXING_AVAILABLE = False

logger = logging.getLogger(__name__)

# Create blueprint
vector_indexing_bp = Blueprint('vector_indexing', __name__, url_prefix='/vector-indexing-tech')

@vector_indexing_bp.route('/')
def vector_indexing_tech_home():
    """Vector indexing technology management home page."""
    if not VECTOR_INDEXING_AVAILABLE:
        return render_template('error.html', 
                             error_title="Vector Indexing Not Available",
                             error_message="Vector indexing system is not properly installed or configured.")
    
    try:
        # Get vector indexing manager
        manager = get_vector_indexing_manager()
        
        # Get current configuration
        status = {
            "enabled": True,
            "current_technology": manager.get_current_technology().value,
            "configuration": manager.get_technology_config(),
            "available_technologies": manager.get_available_technologies(),
            "validation": manager.validate_current_configuration()
        }
        
        return render_template('vector_indexing_tech_home.html',
                             status=status,
                             all_technologies=[tech.value for tech in VectorIndexingTechnology])
        
    except Exception as e:
        logger.error(f"Error loading vector indexing tech home: {e}")
        return render_template('vector_indexing_tech_home.html',
                             status={"enabled": False, "error": str(e)},
                             all_technologies=[])

@vector_indexing_bp.route('/api/status')
def get_status():
    """Get current vector indexing status."""
    if not VECTOR_INDEXING_AVAILABLE:
        return jsonify({
            'success': False,
            'error': 'Vector indexing system not available'
        }), 503
    
    try:
        manager = get_vector_indexing_manager()
        
        status = {
            "enabled": True,
            "current_technology": manager.get_current_technology().value,
            "configuration": manager.get_technology_config(),
            "available_technologies": manager.get_available_technologies(),
            "validation": manager.validate_current_configuration()
        }
        
        return jsonify({
            'success': True,
            'status': status
        })
        
    except Exception as e:
        logger.error(f"Error getting vector indexing status: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@vector_indexing_bp.route('/api/set_technology', methods=['POST'])
def set_technology():
    """Set vector indexing technology."""
    if not VECTOR_INDEXING_AVAILABLE:
        return jsonify({
            'success': False,
            'error': 'Vector indexing system not available'
        }), 503
    
    try:
        data = request.get_json()
        
        if 'technology' not in data:
            return jsonify({
                'success': False,
                'error': 'Technology parameter required'
            }), 400
        
        technology = data['technology']
        technology_params = data.get('technology_params', {})
        
        # Get manager and set technology
        manager = get_vector_indexing_manager()
        
        # Convert string to enum
        if isinstance(technology, str):
            tech_enum = VectorIndexingTechnology(technology.upper())
        else:
            tech_enum = technology
        
        manager.set_technology(tech_enum, technology_params)
        
        # Get updated configuration
        new_config = manager.get_technology_config()
        
        return jsonify({
            'success': True,
            'message': f'Technology set to {tech_enum.value}',
            'technology': tech_enum.value,
            'configuration': new_config
        })
        
    except ValueError as e:
        return jsonify({
            'success': False,
            'error': f'Invalid technology: {e}'
        }), 400
    except Exception as e:
        logger.error(f"Error setting technology: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@vector_indexing_bp.route('/api/get_recommendation', methods=['POST'])
def get_recommendation():
    """Get technology recommendation based on use case."""
    if not VECTOR_INDEXING_AVAILABLE:
        return jsonify({
            'success': False,
            'error': 'Vector indexing system not available'
        }), 503
    
    try:
        data = request.get_json()
        
        use_case = data.get('use_case', 'general')
        performance_priority = data.get('performance_priority', 'balanced')
        
        manager = get_vector_indexing_manager()
        recommendation = manager.recommend_technology(use_case, performance_priority)
        
        return jsonify({
            'success': True,
            'recommendation': recommendation
        })
        
    except Exception as e:
        logger.error(f"Error getting recommendation: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@vector_indexing_bp.route('/evaluation')
def evaluation_page():
    """Vector indexing technology evaluation page."""
    if not VECTOR_INDEXING_AVAILABLE:
        return render_template('error.html', 
                             error_title="Vector Indexing Not Available",
                             error_message="Vector indexing system is not properly installed or configured.")
    
    try:
        manager = get_vector_indexing_manager()
        available_technologies = manager.get_available_technologies()
        
        try:
            return render_template(
                'vector_indexing_evaluation.html',
                available_technologies=available_technologies,
                all_technologies=[tech.value for tech in VectorIndexingTechnology]
            )
        except TemplateNotFound:
            logger.info("vector_indexing_evaluation.html not found; using evaluation.html template")
            return render_template(
                'evaluation.html',
                available_technologies=available_technologies,
                all_technologies=[tech.value for tech in VectorIndexingTechnology]
            )
        
    except Exception as e:
        logger.error(f"Error loading evaluation page: {e}")
        return render_template(
            'error.html',
            error_title="Evaluation Page Error",
            error_message=str(e)
        )

@vector_indexing_bp.route('/api/run_evaluation', methods=['POST'])
def run_evaluation():
    """Run vector indexing technology evaluation."""
    if not VECTOR_INDEXING_AVAILABLE:
        return jsonify({
            'success': False,
            'error': 'Vector indexing system not available'
        }), 503
    
    try:
        data = request.get_json()
        
        # Parse evaluation parameters
        technologies_to_test = data.get('technologies', [])
        quick_evaluation = data.get('quick_evaluation', True)
        num_test_docs = int(data.get('num_test_docs', 1000))
        test_dimensions = data.get('test_dimensions', [512])
        
        # Convert technology strings to enums
        tech_enums = []
        if technologies_to_test:
            for tech in technologies_to_test:
                try:
                    tech_enums.append(VectorIndexingTechnology(tech.upper()))
                except ValueError:
                    logger.warning(f"Invalid technology: {tech}")
        
        # Run evaluation
        if quick_evaluation:
            # Use quick evaluation function
            results = run_quick_evaluation(
                num_test_docs=num_test_docs,
                test_dimensions=test_dimensions,
                technologies=tech_enums if tech_enums else None,
                output_dir="./vector_indexing_evaluation"
            )
        else:
            # Use comprehensive evaluation
            manager = get_vector_indexing_manager()
            results = manager.evaluate_technologies(
                technologies=tech_enums if tech_enums else None,
                quick_evaluation=False
            )
        
        return jsonify({
            'success': True,
            'message': 'Vector indexing evaluation completed',
            'results': results,
            'evaluation_timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error running evaluation: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@vector_indexing_bp.route('/api/run_quick_evaluation', methods=['POST'])
def run_quick_evaluation_api():
    """Run quick vector indexing evaluation with default parameters."""
    if not VECTOR_INDEXING_AVAILABLE:
        return jsonify({
            'success': False,
            'error': 'Vector indexing system not available'
        }), 503
    
    try:
        # Get available technologies
        manager = get_vector_indexing_manager()
        available_techs = [tech for tech in VectorIndexingTechnology 
                          if tech.value in manager.get_available_technologies()]
        
        # Run quick evaluation with available technologies
        results = run_quick_evaluation(
            num_test_docs=500,
            test_dimensions=[512],
            technologies=available_techs[:2],  # Test only first 2 available technologies
            output_dir="./vector_indexing_evaluation"
        )
        
        return jsonify({
            'success': True,
            'message': 'Quick evaluation completed',
            'results': results,
            'technologies_tested': [tech.value for tech in available_techs[:2]]
        })
        
    except Exception as e:
        logger.error(f"Error running quick evaluation: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@vector_indexing_bp.route('/workflow-integration')
def workflow_integration_page():
    """Page for integrating vector indexing with workflows."""
    if not VECTOR_INDEXING_AVAILABLE:
        return render_template('error.html', 
                             error_title="Vector Indexing Not Available",
                             error_message="Vector indexing system is not properly installed or configured.")
    
    try:
        manager = get_vector_indexing_manager()
        
        # Get integration configuration
        integration_config = manager.create_workflow_integration_config()
        status = {
            "current_technology": manager.get_current_technology().value,
            "available_technologies": manager.get_available_technologies(),
            "integration_config": integration_config
        }
        
        return render_template('vector_indexing_workflow.html',
                             status=status)
        
    except Exception as e:
        logger.error(f"Error loading workflow integration page: {e}")
        return render_template('vector_indexing_workflow.html',
                             status={"error": str(e)})

@vector_indexing_bp.route('/api/workflow_integration_config')
def get_workflow_integration_config():
    """Get configuration for workflow integration."""
    if not VECTOR_INDEXING_AVAILABLE:
        return jsonify({
            'success': False,
            'error': 'Vector indexing system not available'
        }), 503
    
    try:
        manager = get_vector_indexing_manager()
        integration_config = manager.create_workflow_integration_config()
        
        return jsonify({
            'success': True,
            'integration_config': integration_config
        })
        
    except Exception as e:
        logger.error(f"Error getting workflow integration config: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@vector_indexing_bp.route('/api/validate_configuration')
def validate_configuration():
    """Validate current vector indexing configuration."""
    if not VECTOR_INDEXING_AVAILABLE:
        return jsonify({
            'success': False,
            'error': 'Vector indexing system not available'
        }), 503
    
    try:
        manager = get_vector_indexing_manager()
        validation = manager.validate_current_configuration()
        
        return jsonify({
            'success': True,
            'validation': validation
        })
        
    except Exception as e:
        logger.error(f"Error validating configuration: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500
