#!/usr/bin/env python3
"""
Simplified status routes that use the new progress tracking system
These routes replace the complex existing progress tracking
"""

import logging
from flask import render_template, jsonify, flash, redirect, url_for

import sys
from pathlib import Path

# Add AutoRAG directory to path so app/ can be imported
_current_dir = Path(__file__).parent
_project_root = _current_dir.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

# Direct import - try simple path first to ensure singleton consistency
try:
    from simple_progress_tracker import get_progress_tracker
except ImportError:
    try:
        from AutoRAG.simple_progress_tracker import get_progress_tracker
    except ImportError:
        # Last fallback
        def get_progress_tracker():
            return None

logger = logging.getLogger(__name__)


def setup_simple_status_routes(app, workflow_status):
    """
    Setup simplified status routes that replace the existing complex ones
    """

    @app.route('/status-new/<workflow_id>')
    def simple_workflow_status_page(workflow_id):
        """New simplified workflow status page"""
        logger.info(f"Simple status page accessed for workflow: {workflow_id}")

        try:
            # Get progress data from new tracker
            tracker = get_progress_tracker()
            progress = tracker.get_progress(workflow_id)

            if not progress:
                # Fall back to old system if workflow not found in new tracker
                if workflow_id not in workflow_status:
                    flash('Workflow not found.', 'error')
                    return redirect(url_for('list_workflows'))

                # Convert old format to new format for display
                old_data = workflow_status[workflow_id]
                workflow_data = {
                    'status': old_data.get('status', 'unknown'),
                    'progress': old_data.get('progress', 'No status available'),
                    'progress_percent': old_data.get('progress_percent', 0),
                    'error': old_data.get('error'),
                    'selected_chunking_methods': old_data.get('selected_chunking_methods', []),
                    'selected_embedding_models': old_data.get('selected_embedding_models', []),
                    'uploaded_files': old_data.get('uploaded_files', [])
                }
            else:
                # Use new progress data
                workflow_data = {
                    'status': progress.status,
                    'progress': progress.message,
                    'progress_percent': progress.progress_percent,
                    'error': progress.error,
                    'selected_chunking_methods': workflow_status.get(workflow_id, {}).get('selected_chunking_methods', []),
                    'selected_embedding_models': workflow_status.get(workflow_id, {}).get('selected_embedding_models', []),
                    'uploaded_files': workflow_status.get(workflow_id, {}).get('uploaded_files', [])
                }

            logger.info(f"Rendering new status template with: {workflow_data}")
            return render_template('simple_workflow_status_new.html',
                                 workflow_id=workflow_id,
                                 workflow=workflow_data)

        except Exception as e:
            logger.error(f"Error in simple status page: {e}")
            flash(f'Error loading workflow status: {str(e)}', 'error')
            return redirect(url_for('list_workflows'))

    @app.route('/api/status-new/<workflow_id>')
    def simple_workflow_status_api(workflow_id):
        """New simplified API endpoint for workflow status"""
        try:
            tracker = get_progress_tracker()
            progress_data = tracker.get_progress_dict(workflow_id)

            if not progress_data:
                # Fall back to old system
                if workflow_id not in workflow_status:
                    return jsonify({
                        'status': 'error',
                        'error': 'Workflow not found',
                        'progress': 'Workflow not found'
                    }), 404

                # Convert old format
                old_data = workflow_status[workflow_id]
                progress_data = {
                    'status': old_data.get('status', 'unknown'),
                    'progress': old_data.get('progress', 'No status available'),
                    'progress_percent': old_data.get('progress_percent', 0),
                    'error': old_data.get('error')
                }

            return jsonify(progress_data)

        except Exception as e:
            logger.error(f"Error in simple status API: {e}")
            return jsonify({
                'status': 'error',
                'error': str(e),
                'progress': 'Error getting status'
            }), 500

    @app.route('/api/migrate-workflow/<workflow_id>')
    def migrate_workflow_to_new_tracker(workflow_id):
        """Migrate a workflow from old system to new tracker"""
        try:
            if workflow_id not in workflow_status:
                return jsonify({'error': 'Workflow not found in old system'}), 404

            old_data = workflow_status[workflow_id]
            tracker = get_progress_tracker()

            # Create workflow in new tracker if it doesn't exist
            existing = tracker.get_progress(workflow_id)
            if not existing:
                tracker.create_workflow(workflow_id, old_data.get('progress', 'Migrated workflow'))

                # Update status based on old data
                status = old_data.get('status', 'unknown')
                progress_percent = old_data.get('progress_percent', 0)
                message = old_data.get('progress', 'Migrated workflow')

                if status == 'running':
                    tracker.start_workflow(workflow_id, message)
                    tracker.update_progress(workflow_id, progress_percent, message)
                elif status == 'completed':
                    tracker.complete_workflow(workflow_id, message)
                elif status == 'failed':
                    error = old_data.get('error', 'Unknown error')
                    tracker.fail_workflow(workflow_id, error, message)

                return jsonify({'success': True, 'message': 'Workflow migrated successfully'})
            else:
                return jsonify({'success': True, 'message': 'Workflow already exists in new tracker'})

        except Exception as e:
            logger.error(f"Error migrating workflow: {e}")
            return jsonify({'error': str(e)}), 500

    logger.info("Simple status routes registered successfully")
