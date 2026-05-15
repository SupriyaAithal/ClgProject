"""
API Routes for Scientist Interface

Handles all API endpoints for the scientist workflow:
- Document upload and processing
- PubMed search and preview
- Workflow creation and management
- Status tracking and results
"""

import os
import sys
import json
import logging
import threading
from typing import List, Dict, Any, Optional
from pathlib import Path
import tempfile
import uuid
from datetime import datetime

# Add app/ directory to path to access modules
_current_dir = Path(__file__).parent
_project_root = _current_dir.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
if str(_project_root / 'app') not in sys.path:
    sys.path.insert(0, str(_project_root / 'app'))

from flask import Blueprint, request, jsonify, current_app
from werkzeug.utils import secure_filename
from werkzeug.datastructures import FileStorage

try:
    # Try app/ structure first
    from app.application.services.scientist_workflow import (
        ScientistWorkflowManager, WorkflowStage, WorkflowStatus, WorkflowResult
    )
    from app.infrastructure.parsing.unified_processor import UnifiedDocumentProcessor
except ImportError:
    # Fallback to root-level modules
    try:
        from workflows.scientist_workflow import (
            ScientistWorkflowManager, WorkflowStage, WorkflowStatus, WorkflowResult
        )
        from core.unified_processor import UnifiedDocumentProcessor
    except ImportError:
        # Last fallback - try AutoRAG prefix
        from AutoRAG.workflows.scientist_workflow import (
            ScientistWorkflowManager, WorkflowStage, WorkflowStatus, WorkflowResult
        )
        from AutoRAG.core.unified_processor import UnifiedDocumentProcessor

logger = logging.getLogger(__name__)

# Create Blueprint
scientist_bp = Blueprint('scientist', __name__, url_prefix='/api/scientist')

# Permanent upload directory for workflow documents
UPLOAD_DIR = Path('./simple_uploads')

# Global workflow manager instance
workflow_manager = None


def get_workflow_manager() -> ScientistWorkflowManager:
    """Get or create workflow manager instance"""
    global workflow_manager
    if workflow_manager is None:
        # Use configuration from app if available
        base_output_dir = getattr(current_app, 'config', {}).get('WORKFLOW_OUTPUT_DIR', './workflow_results')
        chroma_db_path = getattr(current_app, 'config', {}).get('CHROMA_DB_PATH', './simple_vector_db')

        workflow_manager = ScientistWorkflowManager(
            base_output_dir=base_output_dir,
            chroma_db_path=chroma_db_path
        )

    return workflow_manager


def allowed_file(filename: str) -> bool:
    """Check if file extension is allowed"""
    allowed_extensions = {'pdf', 'docx', 'doc', 'txt'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions


def detect_language_from_file(file_path: str) -> str:
    """
    Detect language from a file by extracting text and using GPT-4o-mini.
    
    Args:
        file_path: Path to the file
        
    Returns:
        'en' or 'de'
    """
    try:
        # Import necessary modules
        from langchain_openai import ChatOpenAI
        try:
            from evaluation.prompts import LANGUAGE_DETECTION_PROMPT
        except ImportError:
            try:
                from app.application.use_cases.evaluation.prompts import LANGUAGE_DETECTION_PROMPT
            except ImportError:
                # Create a simple prompt if not available
                from langchain_core.prompts import ChatPromptTemplate
                LANGUAGE_DETECTION_PROMPT = ChatPromptTemplate.from_messages([
                    ("system", "You are a language detection expert. Analyze the text and determine if it's English (en) or German (de)."),
                    ("human", "Text sample: {text_sample}\n\nRespond with JSON: {{\"language\": \"en\" or \"de\"}}")
                ])
        
        # Extract text from file
        text_sample = ""
        file_ext = Path(file_path).suffix.lower()
        
        if file_ext == '.pdf':
            # Extract text from PDF
            import PyPDF2
            with open(file_path, 'rb') as pdf_file:
                pdf_reader = PyPDF2.PdfReader(pdf_file)
                # Get text from first few pages
                for page_num in range(min(3, len(pdf_reader.pages))):
                    page_text = pdf_reader.pages[page_num].extract_text()
                    text_sample += page_text
                    if len(text_sample) >= 200:
                        break
        elif file_ext in ['.txt', '.docx', '.doc']:
            # For text files, read directly
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                text_sample = f.read(500)
        
        # Clean and get first 100-200 characters
        text_sample = text_sample.strip()[:200]
        
        if not text_sample or len(text_sample) < 20:
            logger.warning("Could not extract enough text from file, defaulting to English")
            return 'en'
        
        # Use GPT-4o-mini to detect language
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        messages = LANGUAGE_DETECTION_PROMPT.format_messages(text_sample=text_sample)
        response = llm.invoke(messages)
        
        # Parse JSON response
        result = json.loads(response.content)
        detected_language = result.get('language', 'en')
        
        return detected_language
        
    except Exception as e:
        logger.error(f"Error detecting language from file: {e}")
        return 'en'  # Default to English on error




@scientist_bp.route('/upload-temp', methods=['POST'])
def upload_temp_for_analysis():
    """
    Temporarily upload files for auto-suggest analysis only.
    Returns file paths that can be used for domain analysis.
    
    Expects:
    - files: List of uploaded files
    """
    try:
        logger.info("Received temporary upload request for auto-suggest")
        
        if 'files' not in request.files:
            return jsonify({'error': 'No files provided'}), 400
        
        files = request.files.getlist('files')
        if not files or all(f.filename == '' for f in files):
            return jsonify({'error': 'No files selected'}), 400
        
        # Create temporary directory for uploaded files
        temp_dir = Path(tempfile.mkdtemp(prefix='autosuggest_'))
        file_paths = []
        
        # Save uploaded files temporarily
        for file in files:
            if file.filename and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                file_path = temp_dir / filename
                
                file.save(str(file_path))
                file_paths.append(str(file_path))
                
                logger.info(f"Saved temp file for analysis: {filename}")
        
        if not file_paths:
            return jsonify({'error': 'No valid files uploaded'}), 400
        
        return jsonify({
            'file_paths': file_paths,
            'temp_dir': str(temp_dir),
            'count': len(file_paths)
        })
        
    except Exception as e:
        logger.error(f"Temp upload error: {e}")
        return jsonify({'error': str(e)}), 500


@scientist_bp.route('/detect-language', methods=['POST'])
def detect_language():
    """
    Detect document language from text sample using GPT-4o-mini.
    
    Expects:
    - text_sample: First 100 characters from document
    
    Returns:
    - language: 'en' or 'de'
    """
    try:
        data = request.get_json()
        
        if not data or 'text_sample' not in data:
            return jsonify({'error': 'No text sample provided'}), 400
        
        text_sample = data['text_sample'].strip()
        
        if not text_sample:
            return jsonify({'error': 'Text sample is empty'}), 400
        
        # Import necessary modules
        from langchain_openai import ChatOpenAI
        try:
            from evaluation.prompts import LANGUAGE_DETECTION_PROMPT
        except ImportError:
            try:
                from app.application.use_cases.evaluation.prompts import LANGUAGE_DETECTION_PROMPT
            except ImportError:
                # Create a simple prompt if not available
                from langchain_core.prompts import ChatPromptTemplate
                LANGUAGE_DETECTION_PROMPT = ChatPromptTemplate.from_messages([
                    ("system", "You are a language detection expert. Analyze the text and determine if it's English (en) or German (de)."),
                    ("human", "Text sample: {text_sample}\n\nRespond with JSON: {{\"language\": \"en\" or \"de\"}}")
                ])
        
        # Initialize GPT-4o-mini
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        
        # Create prompt and get response
        messages = LANGUAGE_DETECTION_PROMPT.format_messages(text_sample=text_sample)
        response = llm.invoke(messages)
        
        # Parse JSON response
        result = json.loads(response.content)
        detected_language = result.get('language', 'en')
        
        logger.info(f"Detected language: {detected_language}")
        
        return jsonify({
            'language': detected_language,
            'success': True
        })
        
    except Exception as e:
        logger.error(f"Language detection error: {e}")
        return jsonify({
            'error': str(e),
            'language': 'en',  # Fallback to English
            'success': False
        }), 500


@scientist_bp.route('/check-duplicates', methods=['POST'])
def check_duplicates():
    """
    Check if uploaded documents already exist in the vector database.

    This endpoint analyzes documents before workflow creation to identify:
    - Documents that can be fully reused (all requested combinations exist)
    - Documents that can be partially reused (some chunks/embeddings exist)
    - Documents that are completely new (no existing data)

    Expects:
    - files: List of uploaded files to check
    - chunking_methods: JSON string of selected chunking methods
    - embedding_models: JSON string of selected embedding models

    Returns:
    - Analysis of each document with reuse recommendations
    - Summary statistics
    - has_reusable_data: boolean indicating if any reuse is possible
    """
    try:
        logger.info("Checking for duplicate documents")

        # Validate request
        if 'files' not in request.files:
            return jsonify({'error': 'No files provided'}), 400

        files = request.files.getlist('files')
        if not files or all(f.filename == '' for f in files):
            return jsonify({'error': 'No files selected'}), 400

        # Get parameters
        chunking_methods = request.form.get('chunking_methods', '[]')
        embedding_models = request.form.get('embedding_models', '[]')

        try:
            chunking_methods = json.loads(chunking_methods)
            embedding_models = json.loads(embedding_models)
        except json.JSONDecodeError as e:
            return jsonify({'error': f'Invalid JSON parameters: {str(e)}'}), 400

        if not chunking_methods:
            return jsonify({'error': 'At least one chunking method must be selected'}), 400

        if not embedding_models:
            return jsonify({'error': 'At least one embedding model must be selected'}), 400

        # Save files temporarily for analysis
        import tempfile
        temp_dir = tempfile.mkdtemp()
        temp_file_paths = []

        try:
            for file in files:
                if file.filename and allowed_file(file.filename):
                    filename = secure_filename(file.filename)
                    if filename:
                        temp_path = os.path.join(temp_dir, filename)
                        file.save(temp_path)
                        temp_file_paths.append(temp_path)

            if not temp_file_paths:
                return jsonify({'error': 'No valid files to analyze'}), 400

            # Initialize vector database manager and analyze
            from vector_db_manager import VectorDatabaseManager

            chroma_db_path = getattr(current_app, 'config', {}).get('CHROMA_DB_PATH', './simple_vector_db')
            vector_db = VectorDatabaseManager(db_path=chroma_db_path)

            analysis = vector_db.analyze_documents_for_reuse(
                file_paths=temp_file_paths,
                requested_chunking_methods=chunking_methods,
                requested_embedding_models=embedding_models
            )

            logger.info(f"Duplicate analysis complete: {analysis['summary']}")

            return jsonify({
                'success': True,
                'analysis': analysis,
                'has_reusable_data': analysis['has_reusable_data'],
                'summary': analysis['summary']
            })

        finally:
            # Clean up temp files
            import shutil
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)

    except Exception as e:
        logger.error(f"Duplicate check error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@scientist_bp.route('/upload', methods=['POST'])
def upload_documents():
    """
    Handle document upload and workflow creation

    Expects:
    - files: List of uploaded files
    - selected_pubmed_docs: JSON string of selected PubMed documents (optional)
    - chunking_methods: JSON string of selected chunking methods
    - embedding_models: JSON string of selected embedding models
    - reuse_decision: JSON string specifying how to handle duplicates (optional)
      - 'reuse_all': Reuse all existing data where possible
      - 'reprocess_all': Ignore existing data and process everything fresh
      - Custom: Per-document decisions
    """
    try:
        logger.info("Received scientist upload request")

        # Validate request
        if 'files' not in request.files:
            return jsonify({'error': 'No files provided'}), 400

        files = request.files.getlist('files')
        if not files or all(f.filename == '' for f in files):
            return jsonify({'error': 'No files selected'}), 400

        # Get other parameters
        selected_pubmed_docs = request.form.get('selected_pubmed_docs', '[]')
        chunking_methods = request.form.get('chunking_methods', '[]')
        embedding_models = request.form.get('embedding_models', '[]')
        language = request.form.get('language', '')
        reuse_decision = request.form.get('reuse_decision', 'reprocess_all')  # Default: process fresh

        # Parse JSON parameters
        try:
            selected_pubmed_docs = json.loads(selected_pubmed_docs)
            chunking_methods = json.loads(chunking_methods)
            embedding_models = json.loads(embedding_models)
            # reuse_decision can be a string ('reuse_all', 'reprocess_all') or JSON object for custom decisions
            if reuse_decision.startswith('{') or reuse_decision.startswith('['):
                reuse_decision = json.loads(reuse_decision)
        except json.JSONDecodeError as e:
            return jsonify({'error': f'Invalid JSON parameters: {str(e)}'}), 400

        logger.info(f"Reuse decision: {reuse_decision}")

        # Validate parameters
        if not chunking_methods:
            return jsonify({'error': 'At least one chunking method must be selected'}), 400

        if not embedding_models:
            return jsonify({'error': 'At least one embedding model must be selected'}), 400
            
        # Create permanent directory for uploaded files
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        uploaded_file_info = []

        # Save uploaded files using original filenames (add numeric suffix if needed)
        for file in files:
            if file.filename and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                if not filename:
                    logger.warning("Skipping file with empty secure filename")
                    continue
                file_path = UPLOAD_DIR / filename
                if file_path.exists():
                    base_name = Path(filename)
                    counter = 1
                    while True:
                        candidate = UPLOAD_DIR / f"{base_name.stem}_{counter}{base_name.suffix}"
                        if not candidate.exists():
                            file_path = candidate
                            break
                        counter += 1

                file.save(str(file_path))
                
                uploaded_file_info.append({
                    'filename': filename,
                    'filepath': str(file_path),
                    'original_name': file.filename,
                    'language': None  # Will be set after detection
                })

                logger.info(f"Saved uploaded file: {filename}")

        if not uploaded_file_info:
            return jsonify({'error': 'No valid files uploaded'}), 400

        # Detect language from first uploaded file if not provided
        if not language or language not in ['de', 'en']:
            logger.info("Language not provided, detecting from uploaded files...")
            try:
                detected_lang = detect_language_from_file(uploaded_file_info[0]['filepath'])
                language = detected_lang
                logger.info(f"Detected language: {language}")
            except Exception as e:
                logger.warning(f"Language detection failed: {e}, defaulting to 'en'")
                language = 'en'
        
        # Update all uploaded files with detected language
        for file_info in uploaded_file_info:
            file_info['language'] = language
        
        # Use detected/selected language for workflow
        workflow_language = language
        logger.info(f"Workflow language set to: {workflow_language}")

        # Create workflow with reuse decision
        wf_manager = get_workflow_manager()
        workflow_id = wf_manager.create_workflow(
            uploaded_files=uploaded_file_info,
            selected_pubmed_docs=selected_pubmed_docs,
            chunking_methods=chunking_methods,
            embedding_models=embedding_models,
            language=language,
            reuse_decision=reuse_decision
        )

        logger.info(f"Created workflow {workflow_id} with reuse_decision={reuse_decision}")

        return jsonify({
            'workflow_id': workflow_id,
            'message': 'Workflow created successfully',
            'uploaded_files': len(uploaded_file_info),
            'pubmed_docs': len(selected_pubmed_docs),
            'chunking_methods': chunking_methods,
            'embedding_models': embedding_models,
            'workflow_language': workflow_language,
            'reuse_decision': reuse_decision
        })

    except Exception as e:
        logger.error(f"Upload error: {e}")
        return jsonify({'error': str(e)}), 500


@scientist_bp.route('/repair-registry', methods=['POST'])
def repair_registry():
    """
    Repair inconsistencies in the vector database registry.

    This endpoint fixes the bug where only the first chunking method was recorded
    in global_collections, even when documents were processed with multiple methods.

    It syncs the chunking_methods from the 'documents' section (which has complete info)
    to the 'global_collections' section.

    Returns:
        JSON with repair results including counts of updated entries
    """
    try:
        logger.info("Starting registry repair via API")

        from vector_db_manager import VectorDatabaseManager

        chroma_db_path = getattr(current_app, 'config', {}).get('CHROMA_DB_PATH', './simple_vector_db')
        vector_db = VectorDatabaseManager(db_path=chroma_db_path)

        result = vector_db.repair_registry_chunking_methods()

        logger.info(f"Registry repair completed: {result}")

        return jsonify({
            'success': True,
            'result': result
        })

    except Exception as e:
        logger.error(f"Registry repair error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@scientist_bp.route('/pubmed/preview', methods=['POST'])
def preview_pubmed():
    """
    Search PubMed and return document previews

    Expects JSON:
    - query: Search query string
    - count: Number of documents to return (default: 10)
    - search_field: Search field (default: "Title/Abstract")
    - date_range: Date range filter (optional)
    """
    try:
        data = request.get_json()

        if not data or 'query' not in data:
            return jsonify({'error': 'Search query is required'}), 400

        query = data['query'].strip()
        if not query:
            return jsonify({'error': 'Search query cannot be empty'}), 400

        count = data.get('count', 10)
        search_field = data.get('search_field', 'Title/Abstract')
        date_range = data.get('date_range', '').strip() or None

        logger.info(f"PubMed search: {query}, count: {count}, field: {search_field}")

        # Create document processor for PubMed search
        doc_processor = UnifiedDocumentProcessor()

        # Search PubMed
        results = doc_processor.search_pubmed(
            query=query,
            count=count,
            search_field=search_field,
            date_range=date_range
        )

        logger.info(f"Found {len(results)} PubMed documents")

        response_data = {
            'results': results,
            'query': query,
            'count': len(results),
            'search_field': search_field
        }
        
        return jsonify(response_data)

    except Exception as e:
        logger.error(f"PubMed search error: {e}")
        return jsonify({'error': str(e)}), 500


@scientist_bp.route('/pubmed/auto-suggest', methods=['POST'])
def auto_suggest_pubmed():
    """
    Automatically generate PubMed query suggestions from uploaded documents.
    
    Uses UNBIASED domain analysis - NO hardcoded defaults.
    Fails explicitly if confidence is too low.
    
    Expects JSON:
    - file_paths: List of file paths to analyze
    
    Returns:
    - suggestions: List of query suggestions with confidence scores
    OR
    - error: Detailed error message if analysis failed
    """
    try:
        data = request.get_json()
        
        if not data or 'file_paths' not in data:
            return jsonify({'error': 'No file paths provided'}), 400
        
        file_paths = data['file_paths']
        
        if not file_paths or not isinstance(file_paths, list):
            return jsonify({'error': 'file_paths must be a non-empty list'}), 400
        
        # Validate that files exist
        valid_paths = []
        for path in file_paths:
            if Path(path).exists():
                valid_paths.append(path)
            else:
                logger.warning(f"File not found: {path}")
        
        if not valid_paths:
            return jsonify({
                'success': False,
                'error': 'None of the provided files exist or are accessible'
            }), 400
        
        logger.info(f"Auto-suggest analyzing {len(valid_paths)} documents...")
        
        # Import domain analyzer
        try:
            from core.domain_analyzer import analyze_uploaded_documents
        except ImportError:
            try:
                from AutoRAG.core.domain_analyzer import analyze_uploaded_documents
            except ImportError:
                from app.infrastructure.parsing.domain_analyzer import analyze_uploaded_documents
        
        # Analyze documents (NO defaults or fallbacks)
        result = analyze_uploaded_documents(valid_paths)
        
        if result['success']:
            logger.info(f"Auto-suggest generated {result['num_suggestions']} suggestions")
            return jsonify(result), 200
        else:
            # Analysis failed - return explicit error
            logger.warning(f"Auto-suggest failed: {result['error']}")
            return jsonify(result), 422  # Unprocessable Entity
        
    except Exception as e:
        logger.error(f"Auto-suggest error: {e}", exc_info=True)
        return jsonify({
            'success': False,
            'error': f'Unexpected error during analysis: {str(e)}'
        }), 500


@scientist_bp.route('/pubmed/refine-query', methods=['POST'])
def refine_query():
    """
    Refine PubMed query based on user feedback on retrieved articles.
    
    Expects JSON:
    - original_query: str - The original search query
    - positive_pmids: List[str] - PMIDs of articles user liked (thumbs up)
    - negative_pmids: List[str] - PMIDs of articles user disliked (thumbs down)
    - retrieved_articles: List[Dict] - Full article data from search results
    
    Returns:
    - refined_query: str - The improved query
    - explanation: str - What changed and why
    - confidence: float - Confidence in the refinement
    OR
    - error: str - Error message if refinement failed
    """
    try:
        data = request.get_json()
        
        # Validate input
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        original_query = data.get('original_query', '')
        positive_pmids = data.get('positive_pmids', [])
        negative_pmids = data.get('negative_pmids', [])
        retrieved_articles = data.get('retrieved_articles', [])
        
        if not original_query:
            return jsonify({'error': 'original_query is required'}), 400
        
        if not positive_pmids and not negative_pmids:
            return jsonify({'error': 'At least one article must be rated (positive or negative)'}), 400
        
        if not retrieved_articles:
            return jsonify({'error': 'retrieved_articles data is required'}), 400
        
        logger.info(f"Refining query with {len(positive_pmids)} positive and {len(negative_pmids)} negative ratings")
        
        # Import query refiner
        try:
            from core.query_refiner import refine_query_from_feedback
        except ImportError:
            try:
                from AutoRAG.core.query_refiner import refine_query_from_feedback
            except ImportError:
                # If not available, return error
                return jsonify({
                    'success': False,
                    'error': 'Query refiner not available'
                }), 500
        
        # Refine the query
        result = refine_query_from_feedback(
            original_query=original_query,
            positive_pmids=positive_pmids,
            negative_pmids=negative_pmids,
            all_articles=retrieved_articles
        )
        
        if result['success']:
            logger.info(f"Query refinement successful: {result['refined_query']}")
            return jsonify(result), 200
        else:
            logger.warning(f"Query refinement failed: {result.get('error')}")
            return jsonify(result), 400
        
    except Exception as e:
        logger.error(f"Query refinement error: {e}", exc_info=True)
        return jsonify({
            'success': False,
            'error': f'Unexpected error: {str(e)}'
        }), 500


@scientist_bp.route('/workflow/<workflow_id>/status', methods=['GET'])
def get_workflow_status(workflow_id: str):
    """Get workflow status and progress"""
    try:
        wf_manager = get_workflow_manager()
        workflow = wf_manager.get_workflow_status(workflow_id)

        if not workflow:
            # Try to load from disk
            workflow = wf_manager.load_workflow_result(workflow_id)

        if not workflow:
            return jsonify({'error': 'Workflow not found'}), 404

        # Convert to dictionary for JSON response
        workflow_dict = {
            'workflow_id': workflow.workflow_id,
            'status': workflow.status.value,
            'stage': workflow.stage.value,
            'progress': {
                'stage': workflow.progress.stage.value,
                'progress_percent': workflow.progress.progress_percent,
                'current_step': workflow.progress.current_step,
                'total_steps': workflow.progress.total_steps,
                'completed_steps': workflow.progress.completed_steps,
                'message': workflow.progress.message,
                'updated_at': workflow.progress.updated_at
            },
            'uploaded_files': workflow.uploaded_files,
            'selected_pubmed_docs': len(workflow.selected_pubmed_docs),
            'chunking_methods': workflow.chunking_methods,
            'embedding_models': workflow.embedding_models,
            'processed_documents': len(workflow.processed_documents),
            'chunks_by_method': workflow.chunks_by_method,
            'embeddings_by_model': workflow.embeddings_by_model,
            'chroma_collections': workflow.chroma_collections,
            'started_at': workflow.started_at,
            'completed_at': workflow.completed_at,
            'duration_seconds': workflow.duration_seconds,
            'error_message': workflow.error_message
        }

        return jsonify(workflow_dict)

    except Exception as e:
        logger.error(f"Error getting workflow status: {e}")
        return jsonify({'error': str(e)}), 500


@scientist_bp.route('/workflows', methods=['GET'])
def list_workflows():
    """List all workflows"""
    try:
        wf_manager = get_workflow_manager()
        workflows = wf_manager.list_workflows()

        # Convert to list of dictionaries
        workflows_list = []
        for workflow in workflows:
            workflows_list.append({
                'workflow_id': workflow.workflow_id,
                'status': workflow.status.value,
                'stage': workflow.stage.value,
                'uploaded_files': len(workflow.uploaded_files),
                'pubmed_docs': len(workflow.selected_pubmed_docs),
                'chunking_methods': workflow.chunking_methods,
                'embedding_models': workflow.embedding_models,
                'started_at': workflow.started_at,
                'completed_at': workflow.completed_at,
                'duration_seconds': workflow.duration_seconds,
                'progress_percent': workflow.progress.progress_percent,
                'current_step': workflow.progress.current_step
            })

        return jsonify({
            'workflows': workflows_list,
            'total': len(workflows_list)
        })

    except Exception as e:
        logger.error(f"Error listing workflows: {e}")
        return jsonify({'error': str(e)}), 500


@scientist_bp.route('/workflow/<workflow_id>/results', methods=['GET'])
def get_workflow_results(workflow_id: str):
    """Get detailed workflow results"""
    try:
        wf_manager = get_workflow_manager()
        workflow = wf_manager.get_workflow_status(workflow_id)

        if not workflow:
            workflow = wf_manager.load_workflow_result(workflow_id)

        if not workflow:
            return jsonify({'error': 'Workflow not found'}), 404

        # Return detailed results
        results = {
            'workflow_id': workflow.workflow_id,
            'status': workflow.status.value,
            'stage': workflow.stage.value,

            # Input configuration
            'configuration': {
                'uploaded_files': workflow.uploaded_files,
                'pubmed_docs': len(workflow.selected_pubmed_docs),
                'chunking_methods': workflow.chunking_methods,
                'embedding_models': workflow.embedding_models
            },

            # Processing results
            'results': {
                'processed_documents': workflow.processed_documents,
                'chunks_by_method': workflow.chunks_by_method,
                'embeddings_by_model': workflow.embeddings_by_model,
                'chroma_collections': workflow.chroma_collections,
                'total_chunks': sum(workflow.chunks_by_method.values()),
                'total_embeddings': sum(workflow.embeddings_by_model.values())
            },

            # Files
            'files': {
                'chunk_files': workflow.saved_chunk_files,
                'embedding_files': workflow.saved_embedding_files
            },

            # Timing
            'timing': {
                'started_at': workflow.started_at,
                'completed_at': workflow.completed_at,
                'duration_seconds': workflow.duration_seconds
            },

            # Error info
            'error_message': workflow.error_message
        }

        return jsonify(results)

    except Exception as e:
        logger.error(f"Error getting workflow results: {e}")
        return jsonify({'error': str(e)}), 500


@scientist_bp.route('/models/available', methods=['GET'])
def get_available_models():
    """Get information about available models"""
    try:
        from core.unified_chunking import UnifiedChunkingEngine
        from core.unified_embeddings import UnifiedEmbeddingEngine
    except ImportError:
        try:
            from AutoRAG.core.unified_chunking import UnifiedChunkingEngine
            from AutoRAG.core.unified_embeddings import UnifiedEmbeddingEngine
        except ImportError:
            from app.infrastructure.parsing.unified_chunking import UnifiedChunkingEngine
            from app.infrastructure.embeddings.unified_embeddings import UnifiedEmbeddingEngine

    try:
        chunking_methods = UnifiedChunkingEngine.METHODS
        embedding_models = UnifiedEmbeddingEngine.MODELS

        return jsonify({
            'chunking_methods': chunking_methods,
            'embedding_models': embedding_models
        })

    except Exception as e:
        logger.error(f"Error getting available models: {e}")
        return jsonify({'error': str(e)}), 500


@scientist_bp.route('/workflow/<workflow_id>/status-page', methods=['GET'])
def scientist_workflow_status_page(workflow_id: str):
    """Display scientist workflow status page - redirects to unified status page"""
    from flask import redirect, url_for
    logger.info(f"Scientist route redirecting to status page for workflow: {workflow_id}")
    # Redirect to unified workflow status page (not a blueprint route)
    return redirect(f'/status/{workflow_id}')


def _async_cleanup_marked_workflows():
    """Background task to clean up workflows marked for deletion."""
    try:
        from AutoRAG.vector_db_manager import VectorDatabaseManager
        vector_db = VectorDatabaseManager()

        # Find workflows marked for deletion
        marked = []
        for wf_id, metadata in vector_db.registry.get("workflow_metadata", {}).items():
            if metadata.get("status") == "pending_deletion":
                marked.append(wf_id)

        if not marked:
            logger.info("No workflows marked for deletion")
            return

        # Delete each workflow
        for wf_id in marked:
            try:
                result = vector_db.delete_workflow_complete(wf_id)
                if result["status"] == "success":
                    logger.info(f"Auto-deleted workflow {wf_id}")
                elif result["status"] == "aborted":
                    logger.info(f"Skipped deleting workflow {wf_id}: {result['reason']}")
                else:
                    logger.error(f"Failed to delete workflow {wf_id}: {result}")
            except Exception as e:
                logger.error(f"Error deleting workflow {wf_id}: {e}")

    except Exception as e:
        logger.error(f"Error in async workflow cleanup: {e}")


@scientist_bp.route('/workflow/<workflow_id>', methods=['DELETE'])
def delete_workflow(workflow_id: str):
    """Delete a workflow and all its associated data."""
    try:
        from AutoRAG.vector_db_manager import VectorDatabaseManager
        vector_db = VectorDatabaseManager()
        result = vector_db.delete_workflow_complete(workflow_id, force=True)

        if result["status"] == "success":
            return jsonify({"success": True, "message": "Workflow deleted successfully", "details": result["details"]}), 200
        elif result["status"] == "aborted":
            return jsonify({"success": False, "error": result.get("reason", "Workflow deletion aborted")}), 400
        else:
            return jsonify({"success": False, "error": "Failed to delete workflow", "details": result.get("details")}), 500

    except Exception as e:
        logger.error(f"Error deleting workflow {workflow_id}: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


@scientist_bp.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    try:
        # Check if workflow manager is working
        wf_manager = get_workflow_manager()
        workflows_count = len(wf_manager.list_workflows())

        return jsonify({
            'status': 'healthy',
            'active_workflows': workflows_count,
            'timestamp': str(datetime.now())
        })

    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return jsonify({
            'status': 'unhealthy',
            'error': str(e)
        }), 500


# Error handlers
@scientist_bp.errorhandler(400)
def bad_request(error):
    return jsonify({'error': 'Bad request'}), 400


@scientist_bp.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Not found'}), 404


@scientist_bp.errorhandler(500)
def internal_error(error):
    logger.error(f"Internal error: {error}")
    return jsonify({'error': 'Internal server error'}), 500