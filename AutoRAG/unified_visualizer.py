#!/usr/bin/env python3
"""
Unified 3D embedding visualizer that supports both workflow files and vector database sources.
"""

import numpy as np
import json
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go
import plotly.express as px
import logging
from typing import Dict, Any, Optional, List, Tuple, Union
from dataclasses import dataclass
from enum import Enum

from AutoRAG.utils.workflow_paths import (
    get_root,
    get_workflow_dirs,
    list_workflows,
)
from AutoRAG.vector_db_manager import VectorDatabaseManager
VECTOR_DB_AVAILABLE = True

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VisualizationMode(Enum):
    """Visualization data source modes."""
    WORKFLOW_FILES = "workflow_files"
    VECTOR_DATABASE = "vector_database"
    BOTH = "both"

@dataclass
class EmbeddingData:
    """Container for embedding data regardless of source."""
    embeddings: np.ndarray
    metadata: List[Dict[str, Any]]
    documents: List[str]
    chunk_ids: List[str]
    source_info: Dict[str, Any]  # Additional info about data source

class UnifiedEmbeddingVisualizer:
    """
    Unified 3D visualizer supporting both workflow files and vector database sources.
    """
    
    def __init__(self, 
                 workflow_results_dir: Optional[Union[str, Path]] = None,
                 vector_db_path: str = "./simple_vector_db",
                 output_dir: str = "unified_visualizations"):
        """
        Initialize unified visualizer.
        
        Args:
            workflow_results_dir: Optional override for workflow results root directory
            vector_db_path: Path to vector database
            output_dir: Output directory for visualizations
        """
        # Workflow file paths
        if workflow_results_dir:
            self.workflow_root = Path(workflow_results_dir)
        else:
            self.workflow_root = get_root(create=False)
        
        # Vector database setup
        self.vector_db_path = Path(vector_db_path)
        self.vector_db_manager = None
        if VECTOR_DB_AVAILABLE and self.vector_db_path.exists():
            try:
                self.vector_db_manager = VectorDatabaseManager(str(vector_db_path))
                logger.info("Vector database manager initialized")
            except Exception as e:
                logger.warning(f"Could not initialize vector database: {e}")
        
        # Output directory
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        logger.info(f"Unified visualizer initialized - Output: {self.output_dir}")
    
    def get_available_modes(self) -> List[VisualizationMode]:
        """Get available visualization modes based on data sources."""
        modes = []
        
        # Check workflow files
        if any(True for _ in self._iter_embedding_files()):
            modes.append(VisualizationMode.WORKFLOW_FILES)
        
        # Check vector database
        if self.vector_db_manager:
            try:
                status = self.vector_db_manager.get_global_collections_status()
                if status.get('collections'):
                    modes.append(VisualizationMode.VECTOR_DATABASE)
            except Exception as e:
                logger.warning(f"Error checking vector database: {e}")
        
        if len(modes) == 2:
            modes.append(VisualizationMode.BOTH)
        
        return modes

    def _iter_embedding_files(self):
        """Yield workflow embedding files available on disk."""
        root_dir = self.workflow_root
        for workflow_id in list_workflows(base_dir=root_dir):
            try:
                workflow_dirs = get_workflow_dirs(
                    workflow_id,
                    base_dir=root_dir,
                    create=False,
                )
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug(f"Skipping workflow {workflow_id}: {exc}")
                continue

            embeddings_dir = workflow_dirs["embeddings_dir"]
            if not embeddings_dir.exists():
                continue

            for npy_file in embeddings_dir.glob("*.npy"):
                yield workflow_id, npy_file, workflow_dirs
    
    def load_workflow_embeddings(self) -> Dict[str, EmbeddingData]:
        """Load embeddings from workflow .npy files."""
        logger.info("Loading embeddings from workflow files...")

        grouped_data: Dict[str, EmbeddingData] = {}
        found_embeddings = False

        for workflow_id, npy_file, workflow_dirs in self._iter_embedding_files():
            found_embeddings = True

            # Look for corresponding metadata file
            metadata_file = npy_file.with_suffix('.json').with_name(npy_file.stem + '_metadata.json')
            
            if not metadata_file.exists():
                logger.warning(f"No metadata file found for {npy_file}")
                continue
                
            try:
                # Load metadata
                with open(metadata_file, 'r') as f:
                    file_metadata = json.load(f)
                
                # Load embeddings
                embeddings = np.load(npy_file)
                
                # Extract grouping info
                model_name = file_metadata.get('model_name', 'unknown')
                chunking_method = file_metadata.get('chunking_method', 'unknown')
                
                group_key = f"{model_name}_{chunking_method}"
                
                # Load corresponding chunks
                chunks = self._load_chunks_for_workflow(
                    workflow_id,
                    chunking_method,
                    workflow_dirs=workflow_dirs,
                )
                
                # Create embedding data
                metadata_list = []
                documents = []
                chunk_ids = []
                
                for i in range(len(embeddings)):
                    chunk_content = chunks[i].get('content', f'Chunk {i}') if i < len(chunks) else f'Chunk {i}'
                    documents.append(chunk_content)
                    
                    metadata_list.append({
                        **file_metadata,
                        'chunk_index': i,
                        'workflow_id': workflow_id,
                        'document_name': self._extract_document_name(file_metadata, workflow_id),
                        'source': 'workflow_file'
                    })
                    
                    chunk_ids.append(f"{workflow_id}_chunk_{i}")
                
                # Add to grouped data
                if group_key not in grouped_data:
                    grouped_data[group_key] = EmbeddingData(
                        embeddings=embeddings,
                        metadata=metadata_list,
                        documents=documents,
                        chunk_ids=chunk_ids,
                        source_info={
                            'source_type': 'workflow_files',
                            'model_name': model_name,
                            'chunking_method': chunking_method,
                            'file_path': str(npy_file),
                            'workflow_id': workflow_id,
                        }
                    )
                else:
                    # Combine with existing data
                    existing = grouped_data[group_key]
                    grouped_data[group_key] = EmbeddingData(
                        embeddings=np.vstack([existing.embeddings, embeddings]),
                        metadata=existing.metadata + metadata_list,
                        documents=existing.documents + documents,
                        chunk_ids=existing.chunk_ids + chunk_ids,
                        source_info=existing.source_info
                    )
                
                logger.info(f"Added {len(embeddings)} embeddings from {npy_file.name}")
                
            except Exception as e:
                logger.error(f"Error loading {npy_file}: {e}")
        
        if not found_embeddings:
            logger.warning(f"No embedding files found under workflow root: {self.workflow_root}")

        return grouped_data
    
    def load_vector_db_embeddings(self) -> Dict[str, EmbeddingData]:
        """Load embeddings from vector database collections."""
        logger.info("Loading embeddings from vector database...")
        
        if not self.vector_db_manager:
            logger.warning("Vector database manager not available")
            return {}
        
        # Per-(model, chunk_type) collection mapping
        from .vector_db_manager import VectorDatabaseManager

        grouped_data = {}

        try:
            for (model_name, chunk_type), collection_name in VectorDatabaseManager.GLOBAL_COLLECTIONS.items():
                try:
                    collection = self.vector_db_manager.client.get_collection(collection_name)
                    results = collection.get(include=['embeddings', 'metadatas', 'documents'])

                    embeddings_data = results.get('embeddings')
                    if embeddings_data is None or (hasattr(embeddings_data, '__len__') and len(embeddings_data) == 0):
                        logger.warning(f"No embeddings found in collection {collection_name}")
                        continue

                    embeddings = results['embeddings']
                    metadata = results['metadatas']
                    documents = results.get('documents', [])

                    # Generate chunk IDs
                    chunk_ids = []
                    for i, meta in enumerate(metadata):
                        doc_id = meta.get('document_id', 'unknown')
                        chunk_index = meta.get('chunk_index', i)
                        chunk_ids.append(f"{doc_id}_chunk_{chunk_index}")

                    # Add source information to metadata
                    for meta in metadata:
                        meta['source'] = 'vector_database'
                        meta['collection_name'] = collection_name
                        meta['chunk_type'] = chunk_type

                    # Group by model: merge embeddings from all chunk types for the same model
                    key = model_name
                    if key in grouped_data:
                        existing = grouped_data[key]
                        grouped_data[key] = EmbeddingData(
                            embeddings=np.concatenate([existing.embeddings, np.array(embeddings)]),
                            metadata=existing.metadata + metadata,
                            documents=existing.documents + documents,
                            chunk_ids=existing.chunk_ids + chunk_ids,
                            source_info={
                                'source_type': 'vector_database',
                                'model_name': model_name,
                                'collection_names': existing.source_info.get('collection_names', [existing.source_info.get('collection_name', '')]) + [collection_name]
                            }
                        )
                    else:
                        grouped_data[key] = EmbeddingData(
                            embeddings=np.array(embeddings),
                            metadata=metadata,
                            documents=documents,
                            chunk_ids=chunk_ids,
                            source_info={
                                'source_type': 'vector_database',
                                'model_name': model_name,
                                'collection_name': collection_name
                            }
                        )

                    logger.info(f"Loaded {len(embeddings)} embeddings from {collection_name} ({chunk_type})")

                except Exception as e:
                    logger.error(f"Error loading collection {collection_name}: {e}")

        except Exception as e:
            logger.error(f"Error accessing vector database: {e}")

        return grouped_data
    
    def create_unified_visualization(self, 
                                   embedding_data: EmbeddingData, 
                                   key: str, 
                                   mode: VisualizationMode) -> Optional[str]:
        """Create a unified 3D visualization supporting both data sources."""
        try:
            embeddings = embedding_data.embeddings
            metadata = embedding_data.metadata
            documents = embedding_data.documents
            source_info = embedding_data.source_info
            
            if len(embeddings) < 3:
                logger.warning(f"Not enough samples ({len(embeddings)}) for 3D visualization")
                return None
            
            logger.info(f"Creating unified 3D visualization for {key} ({len(embeddings)} embeddings)")
            
            # Apply PCA with scaling
            scaler = StandardScaler()
            embeddings_scaled = scaler.fit_transform(embeddings)
            
            n_components = min(3, embeddings_scaled.shape[1], len(embeddings_scaled))
            pca = PCA(n_components=n_components)
            pca_result = pca.fit_transform(embeddings_scaled)
            
            explained_var = pca.explained_variance_ratio_ * 100
            
            # Group data for visualization
            if source_info['source_type'] == 'workflow_files':
                # Group by document for workflow files
                doc_groups = self._group_by_document(pca_result, metadata, documents)
                title_suffix = f"Workflow Analysis • {source_info.get('chunking_method', 'unknown').title()} Chunking"
            else:
                # Group by document for vector database
                doc_groups = self._group_by_document(pca_result, metadata, documents)
                title_suffix = f"Global Collection Analysis"
            
            # Create figure
            fig = go.Figure()
            colors = self._generate_beautiful_colors(len(doc_groups))
            
            for i, (doc_name, group_data) in enumerate(doc_groups.items()):
                hover_texts = [
                    self._create_hover_text(doc_name, doc, meta, source_info['source_type'])
                    for doc, meta in zip(group_data['documents'], group_data['metadata'])
                ]
                
                fig.add_trace(go.Scatter3d(
                    x=group_data['x'],
                    y=group_data['y'],
                    z=group_data['z'],
                    mode='markers',
                    name=doc_name,
                    marker=dict(
                        size=7,
                        color=colors[i],
                        opacity=0.85,
                        line=dict(color='white', width=1.5),
                        symbol='circle'
                    ),
                    text=hover_texts,
                    hovertemplate='%{text}<extra></extra>',
                    showlegend=True
                ))
            
            # Clean model name for display
            model_display = self._get_display_model_name(source_info['model_name'])
            
            # Update layout
            fig.update_layout(
                title=dict(
                    text=f"<b>{model_display}</b><br>" +
                         f"<span style='font-size:14px; color:#666;'>{title_suffix} • " +
                         f"{len(embeddings):,} embeddings • {sum(explained_var):.1f}% variance captured</span>",
                    x=0.5,
                    font=dict(size=20, family='Inter, system-ui, sans-serif'),
                    xanchor='center'
                ),
                scene=dict(
                    xaxis=dict(
                        title=f"<b>PC1</b> ({explained_var[0]:.1f}%)",
                        showticklabels=True,
                        tickfont=dict(size=10),
                        showgrid=True,
                        gridcolor='rgba(200,200,200,0.3)',
                        showline=True,
                        linecolor='rgba(100,100,100,0.8)',
                        zeroline=True,
                        zerolinecolor='rgba(150,150,150,0.5)'
                    ),
                    yaxis=dict(
                        title=f"<b>PC2</b> ({explained_var[1]:.1f}%)" if len(explained_var) > 1 else "<b>PC2</b> (0%)",
                        showticklabels=True,
                        tickfont=dict(size=10),
                        showgrid=True,
                        gridcolor='rgba(200,200,200,0.3)',
                        showline=True,
                        linecolor='rgba(100,100,100,0.8)',
                        zeroline=True,
                        zerolinecolor='rgba(150,150,150,0.5)'
                    ),
                    zaxis=dict(
                        title=f"<b>PC3</b> ({explained_var[2]:.1f}%)" if len(explained_var) > 2 else "<b>PC3</b> (0%)",
                        showticklabels=True,
                        tickfont=dict(size=10),
                        showgrid=True,
                        gridcolor='rgba(200,200,200,0.3)',
                        showline=True,
                        linecolor='rgba(100,100,100,0.8)',
                        zeroline=True,
                        zerolinecolor='rgba(150,150,150,0.5)'
                    ),
                    camera=dict(
                        up=dict(x=0, y=0, z=1),
                        center=dict(x=0, y=0, z=0),
                        eye=dict(x=1.6, y=1.6, z=1.6)
                    ),
                    bgcolor='rgba(255,255,255,1)',
                    aspectmode='cube'
                ),
                margin=dict(l=0, r=0, b=0, t=100),
                paper_bgcolor='white',
                plot_bgcolor='white',
                font=dict(family='Inter, system-ui, sans-serif', size=12),
                legend=dict(
                    yanchor="top", y=0.98, xanchor="left", x=0.02,
                    bgcolor="rgba(255,255,255,0.95)",
                    bordercolor="rgba(200,200,200,0.5)",
                    borderwidth=1
                )
            )
            
            # Save visualization
            safe_key = key.replace('/', '_').replace(' ', '_')
            output_file = self.output_dir / f"{safe_key}_unified_3d.html"
            
            fig.write_html(
                str(output_file),
                include_plotlyjs='cdn',
                config={
                    'displayModeBar': True,
                    'displaylogo': False,
                    'toImageButtonOptions': {
                        'format': 'png',
                        'filename': f'{safe_key}_unified_3d',
                        'height': 1080, 'width': 1920, 'scale': 2
                    }
                }
            )
            
            logger.info(f"Saved unified visualization to {output_file}")
            return str(output_file)
            
        except Exception as e:
            logger.error(f"Error creating unified visualization for {key}: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def generate_all_visualizations(self, mode: VisualizationMode = None) -> Tuple[Dict[str, str], str]:
        """Generate all available visualizations based on specified mode."""
        logger.info("🎯 Generating unified 3D visualizations...")
        
        # Determine mode if not specified
        if mode is None:
            available_modes = self.get_available_modes()
            if VisualizationMode.BOTH in available_modes:
                mode = VisualizationMode.BOTH
            elif available_modes:
                mode = available_modes[0]
            else:
                logger.error("No data sources available")
                return {}, ""
        
        results = {}
        
        # Load data based on mode
        if mode in [VisualizationMode.WORKFLOW_FILES, VisualizationMode.BOTH]:
            workflow_data = self.load_workflow_embeddings()
            for key, data in workflow_data.items():
                viz_file = self.create_unified_visualization(data, f"workflow_{key}", mode)
                if viz_file:
                    results[f"workflow_{key}"] = viz_file
        
        if mode in [VisualizationMode.VECTOR_DATABASE, VisualizationMode.BOTH]:
            vector_data = self.load_vector_db_embeddings()
            for key, data in vector_data.items():
                viz_file = self.create_unified_visualization(data, f"collection_{key}", mode)
                if viz_file:
                    results[f"collection_{key}"] = viz_file
        
        # Generate index page
        index_path = self.generate_index_page(results, mode)
        
        logger.info(f"✅ Generated {len(results)} unified visualizations")
        return results, index_path
    
    def generate_index_page(self, visualization_files: Dict[str, str], mode: VisualizationMode) -> str:
        """Generate a modern index page for unified visualizations."""
        
        index_content = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Unified 3D Embedding Visualizations</title>
            <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
            <style>
                * {{ margin: 0; padding: 0; box-sizing: border-box; }}
                body {{ 
                    font-family: 'Inter', system-ui, sans-serif;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    min-height: 100vh; color: #333;
                }}
                .container {{ max-width: 1200px; margin: 0 auto; padding: 20px; }}
                .header {{ text-align: center; color: white; margin-bottom: 40px; }}
                .header h1 {{ font-size: 3rem; margin-bottom: 10px; }}
                .header p {{ font-size: 1.2rem; opacity: 0.9; }}
                .mode-badge {{ 
                    display: inline-block; padding: 8px 16px; margin: 10px 0;
                    background: rgba(255,255,255,0.2); border-radius: 20px;
                    color: white; font-weight: 500;
                }}
                .viz-grid {{ 
                    display: grid; grid-template-columns: repeat(auto-fit, minmax(350px, 1fr));
                    gap: 20px; margin-top: 20px;
                }}
                .viz-card {{ 
                    background: white; border-radius: 15px; overflow: hidden;
                    box-shadow: 0 10px 25px rgba(0,0,0,0.1); transition: transform 0.3s ease;
                }}
                .viz-card:hover {{ transform: translateY(-5px); }}
                .viz-header {{ 
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white; padding: 20px; text-align: center;
                }}
                .viz-body {{ padding: 20px; }}
                .viz-button {{ 
                    display: block; width: 100%; padding: 12px; margin-top: 15px;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white; text-decoration: none; border-radius: 8px;
                    text-align: center; font-weight: 600; transition: all 0.3s ease;
                }}
                .viz-button:hover {{ 
                    transform: translateY(-2px); 
                    box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
                }}
                .source-badge {{
                    display: inline-block; padding: 4px 8px; margin: 5px 0;
                    background: #f1f5f9; color: #475569; border-radius: 12px;
                    font-size: 0.8rem; font-weight: 500;
                }}
                .empty-state {{ 
                    text-align: center; color: white; padding: 60px 20px;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🎯 Unified 3D Visualizations</h1>
                    <p>Interactive 3D embedding spaces from multiple data sources</p>
                    <div class="mode-badge">Mode: {mode.value.replace('_', ' ').title()}</div>
                </div>
        """
        
        if visualization_files:
            index_content += '<div class="viz-grid">'
            
            for key, file_path in visualization_files.items():
                filename = Path(file_path).name
                
                # Determine source and display info
                if key.startswith('workflow_'):
                    source_type = "Workflow Files"
                    display_name = key.replace('workflow_', '').replace('_', ' ').title()
                    source_badge = "📁 File-based"
                else:
                    source_type = "Vector Database"
                    display_name = key.replace('collection_', '').split('/')[-1].replace('-', ' ').title()
                    source_badge = "🗄️ Database"
                
                index_content += f"""
                <div class="viz-card">
                    <div class="viz-header">
                        <h3>{display_name}</h3>
                        <div class="source-badge">{source_badge}</div>
                    </div>
                    <div class="viz-body">
                        <p><strong>Source:</strong> {source_type}</p>
                        <p><strong>Type:</strong> 3D PCA Visualization</p>
                        <a href="{filename}" target="_blank" class="viz-button">
                            🚀 Launch Visualization
                        </a>
                    </div>
                </div>
                """
            
            index_content += '</div>'
        else:
            index_content += '''
            <div class="empty-state">
                <h3>No Visualizations Available</h3>
                <p>Process some documents to generate 3D visualizations</p>
            </div>
            '''
        
        index_content += """
            </div>
        </body>
        </html>
        """
        
        index_file = self.output_dir / "index.html"
        with open(index_file, 'w', encoding='utf-8') as f:
            f.write(index_content)
        
        logger.info(f"Created unified index at {index_file}")
        return str(index_file)
    
    def get_status(self):
        """Get status of available visualizations and collections."""
        try:
            # Initialize result
            collections = {}
            
            # Get collections from vector database if available
            if self.vector_db_manager:
                try:
                    client = self.vector_db_manager.client
                    collection_list = client.list_collections()
                    
                    for collection in collection_list:
                        collection_name = collection.name
                        try:
                            # Get collection info
                            collection_obj = client.get_collection(collection_name)
                            count_result = collection_obj.count()
                            
                            # Extract model name from collection name
                            model_name = collection_name.replace('_global', '').replace('_', '/')
                            if model_name in ['pubmedbert', 'bge/large', 'gte/large', 'med/gte/hybrid']:
                                # Map to full model names
                                model_mapping = {
                                    'pubmedbert': 'neuml/pubmedbert-base-embeddings',
                                    'bge/large': 'BAAI/bge-large-en-v1.5',
                                    'gte/large': 'Alibaba-NLP/gte-large-en-v1.5',
                                    'med/gte/hybrid': 'MedAI-HS/med-gte-hybrid'
                                }
                                model_name = model_mapping.get(model_name, model_name)
                            
                            # Get actual document count by counting unique document_ids in collection
                            try:
                                all_metadata = collection_obj.get(include=['metadatas'])['metadatas']
                                unique_docs = set(meta.get('document_id', 'unknown') for meta in all_metadata)
                                document_count = len(unique_docs)
                            except:
                                document_count = 0
                            
                            collections[collection_name] = {
                                'model_name': model_name,
                                'count': count_result,
                                'chunk_count': count_result,
                                'document_count': document_count,
                                'status': 'available' if count_result > 0 else 'empty'
                            }
                        except Exception as e:
                            logger.warning(f"Error getting info for collection {collection_name}: {e}")
                            collections[collection_name] = {
                                'model_name': collection_name,
                                'count': 0,
                                'status': 'error',
                                'error': str(e)
                            }
                except Exception as e:
                    logger.error(f"Error accessing vector database: {e}")
            
            # Check for existing visualization files
            visualization_files = {}
            if self.output_dir.exists():
                for file_path in self.output_dir.glob("*.html"):
                    if file_path.name != "index.html":
                        visualization_files[file_path.stem] = {
                            'path': str(file_path),
                            'size': file_path.stat().st_size,
                            'modified': file_path.stat().st_mtime
                        }
            
            return {
                'collections': collections,
                'visualization_files': visualization_files,
                'output_dir': str(self.output_dir),
                'status': 'ready'
            }
            
        except Exception as e:
            logger.error(f"Error getting visualization status: {e}")
            return {
                'collections': {},
                'visualization_files': {},
                'output_dir': str(self.output_dir),
                'status': 'error',
                'error': str(e)
            }
    
    def get_chunk_content(self, chunk_id: str):
        """Get content for a specific chunk."""
        try:
            if not self.vector_db_manager:
                logger.warning("Vector database manager not available for chunk content retrieval")
                return None
            
            # Parse chunk ID to extract document and chunk info
            # Format: doc_id_model_safe_name_chunk_index or similar
            parts = chunk_id.split('_')
            if len(parts) < 4:
                logger.warning(f"Invalid chunk ID format: {chunk_id}")
                return None
            
            # Find the chunk_index (last part if it's 'chunk')
            chunk_index = None
            doc_id = None
            
            # Look for 'chunk' keyword in the ID
            # Format is usually: doc_id_model_name_chunk_index (e.g., a395250e_gte_large_chunk_0)
            if 'chunk' in parts:
                chunk_idx = parts.index('chunk')
                if chunk_idx + 1 < len(parts):
                    try:
                        chunk_index = int(parts[chunk_idx + 1])
                        # doc_id is just the first part before any model name
                        doc_id = parts[0]
                    except ValueError:
                        logger.warning(f"Could not parse chunk index from {chunk_id}")
                        return None
            
            if chunk_index is None or doc_id is None:
                logger.warning(f"Could not parse chunk ID: {chunk_id}")
                return None
            
            logger.info(f"Parsed chunk ID: doc_id={doc_id}, chunk_index={chunk_index}")
            
            # Search all collections for this chunk
            client = self.vector_db_manager.client
            collection_list = client.list_collections()

            for collection in collection_list:
                try:
                    collection_obj = client.get_collection(collection.name)

                    # First try to get all items with matching document_id
                    results = collection_obj.get(
                        where={"document_id": doc_id},
                        include=['documents', 'metadatas']
                    )

                    # Then find the one with the correct index by position
                    if results['documents'] and len(results['documents']) > chunk_index:
                        chunk_content = results['documents'][chunk_index]
                        chunk_metadata = results['metadatas'][chunk_index] if results['metadatas'] else {}

                        # If content is empty, try to load from workflow files
                        if not chunk_content or chunk_content.strip() == '':
                            workflow_id = chunk_metadata.get('workflow_id')
                            chunk_method = chunk_metadata.get('chunk_method', 'recursive')
                            if workflow_id:
                                chunk_content = self._load_chunk_from_workflow_file(
                                    workflow_id, doc_id, chunk_index, chunk_method
                                ) or chunk_content

                        return {
                            'id': chunk_id,
                            'content': chunk_content,
                            'document_id': doc_id,
                            'document_name': chunk_metadata.get('document_name', doc_id),
                            'chunk_index': chunk_index,
                            'collection': collection.name,
                            'metadata': chunk_metadata
                        }
                        
                except Exception as e:
                    logger.warning(f"Error searching collection {collection.name}: {e}")
                    continue
            
            logger.warning(f"Chunk not found: {chunk_id}")
            return None
            
        except Exception as e:
            logger.error(f"Error getting chunk content for {chunk_id}: {e}")
            return None
    
    def _load_chunk_from_workflow_file(self, workflow_id: str, doc_id: str, chunk_index: int, chunk_method: str) -> Optional[str]:
        """Load chunk content from workflow result files."""
        try:
            workflow_dirs = get_workflow_dirs(workflow_id, base_dir=self.workflow_root, create=False)
            results_dir = workflow_dirs["chunks_dir"]
            if not results_dir.exists():
                return None

            chunk_files = list(results_dir.glob(f"{chunk_method}_chunks.json"))

            if not chunk_files:
                chunk_files = list(results_dir.glob(f"{chunk_method}_chunks_{workflow_id}.json"))

            if not chunk_files:
                chunk_files = list(results_dir.glob("*_chunks.json"))

            for chunk_file in chunk_files:
                try:
                    import json
                    with open(chunk_file, 'r', encoding='utf-8') as f:
                        chunks_data = json.load(f)

                    # chunks_data can be a list or dict
                    chunks_list = chunks_data if isinstance(chunks_data, list) else chunks_data.get('chunks', [])

                    # Find the chunk with matching document_id and index
                    for chunk in chunks_list:
                        if chunk.get('document_id') == doc_id and chunk.get('chunk_index') == chunk_index:
                            return chunk.get('content', chunk.get('text', ''))
                        # Also try matching by index alone if doc_id doesn't match
                        elif chunk.get('chunk_index') == chunk_index or chunk.get('index') == chunk_index:
                            return chunk.get('content', chunk.get('text', ''))

                except Exception as e:
                    logger.warning(f"Error reading chunk file {chunk_file}: {e}")
                    continue

            logger.info(f"No chunk content found in workflow files for {workflow_id}, doc {doc_id}, index {chunk_index}")
            return None

        except Exception as e:
            logger.error(f"Error loading chunk from workflow file: {e}")
            return None

    def get_collection_embeddings(self, collection_name: str, max_samples: int = None):
        """Get embeddings from a collection with smart sampling to ensure all documents are represented."""
        try:
            if not self.vector_db_manager:
                logger.warning("Vector database manager not available")
                return np.array([]), [], [], []
            
            collection = self.vector_db_manager.client.get_collection(collection_name)
            
            # Get all data from collection
            results = collection.get(include=['embeddings', 'metadatas', 'documents'])
            logger.info(f"Got results from {collection_name}: {type(results)}")
            logger.info(f"Embeddings type: {type(results.get('embeddings'))}")
            
            embeddings_data = results.get('embeddings')
            if not isinstance(embeddings_data, (list, np.ndarray)) or (hasattr(embeddings_data, '__len__') and len(embeddings_data) == 0):
                logger.warning(f"No embeddings found in collection {collection_name}")
                return np.array([]), [], [], []
            
            # Get document IDs and metadata
            metadata = results['metadatas']
            documents = results.get('documents', [])

            # Use actual ChromaDB IDs instead of generating them
            chunk_ids = results.get('ids', [])

            # If no IDs returned (shouldn't happen), generate fallback IDs
            if not chunk_ids:
                chunk_ids = []
                for i, meta in enumerate(metadata):
                    doc_id = meta.get('document_id', 'unknown')
                    model_name = meta.get('model_name', 'unknown')
                    chunk_index = meta.get('chunk_index', i)
                    model_safe_name = model_name.replace('/', '_').replace('-', '_')
                    chunk_id = f"{doc_id}_{model_safe_name}_chunk_{chunk_index}"
                    chunk_ids.append(chunk_id)

            # Clean up documents
            cleaned_documents = []
            for i, meta in enumerate(metadata):
                
                # Clean up document content - handle None values
                doc_content = documents[i] if i < len(documents) else None
                if doc_content is None or doc_content == "":
                    # Try to get content from metadata or use document info
                    doc_name = meta.get('document_name', meta.get('document_id', 'unknown'))
                    doc_content = meta.get('content', f'Chunk {chunk_index} from {doc_name}')
                cleaned_documents.append(doc_content)
            
            # Use cleaned documents
            documents = cleaned_documents
            
            # Convert embeddings to numpy array if needed
            embeddings = np.array(results['embeddings'])
            logger.info(f"Retrieved {len(embeddings)} embeddings from {collection_name}")
            logger.info(f"Embeddings shape: {embeddings.shape}")
            
            # Apply sampling if max_samples is specified and we have more data
            if max_samples and len(embeddings) > max_samples:
                # Use random sampling but ensure we get a good distribution
                indices = np.random.choice(len(embeddings), max_samples, replace=False)
                indices = np.sort(indices)  # Keep original order
                
                embeddings = embeddings[indices]
                metadata = [metadata[i] for i in indices]
                documents = [documents[i] for i in indices] if documents else []
                chunk_ids = [chunk_ids[i] for i in indices]
                
                logger.info(f"Sampled down to {len(embeddings)} embeddings")
            
            return embeddings, metadata, documents, chunk_ids
            
        except Exception as e:
            logger.error(f"Error loading embeddings from {collection_name}: {e}")
            import traceback
            traceback.print_exc()
            return np.array([]), [], [], []

    # Helper methods
    def _load_chunks_for_workflow(
        self,
        workflow_id: str,
        chunking_method: str,
        workflow_dirs: Optional[Dict[str, Path]] = None,
    ) -> List[Dict]:
        """Load chunk content for a specific workflow and chunking method."""
        if workflow_dirs is None:
            workflow_dirs = get_workflow_dirs(
                workflow_id,
                base_dir=self.workflow_root,
                create=False,
            )

        chunks_dir = workflow_dirs["chunks_dir"]

        candidates: List[Path] = []
        if chunking_method and chunking_method != 'unknown':
            sanitized = chunking_method.replace(' ', '_').replace('-', '_')
            candidates.extend([
                chunks_dir / f"{chunking_method}_chunks.json",
                chunks_dir / f"{sanitized}_chunks.json",
                chunks_dir / f"{chunking_method}_chunks_{workflow_id}.json",
                chunks_dir / f"{sanitized}_chunks_{workflow_id}.json",
            ])

        # Fallback: any chunk file in directory
        candidates.extend(sorted(chunks_dir.glob("*_chunks.json")))

        seen: set[Path] = set()
        for chunk_file in candidates:
            if chunk_file in seen:
                continue
            seen.add(chunk_file)

            if chunk_file.exists():
                try:
                    with open(chunk_file, 'r') as f:
                        return json.load(f)
                except Exception as e:
                    logger.error(f"Error loading chunks for {workflow_id} from {chunk_file}: {e}")

        logger.warning(
            f"No chunk files found for workflow {workflow_id} "
            f"({chunking_method}) in {chunks_dir}"
        )
        return []
    
    def _extract_document_name(self, metadata: Dict[str, Any], workflow_id: str) -> str:
        """Extract a clean document name from metadata."""
        for key in ['document_name', 'filename', 'file_name', 'source_file']:
            if key in metadata and metadata[key]:
                return Path(metadata[key]).stem
        return f"Document_{workflow_id[:8]}"
    
    def _group_by_document(self, pca_result: np.ndarray, metadata: List[Dict], documents: List[str]) -> Dict:
        """Group visualization data by document."""
        doc_groups = {}
        
        for i, meta in enumerate(metadata):
            doc_name = meta.get('document_name', meta.get('document_id', f'Doc_{i}'))
            
            if doc_name not in doc_groups:
                doc_groups[doc_name] = {
                    'x': [], 'y': [], 'z': [],
                    'documents': [], 'metadata': []
                }
            
            doc_groups[doc_name]['x'].append(pca_result[i, 0])
            doc_groups[doc_name]['y'].append(pca_result[i, 1] if pca_result.shape[1] > 1 else 0)
            doc_groups[doc_name]['z'].append(pca_result[i, 2] if pca_result.shape[1] > 2 else 0)
            doc_groups[doc_name]['documents'].append(documents[i])
            doc_groups[doc_name]['metadata'].append(meta)
        
        return doc_groups
    
    def _create_hover_text(self, doc_name: str, document: str, metadata: Dict, source_type: str) -> str:
        """Create hover text for data points."""
        if document is None:
            content = "No content available"
        else:
            content = document[:200] + "..." if len(document) > 200 else document
        
        return f"""<b>{doc_name}</b><br>
        <b>Source:</b> {source_type.replace('_', ' ').title()}<br>
        <b>Content:</b><br>{content}"""
    
    def _get_display_model_name(self, model_name: str) -> str:
        """Get clean display name for model."""
        if 'microsoft' in model_name.lower():
            return 'PubMed-BERT'
        elif 'baai' in model_name.lower():
            return 'BGE Large'
        elif 'alibaba' in model_name.lower():
            return 'GTE Large'
        else:
            return model_name.split('/')[-1]
    
    def _generate_beautiful_colors(self, n: int) -> List[str]:
        """Generate beautiful color palette."""
        if n <= 1:
            return ['#667eea']
        elif n <= 10:
            return ['#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe', 
                   '#00f2fe', '#43e97b', '#38f9d7', '#ffecd2', '#fcb69f'][:n]
        else:
            import colorsys
            return [f'#{int(h*255):02x}{int(s*255):02x}{int(v*255):02x}' 
                   for h, s, v in [colorsys.hsv_to_rgb(i/n, 0.8, 0.9) for i in range(n)]]

if __name__ == "__main__":
    visualizer = UnifiedEmbeddingVisualizer()
    
    # Check available modes
    available_modes = visualizer.get_available_modes()
    print(f"Available modes: {[mode.value for mode in available_modes]}")
    
    if available_modes:
        # Use the most comprehensive mode available
        mode = VisualizationMode.BOTH if VisualizationMode.BOTH in available_modes else available_modes[0]
        results, index_path = visualizer.generate_all_visualizations(mode)
        
        print(f"\n✅ Generated {len(results)} unified visualizations:")
        for key, path in results.items():
            print(f"   • {key}: {Path(path).name}")
        
        if index_path:
            print(f"\n🌐 Open {index_path} to view all visualizations")
        print(f"📁 All files saved in: {visualizer.output_dir}")
    else:
        print("❌ No data sources available for visualization") 
