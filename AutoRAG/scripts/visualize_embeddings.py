#!/usr/bin/env python3
"""
Vector Embedding Visualization Tool
Visualizes embeddings from global collections using various dimensionality reduction techniques
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import umap
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from typing import Dict, List, Any, Tuple, Optional
import logging
from pathlib import Path
import json

from vector_db_manager import VectorDatabaseManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EmbeddingVisualizer:
    """
    Visualizes vector embeddings from global collections using various techniques
    """
    
    def __init__(self, db_path: str = "./simple_vector_db"):
        self.db_path = db_path
        self.vector_db_manager = VectorDatabaseManager(db_path)
        
        # Output directory for visualizations
        self.output_dir = Path("./embedding_visualizations")
        self.output_dir.mkdir(exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def get_collection_embeddings(self, collection_name: str, max_samples: int = 1000) -> Tuple[np.ndarray, List[Dict]]:
        """
        Extract embeddings and metadata from a collection.
        
        Args:
            collection_name: Name of the collection
            max_samples: Maximum number of embeddings to sample
            
        Returns:
            Tuple of (embeddings_array, metadata_list)
        """
        try:
            collection = self.vector_db_manager.client.get_collection(collection_name)
            
            # Get all data from collection
            results = collection.get(
                include=['embeddings', 'metadatas', 'documents'],
                limit=max_samples
            )
            
            embeddings_list = results.get('embeddings', [])
            if len(embeddings_list) == 0:
                logger.warning(f"No embeddings found in collection {collection_name}")
                return np.array([]), []
            
            embeddings = np.array(embeddings_list)
            metadata = results.get('metadatas', [])
            
            logger.info(f"Loaded {len(embeddings)} embeddings from {collection_name}")
            logger.info(f"Embedding shape: {embeddings.shape}")
            
            return embeddings, metadata
            
        except Exception as e:
            logger.error(f"Error loading embeddings from {collection_name}: {e}")
            import traceback
            traceback.print_exc()
            return np.array([]), []
    
    def reduce_dimensions_pca(self, embeddings: np.ndarray, n_components: int = 2) -> np.ndarray:
        """Reduce dimensionality using PCA."""
        if embeddings.size == 0:
            return np.array([])
        
        pca = PCA(n_components=n_components)
        reduced = pca.fit_transform(embeddings)
        
        logger.info(f"PCA explained variance ratio: {pca.explained_variance_ratio_}")
        return reduced
    
    def reduce_dimensions_tsne(self, embeddings: np.ndarray, n_components: int = 2, 
                              perplexity: int = 30, random_state: int = 42) -> np.ndarray:
        """Reduce dimensionality using t-SNE."""
        if embeddings.size == 0:
            return np.array([])
        
        # Limit perplexity based on number of samples
        max_perplexity = min(perplexity, (len(embeddings) - 1) // 3)
        if max_perplexity < 5:
            max_perplexity = min(5, len(embeddings) - 1)
        
        tsne = TSNE(n_components=n_components, perplexity=max_perplexity, 
                   random_state=random_state, n_jobs=-1)
        reduced = tsne.fit_transform(embeddings)
        
        return reduced
    
    def reduce_dimensions_umap(self, embeddings: np.ndarray, n_components: int = 2,
                              n_neighbors: int = 15, min_dist: float = 0.1,
                              random_state: int = 42) -> np.ndarray:
        """Reduce dimensionality using UMAP."""
        if embeddings.size == 0:
            return np.array([])
        
        # Adjust n_neighbors based on data size
        max_neighbors = min(n_neighbors, len(embeddings) - 1)
        if max_neighbors < 2:
            max_neighbors = min(2, len(embeddings) - 1)
        
        reducer = umap.UMAP(n_components=n_components, n_neighbors=max_neighbors,
                           min_dist=min_dist, random_state=random_state)
        reduced = reducer.fit_transform(embeddings)
        
        return reduced
    
    def create_document_colors(self, metadata: List[Dict]) -> Tuple[List[str], Dict[str, str]]:
        """Create color mapping for different documents."""
        doc_ids = list(set(meta.get('document_id', 'unknown') for meta in metadata))
        colors = sns.color_palette("husl", len(doc_ids))
        color_map = {doc_id: f"rgb({int(c[0]*255)}, {int(c[1]*255)}, {int(c[2]*255)})" 
                    for doc_id, c in zip(doc_ids, colors)}
        
        point_colors = [color_map[meta.get('document_id', 'unknown')] for meta in metadata]
        
        return point_colors, color_map
    
    def plot_embedding_comparison(self, save_path: str = None) -> str:
        """
        Create a comprehensive comparison plot of all collections.
        
        Args:
            save_path: Optional path to save the plot
            
        Returns:
            Path where the plot was saved
        """
        # Get status of all collections
        status = self.vector_db_manager.get_global_collections_status()
        
        if not status['collections']:
            logger.error("No collections found to visualize")
            return ""
        
        # Prepare subplots
        n_collections = len([c for c in status['collections'].values() if c.get('status') == 'ready'])
        if n_collections == 0:
            logger.error("No ready collections found")
            return ""
        
        fig = make_subplots(
            rows=n_collections, cols=3,
            subplot_titles=None,
            specs=[[{"type": "scatter"}, {"type": "scatter"}, {"type": "scatter"}] for _ in range(n_collections)],
            vertical_spacing=0.08,
            horizontal_spacing=0.05
        )
        
        row = 1
        for collection_name, collection_info in status['collections'].items():
            if collection_info.get('status') != 'ready':
                continue
            
            model_name = collection_info['model_name'].split('/')[-1]
            logger.info(f"Processing collection: {collection_name} ({model_name})")
            
            # Get embeddings
            embeddings, metadata = self.get_collection_embeddings(collection_name, max_samples=500)
            
            if embeddings.size == 0:
                logger.warning(f"Skipping {collection_name} - no embeddings")
                row += 1
                continue
            
            # Create document colors
            point_colors, color_map = self.create_document_colors(metadata)
            doc_ids = [meta.get('document_id', 'unknown') for meta in metadata]
            
            # Extract document titles from metadata
            doc_titles = []
            for meta in metadata:
                title = meta.get('title', '')
                pmid = meta.get('pmid', '')
                doc_id = meta.get('document_id', 'unknown')
                
                # For PubMed documents, use the title if available, otherwise use PMID
                if title:
                    doc_titles.append(title)
                elif pmid:
                    doc_titles.append(f"PubMed {pmid}")
                else:
                    doc_titles.append(doc_id)
            
            # Apply dimensionality reduction techniques
            pca_result = self.reduce_dimensions_pca(embeddings, 2)
            tsne_result = self.reduce_dimensions_tsne(embeddings, 2)
            umap_result = self.reduce_dimensions_umap(embeddings, 2)
            
            # Add PCA plot
            if pca_result.size > 0:
                for doc_id in set(doc_ids):
                    mask = np.array([d == doc_id for d in doc_ids])
                    if np.any(mask):
                        # Get document titles for this document
                        doc_titles_for_plot = [doc_titles[i] for i, is_match in enumerate(mask) if is_match]
                        
                        fig.add_trace(
                            go.Scatter(
                                x=pca_result[mask, 0],
                                y=pca_result[mask, 1],
                                mode='markers',
                                name=f'{model_name}_{doc_id[:8]}',
                                marker=dict(
                                    size=6,
                                    color=color_map[doc_id],
                                    opacity=0.7
                                ),
                                showlegend=(row == 1),
                                hovertemplate=f"<b>{model_name}</b><br>"
                                            f"Document: %{{customdata}}<br>"
                                            f"PCA1: %{{x:.3f}}<br>"
                                            f"PCA2: %{{y:.3f}}<extra></extra>",
                                customdata=doc_titles_for_plot
                            ),
                            row=row, col=1
                        )
            
            # Add t-SNE plot
            if tsne_result.size > 0:
                for doc_id in set(doc_ids):
                    mask = np.array([d == doc_id for d in doc_ids])
                    if np.any(mask):
                        # Get document titles for this document
                        doc_titles_for_plot = [doc_titles[i] for i, is_match in enumerate(mask) if is_match]
                        
                        fig.add_trace(
                            go.Scatter(
                                x=tsne_result[mask, 0],
                                y=tsne_result[mask, 1],
                                mode='markers',
                                name=f'{model_name}_{doc_id[:8]}',
                                marker=dict(
                                    size=6,
                                    color=color_map[doc_id],
                                    opacity=0.7
                                ),
                                showlegend=False,
                                hovertemplate=f"<b>{model_name}</b><br>"
                                            f"Document: %{{customdata}}<br>"
                                            f"t-SNE1: %{{x:.3f}}<br>"
                                            f"t-SNE2: %{{y:.3f}}<extra></extra>",
                                customdata=doc_titles_for_plot
                            ),
                            row=row, col=2
                        )
            
            # Add UMAP plot
            if umap_result.size > 0:
                for doc_id in set(doc_ids):
                    mask = np.array([d == doc_id for d in doc_ids])
                    if np.any(mask):
                        # Get document titles for this document
                        doc_titles_for_plot = [doc_titles[i] for i, is_match in enumerate(mask) if is_match]
                        
                        fig.add_trace(
                            go.Scatter(
                                x=umap_result[mask, 0],
                                y=umap_result[mask, 1],
                                mode='markers',
                                name=f'{model_name}_{doc_id[:8]}',
                                marker=dict(
                                    size=6,
                                    color=color_map[doc_id],
                                    opacity=0.7
                                ),
                                showlegend=False,
                                hovertemplate=f"<b>{model_name}</b><br>"
                                            f"Document: %{{customdata}}<br>"
                                            f"UMAP1: %{{x:.3f}}<br>"
                                            f"UMAP2: %{{y:.3f}}<extra></extra>",
                                customdata=doc_titles_for_plot
                            ),
                            row=row, col=3
                        )
            
            row += 1
        
        # Update layout
        fig.update_layout(
            title=dict(
                text="Vector Embedding Visualizations - Global Collections",
                x=0.5,
                font=dict(size=20)
            ),
            height=300 * n_collections,
            width=1200,
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )
        
        # Add subplot titles
        for i in range(n_collections):
            collection_names = list(status['collections'].keys())
            if i < len(collection_names):
                model_name = status['collections'][collection_names[i]]['model_name'].split('/')[-1]
                fig.add_annotation(
                    text=f"<b>{model_name}</b>",
                    xref="paper", yref="paper",
                    x=0.02, y=1 - (i / n_collections) - 0.05,
                    showarrow=False,
                    font=dict(size=14),
                    textangle=-90
                )
        
        # Add column titles
        fig.add_annotation(text="<b>PCA</b>", xref="paper", yref="paper", 
                          x=0.2, y=1.01, showarrow=False, font=dict(size=16))
        fig.add_annotation(text="<b>t-SNE</b>", xref="paper", yref="paper", 
                          x=0.5, y=1.01, showarrow=False, font=dict(size=16))
        fig.add_annotation(text="<b>UMAP</b>", xref="paper", yref="paper", 
                          x=0.8, y=1.01, showarrow=False, font=dict(size=16))
        
        # Save plot
        if save_path is None:
            save_path = self.output_dir / "embedding_comparison.html"
        
        fig.write_html(str(save_path))
        logger.info(f"Saved embedding comparison plot to {save_path}")
        
        return str(save_path)
    
    def plot_collection_statistics(self, save_path: str = None) -> str:
        """
        Create statistical visualizations of the collections.
        
        Args:
            save_path: Optional path to save the plot
            
        Returns:
            Path where the plot was saved
        """
        status = self.vector_db_manager.get_global_collections_status()
        
        # Prepare data
        collection_data = []
        for collection_name, info in status['collections'].items():
            if info.get('status') == 'ready':
                model_name = info['model_name'].split('/')[-1]
                collection_data.append({
                    'Collection': collection_name,
                    'Model': model_name,
                    'Documents': info['document_count'],
                    'Chunks': info['chunk_count'],
                    'Chunks_per_Doc': info['chunk_count'] / max(info['document_count'], 1)
                })
        
        if not collection_data:
            logger.error("No data to visualize")
            return ""
        
        df = pd.DataFrame(collection_data)
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Document Count by Collection', 'Chunk Count by Collection',
                          'Chunks per Document', 'Collection Comparison'),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "bar"}]]
        )
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        
        # Document count
        fig.add_trace(
            go.Bar(x=df['Model'], y=df['Documents'], 
                  marker_color=colors, name='Documents',
                  text=df['Documents'], textposition='auto'),
            row=1, col=1
        )
        
        # Chunk count
        fig.add_trace(
            go.Bar(x=df['Model'], y=df['Chunks'], 
                  marker_color=colors, name='Chunks',
                  text=df['Chunks'], textposition='auto'),
            row=1, col=2
        )
        
        # Chunks per document
        fig.add_trace(
            go.Bar(x=df['Model'], y=df['Chunks_per_Doc'], 
                  marker_color=colors, name='Chunks/Doc',
                  text=[f"{x:.1f}" for x in df['Chunks_per_Doc']], textposition='auto'),
            row=2, col=1
        )
        
        # Comparison (normalized)
        max_docs = df['Documents'].max()
        max_chunks = df['Chunks'].max()
        
        fig.add_trace(
            go.Bar(x=df['Model'], y=df['Documents']/max_docs, 
                  name='Documents (normalized)', marker_color='lightblue', opacity=0.7),
            row=2, col=2
        )
        fig.add_trace(
            go.Bar(x=df['Model'], y=df['Chunks']/max_chunks, 
                  name='Chunks (normalized)', marker_color='lightcoral', opacity=0.7),
            row=2, col=2
        )
        
        fig.update_layout(
            title=dict(
                text="Global Collection Statistics",
                x=0.5,
                font=dict(size=20)
            ),
            height=800,
            width=1200,
            showlegend=False
        )
        
        # Save plot
        if save_path is None:
            save_path = self.output_dir / "collection_statistics.html"
        
        fig.write_html(str(save_path))
        logger.info(f"Saved collection statistics to {save_path}")
        
        return str(save_path)
    
    def create_embedding_similarity_matrix(self, max_samples_per_collection: int = 100, 
                                         save_path: str = None) -> str:
        """
        Create a similarity matrix between collections.
        
        Args:
            max_samples_per_collection: Number of samples to use from each collection
            save_path: Optional path to save the plot
            
        Returns:
            Path where the plot was saved
        """
        status = self.vector_db_manager.get_global_collections_status()
        ready_collections = {name: info for name, info in status['collections'].items() 
                           if info.get('status') == 'ready'}
        
        if len(ready_collections) < 2:
            logger.error("Need at least 2 collections for similarity comparison")
            return ""
        
        # Get embeddings from each collection
        collection_embeddings = {}
        for collection_name, info in ready_collections.items():
            embeddings, metadata = self.get_collection_embeddings(
                collection_name, max_samples_per_collection
            )
            if embeddings.size > 0:
                # Take mean embedding as collection representative
                collection_embeddings[info['model_name'].split('/')[-1]] = np.mean(embeddings, axis=0)
        
        if len(collection_embeddings) < 2:
            logger.error("Not enough valid embeddings for comparison")
            return ""
        
        # Calculate similarity matrix
        models = list(collection_embeddings.keys())
        n_models = len(models)
        similarity_matrix = np.zeros((n_models, n_models))
        
        for i, model1 in enumerate(models):
            for j, model2 in enumerate(models):
                emb1 = collection_embeddings[model1]
                emb2 = collection_embeddings[model2]
                # Cosine similarity
                similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
                similarity_matrix[i][j] = similarity
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=similarity_matrix,
            x=models,
            y=models,
            colorscale='RdYlBu',
            text=np.round(similarity_matrix, 3),
            texttemplate="%{text}",
            textfont={"size": 14},
            colorbar=dict(title="Cosine Similarity")
        ))
        
        fig.update_layout(
            title=dict(
                text="Inter-Collection Embedding Similarity Matrix",
                x=0.5,
                font=dict(size=18)
            ),
            width=600,
            height=600,
            xaxis_title="Models",
            yaxis_title="Models"
        )
        
        # Save plot
        if save_path is None:
            save_path = self.output_dir / "embedding_similarity_matrix.html"
        
        fig.write_html(str(save_path))
        logger.info(f"Saved similarity matrix to {save_path}")
        
        return str(save_path)
    
    def generate_all_visualizations(self) -> Dict[str, str]:
        """
        Generate all available visualizations.
        
        Returns:
            Dictionary mapping visualization names to file paths
        """
        logger.info("Generating all embedding visualizations...")
        
        results = {}
        
        try:
            results['comparison'] = self.plot_embedding_comparison()
        except Exception as e:
            logger.error(f"Error creating comparison plot: {e}")
        
        try:
            results['statistics'] = self.plot_collection_statistics()
        except Exception as e:
            logger.error(f"Error creating statistics plot: {e}")
        
        try:
            results['similarity'] = self.create_embedding_similarity_matrix()
        except Exception as e:
            logger.error(f"Error creating similarity matrix: {e}")
        
        # Create index HTML file
        self._create_index_html(results)
        
        logger.info(f"Generated {len(results)} visualizations in {self.output_dir}")
        return results
    
    def _create_index_html(self, visualization_paths: Dict[str, str]):
        """Create an index HTML file linking to all visualizations."""
        index_content = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Vector Embedding Visualizations</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 40px; }
                .container { max-width: 800px; margin: 0 auto; }
                .visualization { margin: 20px 0; padding: 20px; border: 1px solid #ddd; border-radius: 8px; }
                .visualization h2 { color: #333; margin-top: 0; }
                .visualization p { color: #666; }
                .visualization a { color: #007bff; text-decoration: none; font-weight: bold; }
                .visualization a:hover { text-decoration: underline; }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>Vector Embedding Visualizations</h1>
                <p>Explore your global collection embeddings through interactive visualizations.</p>
        """
        
        if 'comparison' in visualization_paths:
            index_content += """
                <div class="visualization">
                    <h2>🎯 Embedding Comparison</h2>
                    <p>Compare embeddings across all models using PCA, t-SNE, and UMAP dimensionality reduction.</p>
                    <a href="embedding_comparison.html">View Comparison →</a>
                </div>
            """
        
        if 'statistics' in visualization_paths:
            index_content += """
                <div class="visualization">
                    <h2>📊 Collection Statistics</h2>
                    <p>Statistical overview of document and chunk counts across collections.</p>
                    <a href="collection_statistics.html">View Statistics →</a>
                </div>
            """
        
        if 'similarity' in visualization_paths:
            index_content += """
                <div class="visualization">
                    <h2>🔗 Similarity Matrix</h2>
                    <p>Cosine similarity between different embedding model collections.</p>
                    <a href="embedding_similarity_matrix.html">View Similarity Matrix →</a>
                </div>
            """
        
        index_content += """
            </div>
        </body>
        </html>
        """
        
        index_path = self.output_dir / "index.html"
        with open(index_path, 'w') as f:
            f.write(index_content)
        
        logger.info(f"Created index file at {index_path}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Visualize vector embeddings from global collections")
    parser.add_argument('--db-path', default='./simple_vector_db', 
                       help='Path to ChromaDB directory')
    parser.add_argument('--output-dir', default='./embedding_visualizations',
                       help='Output directory for visualizations')
    parser.add_argument('--max-samples', type=int, default=500,
                       help='Maximum samples per collection for visualization')
    parser.add_argument('--visualization', choices=['comparison', 'statistics', 'similarity', 'all'],
                       default='all', help='Which visualization to generate')
    
    args = parser.parse_args()
    
    visualizer = EmbeddingVisualizer(args.db_path)
    visualizer.output_dir = Path(args.output_dir)
    visualizer.output_dir.mkdir(exist_ok=True)
    
    if args.visualization == 'all':
        results = visualizer.generate_all_visualizations()
        print(f"\n✅ Generated visualizations:")
        for name, path in results.items():
            if path:
                print(f"   • {name.title()}: {path}")
        print(f"\n🌐 Open {visualizer.output_dir}/index.html to view all visualizations")
    
    elif args.visualization == 'comparison':
        path = visualizer.plot_embedding_comparison()
        print(f"✅ Embedding comparison saved to: {path}")
    
    elif args.visualization == 'statistics':
        path = visualizer.plot_collection_statistics()
        print(f"✅ Collection statistics saved to: {path}")
    
    elif args.visualization == 'similarity':
        path = visualizer.create_embedding_similarity_matrix()
        print(f"✅ Similarity matrix saved to: {path}") 