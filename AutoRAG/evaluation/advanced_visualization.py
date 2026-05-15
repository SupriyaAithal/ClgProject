"""
Advanced visualization tools exactly matching the notebook implementation
"""

import numpy as np
import pandas as pd
import matplotlib
# Set matplotlib to use non-interactive backend to avoid GUI issues
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Optional
import json
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class AdvancedEvaluationVisualizer:
    """
    Advanced visualization tools exactly as implemented in the notebook
    
    This class provides:
    - Comprehensive heatmaps for all evaluation metrics
    - Per-question analysis across models
    - Correlation analysis between metrics
    - Statistical visualizations matching notebook outputs
    """
    
    def __init__(self, results_dir: str = "./evaluation_visualizations"):
        """Initialize advanced visualizer"""
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        
        # Ensure matplotlib is using non-interactive backend
        matplotlib.use('Agg')
        
        # Set up plotting parameters exactly as in notebook
        plt.style.use('default')
        sns.set_palette("viridis")
        
        logger.info(f"Advanced visualizer initialized with results dir: {results_dir}")
    
    def create_comprehensive_heatmap(self, 
                                   evaluation_summary: List[Dict[str, Any]], 
                                   workflow_id: str,
                                   save_plots: bool = True) -> None:
        """
        Create comprehensive heatmap exactly as implemented in the notebook
        """
        try:
            # Convert to DataFrame exactly as in notebook
            df = pd.DataFrame(evaluation_summary)
            
            if df.empty:
                logger.warning("No evaluation data to visualize")
                return
            
            # Create heatmap data exactly as in notebook
            heatmap_data = df.set_index('model_name')
            
            # Filter columns exactly as in notebook - exclude detailed metrics, keep main ones
            columns_to_drop = [
                'precision_llm', 'exact_match', 'each_hit_rate_5_llm', 'answer_similarity', 
                'precision_10', 'precision_llm_fail', 'map_10', 'hit_rate_5', 'hit_rate_10', 
                'hit_rate_1', 'each_hit_rate_5', 'each_precision_llm', 'each_faithfulness', 
                'each_answer_relevancy'
            ]
            
            filtered_data = heatmap_data.drop(columns=[col for col in columns_to_drop if col in heatmap_data.columns], errors='ignore')
            
            # Calculate average score exactly as in notebook
            filtered_data['average_score'] = filtered_data.mean(axis=1)
            
            # Sort by average score exactly as in notebook
            sorted_data = filtered_data.sort_values(by='average_score', ascending=False)
            
            # Reorder columns to put hit_rate_5_llm first exactly as in notebook
            if 'hit_rate_5_llm' in sorted_data.columns:
                column_order = ['hit_rate_5_llm'] + [col for col in sorted_data.columns if col != 'hit_rate_5_llm']
                reordered_data = sorted_data[column_order]
            else:
                reordered_data = sorted_data
            
            # Create heatmap exactly as in notebook
            plt.figure(figsize=(16, 14))
            
            sns.heatmap(
                reordered_data, 
                annot=True, 
                cmap='viridis', 
                linewidths=0.5, 
                annot_kws={"size": 16},
                vmin=reordered_data.min().min(), 
                vmax=reordered_data.max().max()
            )
            
            plt.xticks(rotation=45, ha='right', fontsize=14)
            plt.yticks(rotation=0, ha='right', fontsize=14)
            plt.title('Heatmap of Retrieval and Generation Metrics', pad=40, fontsize=14)
            plt.tight_layout()
            
            if save_plots:
                plot_path = self.results_dir / f"comprehensive_heatmap_{workflow_id}.png"
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                logger.info(f"Comprehensive heatmap saved to: {plot_path}")
            
            plt.close()
            
        except Exception as e:
            logger.error(f"Error creating comprehensive heatmap: {str(e)}")
            raise
    
    def create_per_question_heatmaps(self,
                                   comprehensive_results: Dict[str, Any],
                                   workflow_id: str,
                                   save_plots: bool = True) -> None:
        """
        Create per-question heatmaps exactly as implemented in the notebook
        """
        try:
            # Extract per-question data for each metric exactly as in notebook
            metrics_to_plot = ['hit_rate_5_llm', 'faithfulness', 'answer_relevancy']
            
            for metric_name in metrics_to_plot:
                self._create_single_metric_heatmap(
                    comprehensive_results, 
                    metric_name, 
                    workflow_id, 
                    save_plots
                )
                
        except Exception as e:
            logger.error(f"Error creating per-question heatmaps: {str(e)}")
            raise
    
    def _create_single_metric_heatmap(self,
                                    comprehensive_results: Dict[str, Any],
                                    metric_name: str,
                                    workflow_id: str,
                                    save_plots: bool) -> None:
        """
        Create heatmap for a single metric exactly as in notebook
        """
        try:
            # Extract per-question data exactly as in notebook
            metric_data = {}
            
            for model_name, results in comprehensive_results.items():
                if "error" in results:
                    continue
                
                # Get per-question scores based on metric type
                if metric_name == 'hit_rate_5_llm':
                    if 'hit_rates' in results and 'hit_rate_5_llm' in results['hit_rates']:
                        scores = results['hit_rates']['hit_rate_5_llm']
                    else:
                        continue
                elif metric_name == 'faithfulness':
                    if 'faithfulness' in results:
                        scores = [f["faithfulness_score"]/10 for f in results['faithfulness']]
                    else:
                        continue
                elif metric_name == 'answer_relevancy':
                    if 'answer_relevancy' in results:
                        scores = [r["answer_relevancy_score"]/10 for r in results['answer_relevancy']]
                    else:
                        continue
                else:
                    continue
                
                # Ensure we have the right number of questions (pad or truncate)
                target_questions = 60  # As in notebook
                if len(scores) < target_questions:
                    scores.extend([0] * (target_questions - len(scores)))
                elif len(scores) > target_questions:
                    scores = scores[:target_questions]
                
                metric_data[model_name] = scores
            
            if not metric_data:
                logger.warning(f"No data available for metric: {metric_name}")
                return
            
            # Create DataFrame exactly as in notebook
            df = pd.DataFrame(metric_data)
            df.index = [f'Q{i+1}' for i in range(len(df))]  # Questions as index
            
            # Add averages exactly as in notebook
            df['q-average'] = df.mean(axis=1)
            df.loc['e-average'] = df.mean()
            
            # Sort by question average exactly as in notebook
            sorted_df = df.sort_values(by='q-average', ascending=False)
            
            # Create heatmap exactly as in notebook
            plt.figure(figsize=(16, 16))
            sns.heatmap(
                sorted_df, 
                annot=True, 
                cmap='viridis', 
                linewidths=0.5, 
                annot_kws={"size": 11}
            )
            
            plt.xticks(rotation=75, ha='right', fontsize=12)
            plt.yticks(rotation=0, ha='right', fontsize=12)
            plt.title(f'{metric_name.replace("_", " ").title()} Heatmap Across Embedding Models Sorted by Average', pad=20)
            
            if save_plots:
                plot_path = self.results_dir / f"{metric_name}_heatmap_{workflow_id}.png"
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                logger.info(f"{metric_name} heatmap saved to: {plot_path}")
            
            plt.close()
            
        except Exception as e:
            logger.error(f"Error creating {metric_name} heatmap: {str(e)}")
            raise
    
    def create_correlation_analysis(self,
                                  evaluation_summary: List[Dict[str, Any]],
                                  workflow_id: str,
                                  save_plots: bool = True) -> Dict[str, Any]:
        """
        Create correlation analysis exactly as implemented in the notebook
        """
        try:
            # Convert to DataFrame and prepare data exactly as in notebook
            df = pd.DataFrame(evaluation_summary)
            
            if df.empty:
                logger.warning("No evaluation data for correlation analysis")
                return {}
            
            # Filter to correlation metrics exactly as in notebook
            correlation_df = df.set_index('model_name')
            
            # Remove baseline and average_score columns exactly as in notebook
            correlation_df = correlation_df.drop(columns=['average_score'], errors='ignore')
            
            # Remove baseline entries exactly as in notebook
            correlation_df = correlation_df.drop('baseline_baseline', errors='ignore')
            
            # Calculate correlation matrix
            correlation_matrix = correlation_df.corr()
            
            # Create correlation heatmap exactly as in notebook
            plt.figure(figsize=(8, 6))
            
            sns.heatmap(
                correlation_matrix, 
                annot=True, 
                cmap='viridis', 
                linewidths=0.5, 
                annot_kws={"size": 20}
            )
            
            plt.title("Correlation Heatmap of Answer Relevancy, Faithfulness, and Precision LLM")
            plt.xticks(fontsize=14)
            plt.yticks(fontsize=14)
            plt.tight_layout()
            
            if save_plots:
                plot_path = self.results_dir / f"correlation_matrix_{workflow_id}.png"
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                logger.info(f"Correlation matrix saved to: {plot_path}")
            
            plt.close()
            
            # Return correlation matrix as dictionary
            return correlation_matrix.to_dict()
            
        except Exception as e:
            logger.error(f"Error creating correlation analysis: {str(e)}")
            raise
    
    def create_metric_comparison(self,
                               evaluation_summary: List[Dict[str, Any]],
                               workflow_id: str,
                               save_plots: bool = True) -> None:
        """
        Create metric comparison visualization
        """
        try:
            # Convert to DataFrame
            df = pd.DataFrame(evaluation_summary)
            
            if df.empty:
                logger.warning("No evaluation data for metric comparison")
                return
            
            # Select key metrics for comparison
            key_metrics = ['hit_rate_5_llm', 'answer_relevancy', 'faithfulness']
            available_metrics = [col for col in key_metrics if col in df.columns]
            
            if not available_metrics:
                logger.warning("No key metrics available for comparison")
                return
            
            # Create comparison plot
            plt.figure(figsize=(12, 8))
            
            # Create grouped bar chart
            x = np.arange(len(df))
            width = 0.25
            
            for i, metric in enumerate(available_metrics):
                plt.bar(x + i * width, df[metric], width, label=metric.replace('_', ' ').title())
            
            plt.xlabel('Model Configurations')
            plt.ylabel('Score')
            plt.title('Metric Comparison Across Model Configurations')
            plt.xticks(x + width * (len(available_metrics) - 1) / 2, 
                      [name[:20] + '...' if len(name) > 20 else name for name in df['model_name']], 
                      rotation=45, ha='right')
            plt.legend()
            plt.tight_layout()
            
            if save_plots:
                plot_path = self.results_dir / f"metric_comparison_{workflow_id}.png"
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                logger.info(f"Metric comparison saved to: {plot_path}")
            
            plt.close()
            
        except Exception as e:
            logger.error(f"Error creating metric comparison: {str(e)}")
            raise
    
    def create_all_visualizations(self,
                                evaluation_summary: List[Dict[str, Any]],
                                comprehensive_results: Dict[str, Any],
                                workflow_id: str) -> Dict[str, str]:
        """
        Create all visualizations for a workflow and return file paths
        """
        try:
            visualization_paths = {}
            
            # Create comprehensive heatmap
            self.create_comprehensive_heatmap(evaluation_summary, workflow_id)
            visualization_paths['comprehensive_heatmap'] = f"comprehensive_heatmap_{workflow_id}.png"
            
            # Create correlation analysis
            self.create_correlation_analysis(evaluation_summary, workflow_id)
            visualization_paths['correlation_matrix'] = f"correlation_matrix_{workflow_id}.png"
            
            # Create per-question heatmaps
            self.create_per_question_heatmaps(comprehensive_results, workflow_id)
            visualization_paths['hit_rate_heatmap'] = f"hit_rate_5_llm_heatmap_{workflow_id}.png"
            visualization_paths['faithfulness_heatmap'] = f"faithfulness_heatmap_{workflow_id}.png"
            visualization_paths['answer_relevancy_heatmap'] = f"answer_relevancy_heatmap_{workflow_id}.png"
            
            # Create metric comparison
            self.create_metric_comparison(evaluation_summary, workflow_id)
            visualization_paths['metric_comparison'] = f"metric_comparison_{workflow_id}.png"
            
            logger.info(f"All visualizations created for workflow {workflow_id}")
            return visualization_paths
            
        except Exception as e:
            logger.error(f"Error creating all visualizations: {str(e)}")
            raise