"""Visualization tools for evaluation results - EXACTLY matching Jupyter notebook"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

logger = logging.getLogger(__name__)

class EvaluationVisualizer:
    """Creates visualizations for evaluation results matching Jupyter notebook exactly"""

    def __init__(self, results_dir: str = "evaluation_results"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)

        # Set up plotting style matching notebook
        plt.style.use('default')
        sns.set_palette("viridis")

        # Configure matplotlib for better reliability
        plt.rcParams['figure.max_open_warning'] = 10
        plt.rcParams['figure.dpi'] = 100
        plt.rcParams['savefig.dpi'] = 300
        plt.rcParams['agg.path.chunksize'] = 10000

        # Ensure all existing plots are closed
        plt.close('all')

    def _prepare_evaluation_dataframe(self, results: Dict[str, Any]) -> pd.DataFrame:
        """
        Prepare evaluation DataFrame exactly as in notebook
        Converts results into the format used by the notebook's run_evaluation_summary
        """
        evaluation_results = results.get("results", [])
        if not evaluation_results:
            return pd.DataFrame()

        evaluation_data = []
        for result in evaluation_results:
            metrics = result.get("metrics", {})

            # Create model name exactly as notebook does
            # Special handling for baseline_baseline model
            if result['embedding_model'] == "baseline_baseline":
                model_name = "baseline_baseline"  # Notebook format: just baseline_baseline
            else:
                model_name = f"{result['embedding_model']}_{result['chunking_method']}"
                if result.get('features'):
                    model_name += f"_{str(result['features'])}"
                else:
                    model_name += ""  # Baseline RAG has no suffix in notebook

            # Extract all notebook metrics
            eval_entry = {
                "model_name": model_name,

                # Notebook IR metrics (new)
                "accuracy@1": metrics.get("accuracy@1", 0.0),
                "accuracy@3": metrics.get("accuracy@3", 0.0),
                "accuracy@5": metrics.get("accuracy@5", 0.0),
                "accuracy@10": metrics.get("accuracy@10", 0.0),
                "precision@1": metrics.get("precision@1", 0.0),
                "precision@3": metrics.get("precision@3", 0.0),
                "precision@5": metrics.get("precision@5", 0.0),
                "precision@10": metrics.get("precision@10", 0.0),
                "recall@1": metrics.get("recall@1", 0.0),
                "recall@3": metrics.get("recall@3", 0.0),
                "recall@5": metrics.get("recall@5", 0.0),
                "recall@10": metrics.get("recall@10", 0.0),
                "ndcg@10": metrics.get("ndcg@10", 0.0),
                "mrr@10": metrics.get("mrr@10", 0.0),
                "map@100": metrics.get("map@100", 0.0),

                # Notebook evaluation metrics
                "hit_rate_5_llm": metrics.get("hit_rate_5", 0.0),  # Notebook uses hit_rate_5 as hit_rate_5_llm
                "answer_relevancy": metrics.get("answer_relevancy", 0.0),
                "faithfulness": metrics.get("faithfulness", 0.0),

                # Other metrics for compatibility
                "precision_10": metrics.get("precision_10", 0.0),
                "hit_rate_1": metrics.get("hit_rate_1", 0.0),
                "hit_rate_5": metrics.get("hit_rate_5", 0.0),
                "hit_rate_10": metrics.get("hit_rate_10", 0.0),
                "map_10": metrics.get("map_10", 0.0),
                "answer_similarity": metrics.get("answer_similarity", 0.0),
                "exact_match": metrics.get("exact_match", 0.0),
            }

            evaluation_data.append(eval_entry)

        return pd.DataFrame(evaluation_data)

    def create_main_heatmap(self, results: Dict[str, Any], workflow_id: str):
        """
        Create main heatmap EXACTLY as in notebook Cell 11
        Shows: hit_rate_5_llm, answer_relevancy, faithfulness, average_score
        """
        try:
            df = self._prepare_evaluation_dataframe(results)
            if df.empty:
                logger.warning("No evaluation results to visualize")
                return

            # Set model_name as index
            heatmap_data = df.set_index('model_name')

            # Select only the 4 key metrics shown in notebook
            # Notebook drops everything except: hit_rate_5_llm, answer_relevancy, faithfulness
            filtered_data = heatmap_data[['hit_rate_5_llm', 'answer_relevancy', 'faithfulness']].copy()

            # Calculate average_score as mean of these 3 metrics (notebook does .mean(axis=1))
            filtered_data['average_score'] = filtered_data.mean(axis=1)

            # Sort by average_score descending (notebook: sort_values(by='average_score', ascending=False))
            sorted_data = filtered_data.sort_values(by='average_score', ascending=False)

            # Reorder columns to match notebook: hit_rate_5_llm first
            reordered_data = sorted_data[['hit_rate_5_llm', 'answer_relevancy', 'faithfulness', 'average_score']]

            # Create heatmap with exact notebook parameters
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

            # Save heatmap in workflow-specific subdirectory
            viz_dir = self.results_dir / "visualizations" / workflow_id
            viz_dir.mkdir(parents=True, exist_ok=True)
            workflow_id_short = workflow_id[:8]
            heatmap_file = viz_dir / f"main_heatmap_{workflow_id_short}.png"
            plt.savefig(heatmap_file, dpi=300, bbox_inches='tight')
            plt.close('all')

            logger.info(f"Main heatmap saved to {heatmap_file}")

            # Also save CSV
            csv_file = viz_dir / f"main_heatmap_data_{workflow_id_short}.csv"
            reordered_data.to_csv(csv_file)

        except Exception as e:
            logger.error(f"Error creating main heatmap: {e}", exc_info=True)

    def create_per_query_heatmaps(self, results: Dict[str, Any], workflow_id: str):
        """
        Create per-query heatmaps EXACTLY as in notebook Cell 12
        Shows performance of each model on each individual query
        """
        try:
            # Prepare data structures for each metric
            # Format: {model_name: [scores for Q1, Q2, ..., QN]}
            hit_rate_5_llm_data = {}
            faithfulness_data = {}
            answer_relevancy_data = {}

            # Extract per-model per-query arrays from each combination result.
            # Notebook behavior: EXCLUDE baseline_baseline from per-query heatmaps.
            eval_results = results.get("results", [])
            if not eval_results:
                logger.warning("No evaluation results available for per-query heatmaps")
                return

            num_queries = 0
            for result in eval_results:
                if result['embedding_model'] == "baseline_baseline":
                    continue

                model_name = f"{result['embedding_model']}_{result['chunking_method']}"
                if result.get('features'):
                    model_name += f"_{str(result['features'])}"

                per_query_results = result.get("query_results", [])
                model_hit_rates = []
                model_faithfulness = []
                model_relevancy = []
                for query_result in per_query_results:
                    metrics = query_result.get("metrics", {})
                    model_hit_rates.append(metrics.get("hit_rate_5", 0.0))
                    model_faithfulness.append(metrics.get("faithfulness", 0.0))
                    model_relevancy.append(metrics.get("answer_relevancy", 0.0))

                num_queries = max(num_queries, len(model_hit_rates))
                hit_rate_5_llm_data[model_name] = model_hit_rates
                faithfulness_data[model_name] = model_faithfulness
                answer_relevancy_data[model_name] = model_relevancy

            if not hit_rate_5_llm_data:
                logger.warning("No non-baseline per-query results available for heatmaps")
                return

            if num_queries == 0:
                logger.warning("Per-query results are empty for all non-baseline models")
                return

            # Ensure equal-length arrays for DataFrame construction
            for model_name in hit_rate_5_llm_data:
                pad_size = num_queries - len(hit_rate_5_llm_data[model_name])
                if pad_size > 0:
                    hit_rate_5_llm_data[model_name].extend([0.0] * pad_size)
                    faithfulness_data[model_name].extend([0.0] * pad_size)
                    answer_relevancy_data[model_name].extend([0.0] * pad_size)

            # Create DataFrames exactly as notebook does
            # Notebook: precision_llm = pd.DataFrame({model_data['model_name']: model_data['each_hit_rate_5_llm']...})
            hit_rate_df = pd.DataFrame(hit_rate_5_llm_data)
            hit_rate_df.index = [f'Q{i+1}' for i in range(num_queries)]
            hit_rate_df['q-average'] = hit_rate_df.mean(axis=1)
            hit_rate_df.loc['e-average'] = hit_rate_df.mean()
            sorted_hit_rate = hit_rate_df.sort_values(by='q-average', ascending=False)

            faithfulness_df = pd.DataFrame(faithfulness_data)
            faithfulness_df.index = [f'Q{i+1}' for i in range(num_queries)]
            faithfulness_df['q-average'] = faithfulness_df.mean(axis=1)
            faithfulness_df.loc['e-average'] = faithfulness_df.mean()
            sorted_faithfulness = faithfulness_df.sort_values(by='q-average', ascending=False)

            answer_relevancy_df = pd.DataFrame(answer_relevancy_data)
            answer_relevancy_df.index = [f'Q{i+1}' for i in range(num_queries)]
            answer_relevancy_df['q-average'] = answer_relevancy_df.mean(axis=1)
            answer_relevancy_df.loc['e-average'] = answer_relevancy_df.mean()
            sorted_answer_relevancy = answer_relevancy_df.sort_values(by='q-average', ascending=False)

            # Create visualization subdirectory
            viz_dir = self.results_dir / "visualizations" / workflow_id
            viz_dir.mkdir(parents=True, exist_ok=True)
            workflow_id_short = workflow_id[:8]

            # Create heatmaps with exact notebook parameters
            # Hit Rate 5 LLM
            plt.figure(figsize=(16, 16))
            sns.heatmap(sorted_hit_rate, annot=True, cmap='viridis', linewidths=0.5, annot_kws={"size": 11})
            plt.xticks(rotation=75, ha='right', fontsize=12)
            plt.yticks(rotation=0, ha='right', fontsize=12)
            plt.title('Hit Rate 5 LLM Heatmap Across Embedding Models Sorted by Average', pad=20)
            plt.tight_layout()
            hit_rate_file = viz_dir / f"per_query_hit_rate_5_llm_{workflow_id_short}.png"
            plt.savefig(hit_rate_file, dpi=300, bbox_inches='tight')
            plt.close('all')
            logger.info(f"Per-query hit rate heatmap saved to {hit_rate_file}")

            # Faithfulness
            plt.figure(figsize=(16, 16))
            sns.heatmap(sorted_faithfulness, annot=True, cmap='viridis', linewidths=0.5, annot_kws={"size": 11})
            plt.xticks(rotation=75, ha='right', fontsize=12)
            plt.yticks(rotation=0, ha='right', fontsize=12)
            plt.title('Faithfulness Heatmap Across Embedding Models Sorted by Average', pad=20)
            plt.tight_layout()
            faithfulness_file = viz_dir / f"per_query_faithfulness_{workflow_id_short}.png"
            plt.savefig(faithfulness_file, dpi=300, bbox_inches='tight')
            plt.close('all')
            logger.info(f"Per-query faithfulness heatmap saved to {faithfulness_file}")

            # Answer Relevancy
            plt.figure(figsize=(16, 16))
            sns.heatmap(sorted_answer_relevancy, annot=True, cmap='viridis', linewidths=0.5, annot_kws={"size": 11})
            plt.xticks(rotation=75, ha='right', fontsize=12)
            plt.yticks(rotation=0, ha='right', fontsize=12)
            plt.title('Answer Relevancy Heatmap Across Embedding Models Sorted by Average', pad=20)
            plt.tight_layout()
            answer_relevancy_file = viz_dir / f"per_query_answer_relevancy_{workflow_id_short}.png"
            plt.savefig(answer_relevancy_file, dpi=300, bbox_inches='tight')
            plt.close('all')
            logger.info(f"Per-query answer relevancy heatmap saved to {answer_relevancy_file}")

        except Exception as e:
            logger.error(f"Error creating per-query heatmaps: {e}", exc_info=True)

    def create_correlation_matrix(self, results: Dict[str, Any], workflow_id: str):
        """
        Create correlation matrix EXACTLY as in notebook Cell 13
        """
        try:
            df = self._prepare_evaluation_dataframe(results)
            if df.empty:
                logger.warning("No evaluation results for correlation matrix")
                return

            # Set model_name as index and prepare data
            heatmap_data = df.set_index('model_name')

            # Select the 3 key metrics (notebook filters to these)
            filtered_data = heatmap_data[['hit_rate_5_llm', 'answer_relevancy', 'faithfulness']].copy()

            # Drop baseline if exists (notebook: correlation_df.drop('baseline_baseline'))
            if 'baseline_baseline' in filtered_data.index:
                correlation_df = filtered_data.drop('baseline_baseline')
            else:
                correlation_df = filtered_data

            # Calculate correlation matrix
            correlation_matrix = correlation_df.corr()

            # Create correlation heatmap with exact notebook parameters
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

            # Save correlation matrix in workflow-specific subdirectory
            viz_dir = self.results_dir / "visualizations" / workflow_id
            viz_dir.mkdir(parents=True, exist_ok=True)
            workflow_id_short = workflow_id[:8]
            corr_file = viz_dir / f"correlation_matrix_{workflow_id_short}.png"
            plt.savefig(corr_file, dpi=300, bbox_inches='tight')
            plt.close('all')

            logger.info(f"Correlation matrix saved to {corr_file}")

            # Save correlation data as CSV
            csv_file = viz_dir / f"correlation_data_{workflow_id_short}.csv"
            correlation_matrix.to_csv(csv_file)

        except Exception as e:
            logger.error(f"Error creating correlation matrix: {e}", exc_info=True)

    def create_summary_report(self, results: Dict[str, Any], workflow_id: str):
        """Create a summary report with key statistics including ALL notebook metrics"""
        try:
            summary = results.get("summary", {})
            if not summary:
                logger.warning("No summary data available")
                return

            # Create summary text
            report_lines = [
                f"# Evaluation Summary Report - Workflow {workflow_id}",
                f"Generated: {results.get('evaluation_timestamp', 'Unknown')}",
                "",
                "## Overall Statistics",
                f"- Total combinations evaluated: {summary.get('total_combinations', 0)}",
                f"- Successful evaluations: {summary.get('successful_evaluations', 0)}",
                "",
                "## Jupyter Notebook IR Metrics (Average Scores)",
                f"- NDCG@10 (PRIMARY): {summary.get('overall_averages', {}).get('ndcg@10', 0):.4f}",
                f"- MRR@10: {summary.get('overall_averages', {}).get('mrr@10', 0):.4f}",
                f"- MAP@100: {summary.get('overall_averages', {}).get('map@100', 0):.4f}",
                f"- Accuracy@1: {summary.get('overall_averages', {}).get('accuracy@1', 0):.4f}",
                f"- Accuracy@3: {summary.get('overall_averages', {}).get('accuracy@3', 0):.4f}",
                f"- Accuracy@5: {summary.get('overall_averages', {}).get('accuracy@5', 0):.4f}",
                f"- Accuracy@10: {summary.get('overall_averages', {}).get('accuracy@10', 0):.4f}",
                f"- Precision@10: {summary.get('overall_averages', {}).get('precision@10', 0):.4f}",
                f"- Recall@10: {summary.get('overall_averages', {}).get('recall@10', 0):.4f}",
                "",
                "## RAG Evaluation Metrics (Average Scores)",
                f"- Hit Rate @ 5: {summary.get('overall_averages', {}).get('hit_rate_5', 0):.3f}",
                f"- Answer Relevancy: {summary.get('overall_averages', {}).get('answer_relevancy', 0):.3f}",
                f"- Faithfulness: {summary.get('overall_averages', {}).get('faithfulness', 0):.3f}",
                f"- Overall Average: {summary.get('overall_averages', {}).get('average_score', 0):.3f}",
                "",
                "## Top Performing Configurations (by Average Score)"
            ]

            # Add top configurations
            evaluation_results = results.get("results", [])
            if evaluation_results:
                # Sort by average score
                sorted_results = sorted(evaluation_results,
                                      key=lambda x: x.get("metrics", {}).get("average_score", 0),
                                      reverse=True)

                for i, result in enumerate(sorted_results[:10]):  # Top 10
                    metrics = result.get("metrics", {})
                    model_name = f"{result['embedding_model']}_{result['chunking_method']}"
                    if result.get('features'):
                        model_name += f"_{str(result['features'])}"

                    report_lines.extend([
                        f"{i+1}. {model_name}",
                        f"   - Average Score: {metrics.get('average_score', 0):.3f}",
                        f"   - NDCG@10: {metrics.get('ndcg@10', 0):.4f}",
                        f"   - Hit Rate @ 5: {metrics.get('hit_rate_5', 0):.3f}",
                        f"   - Answer Relevancy: {metrics.get('answer_relevancy', 0):.3f}",
                        f"   - Faithfulness: {metrics.get('faithfulness', 0):.3f}",
                        ""
                    ])

            # Save report in workflow-specific subdirectory
            viz_dir = self.results_dir / "visualizations" / workflow_id
            viz_dir.mkdir(parents=True, exist_ok=True)
            workflow_id_short = workflow_id[:8]
            report_file = viz_dir / f"summary_report_{workflow_id_short}.md"
            with open(report_file, 'w') as f:
                f.write('\n'.join(report_lines))

            logger.info(f"Summary report saved to {report_file}")

        except Exception as e:
            logger.error(f"Error creating summary report: {e}", exc_info=True)

    def visualize_evaluation_results(self, workflow_id: str):
        """Create ALL visualizations for a workflow - matching Jupyter notebook exactly"""
        try:
            # Load evaluation results
            results_file = self.results_dir / f"evaluation_{workflow_id}.json"
            if not results_file.exists():
                logger.warning(f"No evaluation results found for workflow {workflow_id}")
                return

            with open(results_file, 'r') as f:
                results = json.load(f)

            # Create all visualizations matching notebook
            logger.info("Creating main heatmap (Cell 11 equivalent)...")
            self.create_main_heatmap(results, workflow_id)

            logger.info("Creating per-query heatmaps (Cell 12 equivalent)...")
            self.create_per_query_heatmaps(results, workflow_id)

            logger.info("Creating correlation matrix (Cell 13 equivalent)...")
            self.create_correlation_matrix(results, workflow_id)

            logger.info("Creating summary report...")
            self.create_summary_report(results, workflow_id)

            logger.info(f"All visualizations created for workflow {workflow_id} (matching Jupyter notebook)")

        except Exception as e:
            logger.error(f"Error creating visualizations: {e}", exc_info=True)
