#!/usr/bin/env python3
"""
Script to wipe out all evaluation data for a given workflow ID.

This includes:
- Evaluation results (JSON files, cache directories)
- Visualizations (PNG, CSV, MD files)
- Fine-tuned models (model directories)
- Deployment registry entries
- All related evaluation artifacts

Usage:
    python wipe_evaluation_data.py <workflow_id> [--dry-run]
"""

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EvaluationDataWiper:
    """Wipes all evaluation data for a given workflow ID"""
    
    def __init__(self, workflow_id: str, dry_run: bool = False):
        """
        Initialize the wiper.
        
        Args:
            workflow_id: The workflow ID to wipe evaluation data for
            dry_run: If True, only report what would be deleted without actually deleting
        """
        self.workflow_id = workflow_id
        self.dry_run = dry_run
        self.base_dir = Path(__file__).parent
        self.stats = {
            'evaluation_results_dir_deleted': False,
            'evaluation_results_json_deleted': False,
            'visualizations_deleted': False,
            'fine_tuned_models_deleted': [],
            'registry_entries_removed': 0,
            'simple_workflow_results_deleted': False,
            'total_size_freed_mb': 0
        }
    
    def _get_size_mb(self, path: Path) -> float:
        """Calculate total size of a file or directory in MB"""
        try:
            if path.is_file():
                return path.stat().st_size / (1024 * 1024)
            elif path.is_dir():
                total = 0
                for item in path.rglob('*'):
                    if item.is_file():
                        total += item.stat().st_size
                return total / (1024 * 1024)
            return 0
        except Exception as e:
            logger.warning(f"Could not calculate size for {path}: {e}")
            return 0
    
    def _delete_path(self, path: Path, description: str) -> bool:
        """
        Delete a file or directory.
        
        Args:
            path: Path to delete
            description: Description of what is being deleted
            
        Returns:
            True if deleted or would be deleted, False otherwise
        """
        if not path.exists():
            logger.debug(f"  {description}: Does not exist - skipping")
            return False
        
        size_mb = self._get_size_mb(path)
        self.stats['total_size_freed_mb'] += size_mb
        
        if self.dry_run:
            logger.info(f"  [DRY RUN] Would delete {description}: {path} ({size_mb:.2f} MB)")
            return True
        else:
            try:
                if path.is_dir():
                    shutil.rmtree(path)
                    logger.info(f"  Deleted directory {description}: {path} ({size_mb:.2f} MB)")
                else:
                    path.unlink()
                    logger.info(f"  Deleted file {description}: {path} ({size_mb:.2f} MB)")
                return True
            except Exception as e:
                logger.error(f"  Error deleting {description} {path}: {e}")
                return False
    
    def wipe_evaluation_results_directory(self) -> bool:
        """Wipe the evaluation results directory for this workflow"""
        eval_results_dir = self.base_dir / "evaluation_results" / self.workflow_id
        
        if not eval_results_dir.exists():
            logger.info("  Evaluation results directory does not exist")
            return False
        
        deleted = self._delete_path(eval_results_dir, "Evaluation results directory")
        if deleted:
            self.stats['evaluation_results_dir_deleted'] = True
        return deleted
    
    def wipe_evaluation_results_json(self) -> bool:
        """Wipe the evaluation results JSON file"""
        eval_results_file = self.base_dir / "evaluation_results" / f"evaluation_{self.workflow_id}.json"
        
        if not eval_results_file.exists():
            logger.info("  Evaluation results JSON file does not exist")
            return False
        
        deleted = self._delete_path(eval_results_file, "Evaluation results JSON")
        if deleted:
            self.stats['evaluation_results_json_deleted'] = True
        return deleted
    
    def wipe_visualizations(self) -> bool:
        """Wipe visualization files and directory for this workflow"""
        viz_dir = self.base_dir / "evaluation_results" / "visualizations" / self.workflow_id
        
        if not viz_dir.exists():
            logger.info("  Visualizations directory does not exist")
            return False
        
        deleted = self._delete_path(viz_dir, "Visualizations directory")
        if deleted:
            self.stats['visualizations_deleted'] = True
        return deleted
    
    def wipe_fine_tuned_models(self) -> List[str]:
        """
        Wipe fine-tuned model directories for this workflow.
        
        Returns:
            List of deleted model directory names
        """
        fine_tuned_dir = self.base_dir / "fine_tuned_models"
        
        if not fine_tuned_dir.exists():
            logger.info("  Fine-tuned models directory does not exist")
            return []
        
        deleted_models = []
        
        # Find all directories that start with the workflow_id
        for item in fine_tuned_dir.iterdir():
            if item.is_dir() and item.name.startswith(f"{self.workflow_id}_"):
                deleted = self._delete_path(item, f"Fine-tuned model directory: {item.name}")
                if deleted:
                    deleted_models.append(item.name)
                    self.stats['fine_tuned_models_deleted'].append(item.name)
        
        if not deleted_models:
            logger.info("  No fine-tuned model directories found for this workflow")
        
        return deleted_models
    
    def update_deployment_registry(self) -> int:
        """
        Remove entries for this workflow from the deployment registry.
        
        Returns:
            Number of entries removed
        """
        registry_path = self.base_dir / "fine_tuned_models" / "deployment_registry.json"
        
        if not registry_path.exists():
            logger.info("  Deployment registry does not exist")
            return 0
        
        try:
            # Load registry
            with open(registry_path, 'r') as f:
                registry = json.load(f)
            
            # Find entries to remove
            entries_to_remove = [
                key for key, entry in registry.items()
                if entry.get('workflow_id') == self.workflow_id
            ]
            
            if not entries_to_remove:
                logger.info("  No registry entries found for this workflow")
                return 0
            
            if self.dry_run:
                logger.info(f"  [DRY RUN] Would remove {len(entries_to_remove)} entries from deployment registry:")
                for key in entries_to_remove:
                    logger.info(f"    - {key}: {registry[key].get('base_model')}")
                self.stats['registry_entries_removed'] = len(entries_to_remove)
                return len(entries_to_remove)
            
            # Remove entries
            for key in entries_to_remove:
                del registry[key]
                logger.info(f"  Removed registry entry: {key}")
            
            # Save updated registry
            with open(registry_path, 'w') as f:
                json.dump(registry, f, indent=2)
            
            self.stats['registry_entries_removed'] = len(entries_to_remove)
            logger.info(f"  Updated deployment registry: removed {len(entries_to_remove)} entries")
            return len(entries_to_remove)
            
        except json.JSONDecodeError as e:
            logger.error(f"  Error reading deployment registry (corrupted JSON): {e}")
            return 0
        except Exception as e:
            logger.error(f"  Error updating deployment registry: {e}")
            return 0
    
    def wipe_simple_workflow_results(self) -> bool:
        """Wipe evaluation results from simple_workflow_results directory"""
        simple_eval_file = self.base_dir / "simple_workflow_results" / "evaluations" / f"{self.workflow_id}.json"
        
        # Also check if simple_workflow_results exists at all
        if not simple_eval_file.parent.exists():
            logger.info("  Simple workflow results directory does not exist")
            return False
        
        if not simple_eval_file.exists():
            logger.info("  Simple workflow results evaluation file does not exist")
            return False
        
        deleted = self._delete_path(simple_eval_file, "Simple workflow results evaluation")
        if deleted:
            self.stats['simple_workflow_results_deleted'] = True
        return deleted
    
    def wipe_all(self) -> Dict:
        """
        Wipe all evaluation data for the workflow.
        
        Returns:
            Dictionary with statistics about what was deleted
        """
        logger.info(f"{'=' * 80}")
        if self.dry_run:
            logger.info(f"DRY RUN: Would wipe evaluation data for workflow: {self.workflow_id}")
        else:
            logger.info(f"Wiping evaluation data for workflow: {self.workflow_id}")
        logger.info(f"{'=' * 80}\n")
        
        # Wipe evaluation results directory
        logger.info("1. Wiping evaluation results directory...")
        self.wipe_evaluation_results_directory()
        
        # Wipe evaluation results JSON file
        logger.info("\n2. Wiping evaluation results JSON file...")
        self.wipe_evaluation_results_json()
        
        # Wipe visualizations
        logger.info("\n3. Wiping visualizations...")
        self.wipe_visualizations()
        
        # Wipe fine-tuned models
        logger.info("\n4. Wiping fine-tuned models...")
        deleted_models = self.wipe_fine_tuned_models()
        
        # Update deployment registry
        logger.info("\n5. Updating deployment registry...")
        self.update_deployment_registry()
        
        # Wipe simple workflow results
        logger.info("\n6. Wiping simple workflow results...")
        self.wipe_simple_workflow_results()
        
        # Print summary
        logger.info(f"\n{'=' * 80}")
        logger.info("CLEANUP SUMMARY")
        logger.info(f"{'=' * 80}")
        logger.info(f"Workflow ID: {self.workflow_id}")
        logger.info(f"Dry run: {self.dry_run}")
        logger.info(f"\nItems deleted:")
        logger.info(f"  - Evaluation results directory: {self.stats['evaluation_results_dir_deleted']}")
        logger.info(f"  - Evaluation results JSON: {self.stats['evaluation_results_json_deleted']}")
        logger.info(f"  - Visualizations: {self.stats['visualizations_deleted']}")
        logger.info(f"  - Fine-tuned models: {len(self.stats['fine_tuned_models_deleted'])}")
        for model in self.stats['fine_tuned_models_deleted']:
            logger.info(f"    * {model}")
        logger.info(f"  - Registry entries removed: {self.stats['registry_entries_removed']}")
        logger.info(f"  - Simple workflow results: {self.stats['simple_workflow_results_deleted']}")
        logger.info(f"\nTotal size freed: {self.stats['total_size_freed_mb']:.2f} MB")
        logger.info(f"{'=' * 80}\n")
        
        return self.stats


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Wipe all evaluation data for a given workflow ID",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Dry run to see what would be deleted
  python wipe_evaluation_data.py 6b5e5524-0acc-4f8a-8aec-48192c2bdd19 --dry-run
  
  # Actually delete all evaluation data
  python wipe_evaluation_data.py 6b5e5524-0acc-4f8a-8aec-48192c2bdd19
        """
    )
    
    parser.add_argument(
        'workflow_id',
        type=str,
        help='Workflow ID to wipe evaluation data for'
    )
    
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Show what would be deleted without actually deleting'
    )
    
    args = parser.parse_args()
    
    # Confirm before actual deletion (unless dry-run)
    if not args.dry_run:
        print(f"\n{'!' * 80}")
        print(f"WARNING: This will DELETE ALL evaluation data for workflow: {args.workflow_id}")
        print(f"{'!' * 80}")
        print("\nThis includes:")
        print("  - All evaluation results (JSON files, cache directories)")
        print("  - All visualizations (PNG, CSV, MD files)")
        print("  - All fine-tuned models")
        print("  - Deployment registry entries")
        print("  - All related evaluation artifacts")
        print("\nThis action CANNOT be undone!")
        print(f"\n{'!' * 80}\n")
        
        response = input("Are you sure you want to continue? (yes/no): ")
        if response.lower() != 'yes':
            print("Operation cancelled.")
            return
    
    # Perform cleanup
    wiper = EvaluationDataWiper(args.workflow_id, dry_run=args.dry_run)
    stats = wiper.wipe_all()
    
    if args.dry_run:
        print("\n✅ Dry run completed. No data was actually deleted.")
        print("   Run without --dry-run to actually delete the data.")
    else:
        print("\n✅ Cleanup completed successfully!")


if __name__ == "__main__":
    main()

