#!/home/bn-student/Dara/myenv/bin/python
"""
Workflow Data Cleanup Script

This script removes all workflow data from the system, including:
- Workflow results and status files
- Vector database data (collections and registries - keeps DB instances intact)
- Evaluation results and visualizations
- Fine-tuned models and checkpoints
- Uploaded files
- Fine-tuning job records
- Backup files

Usage:
    python cleanup_all_workflow_data.py [OPTIONS]

Options:
    --dry-run         Show what would be deleted without actually deleting
    --force           Skip confirmation prompt
    --verbose         Show detailed output
    --category CAT    Only clean specific category:
                        workflow    - Workflow results and status files
                        vector      - Vector database data (collections, registries)
                        evaluation  - Evaluation results and visualizations
                        finetuning  - Fine-tuned models and job records
                        uploads     - Uploaded files and processed data
                        cache       - Python cache and temporary files
                        all         - All of the above (default)
    --help            Show this help message

Examples:
    python cleanup_all_workflow_data.py --dry-run              # Preview deletions
    python cleanup_all_workflow_data.py --force                # Delete without confirmation
    python cleanup_all_workflow_data.py --category vector      # Only clean vector DBs
    python cleanup_all_workflow_data.py --dry-run --verbose    # Detailed preview
"""

import argparse
import glob
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional

import chromadb


# ANSI color codes
class Colors:
    RED = '\033[0;31m'
    GREEN = '\033[0;32m'
    YELLOW = '\033[1;33m'
    BLUE = '\033[0;34m'
    CYAN = '\033[0;36m'
    NC = '\033[0m'  # No Color


class WorkflowDataCleaner:
    """Cleans all workflow data from the system."""

    VALID_CATEGORIES = ['workflow', 'vector', 'evaluation', 'finetuning', 'uploads', 'cache', 'all']

    def __init__(self, dry_run: bool = False, verbose: bool = False):
        """
        Initialize the cleaner.

        Args:
            dry_run: If True, only report what would be deleted
            verbose: If True, show detailed output
        """
        self.dry_run = dry_run
        self.verbose = verbose

        # Get project root (two levels up: scripts -> AutoRAG -> Dara)
        self.script_dir = Path(__file__).parent.resolve()
        self.project_root = self.script_dir.parent.parent

        # Statistics
        self.stats = {
            'total_dirs_deleted': 0,
            'total_files_deleted': 0,
            'total_size_freed': 0,
        }

    # -------------------------------------------------------------------------
    # Helper Methods
    # -------------------------------------------------------------------------

    def print_header(self, message: str) -> None:
        """Print a header message."""
        print()
        print(f"{Colors.BLUE}{'=' * 79}{Colors.NC}")
        print(f"{Colors.BLUE}{message}{Colors.NC}")
        print(f"{Colors.BLUE}{'=' * 79}{Colors.NC}")

    def print_section(self, message: str) -> None:
        """Print a section message."""
        print()
        print(f"{Colors.CYAN}--- {message} ---{Colors.NC}")

    def print_info(self, message: str) -> None:
        """Print an info message."""
        print(f"{Colors.GREEN}[INFO]{Colors.NC} {message}")

    def print_warn(self, message: str) -> None:
        """Print a warning message."""
        print(f"{Colors.YELLOW}[WARN]{Colors.NC} {message}")

    def print_error(self, message: str) -> None:
        """Print an error message."""
        print(f"{Colors.RED}[ERROR]{Colors.NC} {message}")

    def print_dry_run(self, message: str) -> None:
        """Print a dry-run message."""
        print(f"{Colors.YELLOW}[DRY RUN]{Colors.NC} Would delete: {message}")

    def print_deleted(self, message: str) -> None:
        """Print a deleted message."""
        print(f"{Colors.GREEN}[DELETED]{Colors.NC} {message}")

    def get_size(self, path: Path) -> int:
        """
        Get the size of a file or directory in bytes.

        Args:
            path: Path to file or directory

        Returns:
            Size in bytes
        """
        if not path.exists():
            return 0

        try:
            if path.is_file():
                return path.stat().st_size
            elif path.is_dir():
                total = 0
                for item in path.rglob('*'):
                    if item.is_file():
                        try:
                            total += item.stat().st_size
                        except (OSError, PermissionError):
                            pass
                return total
        except (OSError, PermissionError):
            return 0

        return 0

    def bytes_to_human(self, size_bytes: int) -> str:
        """
        Convert bytes to human-readable format.

        Args:
            size_bytes: Size in bytes

        Returns:
            Human-readable size string
        """
        if size_bytes >= 1073741824:  # GB
            return f"{size_bytes / 1073741824:.2f} GB"
        elif size_bytes >= 1048576:  # MB
            return f"{size_bytes / 1048576:.2f} MB"
        elif size_bytes >= 1024:  # KB
            return f"{size_bytes / 1024:.2f} KB"
        else:
            return f"{size_bytes} bytes"

    def delete_path(self, path: Path, description: str) -> bool:
        """
        Delete a file or directory.

        Args:
            path: Path to delete
            description: Description of what is being deleted

        Returns:
            True if deleted or would be deleted, False otherwise
        """
        if not path.exists():
            if self.verbose:
                self.print_warn(f"{description} does not exist: {path}")
            return False

        size = self.get_size(path)
        size_human = self.bytes_to_human(size)

        if self.dry_run:
            self.print_dry_run(f"{description} ({size_human}): {path}")
            self.stats['total_size_freed'] += size
            return True
        else:
            try:
                if path.is_dir():
                    shutil.rmtree(path)
                    self.print_deleted(f"{description} ({size_human}): {path}")
                    self.stats['total_dirs_deleted'] += 1
                else:
                    path.unlink()
                    self.print_deleted(f"{description} ({size_human}): {path}")
                    self.stats['total_files_deleted'] += 1

                self.stats['total_size_freed'] += size
                return True
            except Exception as e:
                self.print_error(f"Error deleting {description} {path}: {e}")
                return False

    # -------------------------------------------------------------------------
    # Cleanup Methods
    # -------------------------------------------------------------------------

    def cleanup_workflow_results(self) -> None:
        """Clean workflow results directories."""
        self.print_section("Cleaning Workflow Results")

        paths = [
            (self.project_root / "AutoRAG" / "workflow_results", "Workflow results (AutoRAG)"),
            (self.project_root / "AutoRAG" / "results" / "workflow_status", "Workflow status files"),
            (self.project_root / "AutoRAG" / "results", "Results directory"),
            (self.project_root / "workflow_results", "Workflow results (root)"),
            (self.project_root / "app" / "backend" / "workflow_results", "Workflow results (app backend)"),
            (self.project_root / "app" / "backend" / "simple_workflow_results", "Simple workflow results"),
            (self.project_root / "AutoRAG" / "backend" / "workflow_results", "Backend workflow results"),
        ]

        for path, description in paths:
            self.delete_path(path, description)

    def clear_chromadb_collections(self, db_path: Path, description: str) -> bool:
        """
        Clear all collections from a ChromaDB instance without deleting the database.

        Args:
            db_path: Path to the ChromaDB directory
            description: Description of the database

        Returns:
            True if successful, False otherwise
        """
        if not db_path.exists():
            if self.verbose:
                self.print_warn(f"{description} does not exist: {db_path}")
            return False

        try:
            # Connect to ChromaDB
            client = chromadb.PersistentClient(path=str(db_path))
            collections = client.list_collections()

            if not collections:
                if self.verbose:
                    self.print_info(f"{description} has no collections to clear: {db_path}")
                return True

            collection_count = len(collections)

            if self.dry_run:
                self.print_dry_run(f"{collection_count} collections in {description}: {db_path}")
                for col in collections:
                    col_count = col.count()
                    self.print_dry_run(f"  - Collection '{col.name}' ({col_count} items)")
                return True
            else:
                # Delete all collections
                for col in collections:
                    col_name = col.name
                    col_count = col.count()
                    client.delete_collection(col_name)
                    self.print_deleted(f"Collection '{col_name}' ({col_count} items) from {description}")
                    self.stats['total_dirs_deleted'] += 1

                self.print_info(f"Cleared {collection_count} collections from {description}")
                return True

        except Exception as e:
            self.print_error(f"Error clearing collections in {description}: {e}")
            return False

    def clear_document_registry(self, registry_path: Path, description: str) -> bool:
        """
        Clear the document registry JSON file.

        Args:
            registry_path: Path to the document_registry.json file
            description: Description of the registry

        Returns:
            True if successful, False otherwise
        """
        if not registry_path.exists():
            if self.verbose:
                self.print_warn(f"{description} does not exist: {registry_path}")
            return False

        try:
            size = self.get_size(registry_path)
            size_human = self.bytes_to_human(size)

            if self.dry_run:
                self.print_dry_run(f"{description} ({size_human}): {registry_path}")
                self.stats['total_size_freed'] += size
                return True
            else:
                # Reset to empty registry structure
                empty_registry = {
                    "documents": {},
                    "document_hashes": {},
                    "global_collections": {}
                }
                with open(registry_path, 'w') as f:
                    json.dump(empty_registry, f, indent=2)

                self.print_deleted(f"{description} contents ({size_human}): {registry_path}")
                self.stats['total_files_deleted'] += 1
                self.stats['total_size_freed'] += size
                return True

        except Exception as e:
            self.print_error(f"Error clearing {description}: {e}")
            return False

    def cleanup_vector_databases(self) -> None:
        """Clear data from vector databases without deleting the database instances."""
        self.print_section("Cleaning Vector Database Data (ChromaDB)")

        # ChromaDB instances to clear
        chromadb_paths = [
            (self.project_root / "AutoRAG" / "simple_vector_db", "Simple vector DB"),
            (self.project_root / "AutoRAG" / "chroma", "ChromaDB directory"),
            (self.project_root / "AutoRAG" / "vectors", "Vectors directory"),
            (self.project_root / "AutoRAG" / "hybrid_vector_db" / "chromadb", "Hybrid vector DB"),
            (self.project_root / "AutoRAG" / "adaptive_vector_indexes" / "chromadb", "Adaptive vector indexes"),
            (self.project_root / "app" / "chroma", "App ChromaDB"),
            (self.project_root / "app" / "backend" / "simple_vector_db", "App backend vector DB"),
        ]

        # Clear collections from each ChromaDB instance
        for db_path, description in chromadb_paths:
            self.clear_chromadb_collections(db_path, description)

        # Document registries to clear
        registry_paths = [
            (self.project_root / "AutoRAG" / "simple_vector_db" / "document_registry.json", "Document registry (simple_vector_db)"),
            (self.project_root / "AutoRAG" / "chroma" / "document_metadata.json", "Document metadata (chroma)"),
        ]

        # Clear document registries
        for registry_path, description in registry_paths:
            self.clear_document_registry(registry_path, description)

        # Transaction backups - these can be deleted entirely
        backup_dirs = [
            (self.project_root / "AutoRAG" / "simple_vector_db" / "transaction_backups", "Transaction backups"),
        ]
        for backup_path, description in backup_dirs:
            if backup_path.exists():
                self.delete_path(backup_path, description)

        # Vector database backup directories (pattern matching) - these can be deleted entirely
        backup_pattern = self.project_root / "AutoRAG" / "simple_vector_db_backup*"
        for backup_dir in glob.glob(str(backup_pattern)):
            backup_path = Path(backup_dir)
            if backup_path.is_dir():
                self.delete_path(backup_path, "Vector DB backup")

    def cleanup_evaluation_results(self) -> None:
        """Clean evaluation results directories."""
        self.print_section("Cleaning Evaluation Results")

        paths = [
            (self.project_root / "AutoRAG" / "evaluation_results", "Evaluation results (AutoRAG)"),
            (self.project_root / "evaluation_results", "Evaluation results (root)"),
            (self.project_root / "AutoRAG" / "evaluation_visualizations", "Evaluation visualizations"),
        ]

        for path, description in paths:
            self.delete_path(path, description)

    def cleanup_finetuning(self) -> None:
        """Clean fine-tuning data."""
        self.print_section("Cleaning Fine-tuning Data")

        paths = [
            (self.project_root / "AutoRAG" / "fine_tuned_models", "Fine-tuned models"),
            (self.project_root / "AutoRAG" / "fine_tuning_jobs", "Fine-tuning jobs"),
        ]

        for path, description in paths:
            self.delete_path(path, description)

    def cleanup_uploads(self) -> None:
        """Clean uploaded files."""
        self.print_section("Cleaning Uploaded Files")

        paths = [
            (self.project_root / "AutoRAG" / "uploads", "Uploads (AutoRAG)"),
            (self.project_root / "app" / "uploads", "Uploads (app)"),
            (self.project_root / "app" / "backend" / "simple_uploads", "Simple uploads"),
            (self.project_root / "AutoRAG" / "data", "Data directory"),
        ]

        for path, description in paths:
            self.delete_path(path, description)

    def cleanup_cache_and_temp(self) -> None:
        """Clean cache and temporary files."""
        self.print_section("Cleaning Cache and Temporary Files")

        # Find and delete __pycache__ directories
        pycache_dirs = list(self.project_root.rglob("__pycache__"))
        pytest_cache_dirs = list(self.project_root.rglob(".pytest_cache"))

        cache_count = 0
        for cache_dir in pycache_dirs + pytest_cache_dirs:
            if cache_dir.is_dir():
                try:
                    if self.dry_run:
                        cache_count += 1
                    else:
                        shutil.rmtree(cache_dir)
                        cache_count += 1
                except Exception:
                    pass

        # Find and delete .pyc and .pyo files
        pyc_files = list(self.project_root.rglob("*.pyc"))
        pyo_files = list(self.project_root.rglob("*.pyo"))

        file_count = 0
        for pyc_file in pyc_files + pyo_files:
            if pyc_file.is_file():
                try:
                    if not self.dry_run:
                        pyc_file.unlink()
                    file_count += 1
                except Exception:
                    pass

        if self.dry_run:
            self.print_info(f"Would clean {cache_count} cache directories and {file_count} compiled Python files")
        else:
            self.print_info(f"Cleaned {cache_count} cache directories and {file_count} compiled Python files")

    def cleanup_monitoring_status(self) -> None:
        """Clean monitoring and status files."""
        self.print_section("Cleaning Monitoring and Status Files")

        monitoring_path = self.project_root / "AutoRAG" / "evaluation_results" / "monitoring"
        if monitoring_path.exists():
            self.delete_path(monitoring_path, "Monitoring status files")

    # -------------------------------------------------------------------------
    # Main Methods
    # -------------------------------------------------------------------------

    def run_cleanup(self, category: str = 'all') -> Dict:
        """
        Run the cleanup process.

        Args:
            category: Category to clean ('all' or specific category)

        Returns:
            Statistics dictionary
        """
        if self.dry_run:
            self.print_header("DRY RUN - No files will be deleted")

        cleanup_methods = {
            'workflow': self.cleanup_workflow_results,
            'vector': self.cleanup_vector_databases,
            'evaluation': self.cleanup_evaluation_results,
            'finetuning': self.cleanup_finetuning,
            'uploads': self.cleanup_uploads,
            'cache': self.cleanup_cache_and_temp,
        }

        if category == 'all':
            self.cleanup_workflow_results()
            self.cleanup_vector_databases()
            self.cleanup_evaluation_results()
            self.cleanup_finetuning()
            self.cleanup_uploads()
            self.cleanup_cache_and_temp()
            self.cleanup_monitoring_status()
        elif category in cleanup_methods:
            cleanup_methods[category]()
            if category == 'evaluation':
                self.cleanup_monitoring_status()
        else:
            self.print_error(f"Invalid category: {category}")
            self.print_info(f"Valid categories: {', '.join(self.VALID_CATEGORIES)}")
            sys.exit(1)

        return self.stats

    def print_summary(self) -> None:
        """Print the cleanup summary."""
        self.print_header("Cleanup Summary")
        print()

        if self.dry_run:
            print(f"{Colors.YELLOW}DRY RUN COMPLETE - No files were actually deleted{Colors.NC}")
            print()
            print("Run without --dry-run to actually delete the data.")
        else:
            print(f"{Colors.GREEN}CLEANUP COMPLETE{Colors.NC}")

        print()
        print(f"Total space freed: {self.bytes_to_human(self.stats['total_size_freed'])}")

        if not self.dry_run:
            print(f"Directories deleted: {self.stats['total_dirs_deleted']}")
            print(f"Files deleted: {self.stats['total_files_deleted']}")

        print()
        self.print_header("Done")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Remove all workflow data from the system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cleanup_all_workflow_data.py --dry-run              # Preview deletions
  python cleanup_all_workflow_data.py --force                # Delete without confirmation
  python cleanup_all_workflow_data.py --category vector      # Only clean vector DBs
  python cleanup_all_workflow_data.py --dry-run --verbose    # Detailed preview

Categories:
  workflow    - Workflow results and status files
  vector      - Vector database data (collections, registries, backups)
  evaluation  - Evaluation results and visualizations
  finetuning  - Fine-tuned models and job records
  uploads     - Uploaded files and processed data
  cache       - Python cache and temporary files
  all         - All of the above (default)
        """
    )

    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Show what would be deleted without actually deleting'
    )

    parser.add_argument(
        '--force',
        action='store_true',
        help='Skip confirmation prompt'
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Show detailed output'
    )

    parser.add_argument(
        '--category',
        type=str,
        default='all',
        choices=WorkflowDataCleaner.VALID_CATEGORIES,
        help='Only clean specific category (default: all)'
    )

    args = parser.parse_args()

    # Create cleaner instance
    cleaner = WorkflowDataCleaner(dry_run=args.dry_run, verbose=args.verbose)

    # Print header
    cleaner.print_header("Workflow Data Cleanup Script")
    print()
    print(f"Project Root: {cleaner.project_root}")
    print(f"Category: {args.category}")
    print(f"Dry Run: {args.dry_run}")
    print(f"Force: {args.force}")

    # Confirmation prompt (unless --force or --dry-run)
    if not args.force and not args.dry_run:
        print()
        print(f"{Colors.RED}{'=' * 79}{Colors.NC}")
        print(f"{Colors.RED}                              WARNING{Colors.NC}")
        print(f"{Colors.RED}{'=' * 79}{Colors.NC}")
        print()
        print("This script will DELETE the following workflow data:")
        print()

        category_descriptions = {
            'workflow': "  - All workflow results and status files",
            'vector': "  - All data in vector databases (collections, registries, backups)",
            'evaluation': "  - All evaluation results and visualizations",
            'finetuning': "  - All fine-tuned models and job records",
            'uploads': "  - All uploaded files and processed data",
            'cache': "  - All cache and temporary files",
        }

        if args.category == 'all':
            for desc in category_descriptions.values():
                print(desc)
        else:
            print(category_descriptions.get(args.category, f"  - {args.category} data"))

        print()
        print(f"{Colors.RED}This action CANNOT be undone!{Colors.NC}")
        print()
        print(f"{Colors.RED}{'=' * 79}{Colors.NC}")
        print()

        response = input("Are you sure you want to continue? Type 'yes' to confirm: ")
        if response.lower() != 'yes':
            print()
            cleaner.print_info("Operation cancelled.")
            sys.exit(0)

    # Run cleanup
    cleaner.run_cleanup(args.category)

    # Print summary
    cleaner.print_summary()


if __name__ == "__main__":
    main()
