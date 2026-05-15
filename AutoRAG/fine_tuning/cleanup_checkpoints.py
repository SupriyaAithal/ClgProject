"""
Checkpoint Cleanup Utility

Utility script to clean up intermediate checkpoints from fine-tuning jobs
to free up disk space. This can be run manually or integrated into workflows.
"""

import os
import shutil
import logging
from pathlib import Path
from typing import List, Tuple
import argparse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_directory_size(directory: Path) -> int:
    """
    Calculate total size of directory in bytes.

    Args:
        directory: Path to directory

    Returns:
        Total size in bytes
    """
    total_size = 0
    try:
        for entry in directory.rglob('*'):
            if entry.is_file():
                total_size += entry.stat().st_size
    except Exception as e:
        logger.warning(f"Error calculating size for {directory}: {e}")
    return total_size


def find_checkpoints(base_dir: str = "./fine_tuned_models") -> List[Tuple[Path, int]]:
    """
    Find all checkpoint directories in the base directory.

    Args:
        base_dir: Base directory to search

    Returns:
        List of tuples (checkpoint_path, size_in_bytes)
    """
    base_path = Path(base_dir)
    if not base_path.exists():
        logger.warning(f"Directory does not exist: {base_dir}")
        return []

    checkpoints = []

    # Search for checkpoint directories recursively
    for checkpoint_dir in base_path.rglob('checkpoint-*'):
        if checkpoint_dir.is_dir():
            size = get_directory_size(checkpoint_dir)
            checkpoints.append((checkpoint_dir, size))

    return checkpoints


def cleanup_checkpoints(
    base_dir: str = "./fine_tuned_models",
    keep_best: bool = True,
    dry_run: bool = False
) -> Tuple[int, int]:
    """
    Clean up intermediate checkpoints to free disk space.

    Args:
        base_dir: Base directory containing fine-tuned models
        keep_best: Whether to keep best_model directories
        dry_run: If True, only show what would be deleted

    Returns:
        Tuple of (number_of_directories_removed, total_bytes_freed)
    """
    logger.info(f"Scanning for checkpoints in: {base_dir}")

    checkpoints = find_checkpoints(base_dir)

    if not checkpoints:
        logger.info("No checkpoints found")
        return 0, 0

    logger.info(f"Found {len(checkpoints)} checkpoint directories")

    total_freed = 0
    removed_count = 0

    for checkpoint_path, size in checkpoints:
        # Skip best_model directories if keep_best is True
        if keep_best and 'best_model' in checkpoint_path.name:
            logger.info(f"Keeping best model: {checkpoint_path}")
            continue

        size_mb = size / (1024 * 1024)

        if dry_run:
            logger.info(f"[DRY RUN] Would remove: {checkpoint_path} ({size_mb:.2f} MB)")
        else:
            try:
                shutil.rmtree(checkpoint_path)
                logger.info(f"Removed: {checkpoint_path} ({size_mb:.2f} MB)")
                total_freed += size
                removed_count += 1
            except Exception as e:
                logger.error(f"Failed to remove {checkpoint_path}: {e}")

    total_freed_mb = total_freed / (1024 * 1024)
    total_freed_gb = total_freed / (1024 * 1024 * 1024)

    if dry_run:
        logger.info(f"\n[DRY RUN] Would remove {removed_count} directories, freeing {total_freed_gb:.2f} GB")
    else:
        logger.info(f"\nRemoved {removed_count} directories, freed {total_freed_gb:.2f} GB")

    return removed_count, total_freed


def show_disk_usage(base_dir: str = "./fine_tuned_models"):
    """
    Show disk usage statistics for fine-tuned models.

    Args:
        base_dir: Base directory to analyze
    """
    base_path = Path(base_dir)
    if not base_path.exists():
        logger.warning(f"Directory does not exist: {base_dir}")
        return

    logger.info(f"\nDisk usage for: {base_dir}")
    logger.info("=" * 60)

    # Get total size
    total_size = get_directory_size(base_path)
    total_gb = total_size / (1024 * 1024 * 1024)
    logger.info(f"Total size: {total_gb:.2f} GB")

    # Get checkpoint sizes
    checkpoints = find_checkpoints(base_dir)
    if checkpoints:
        checkpoint_size = sum(size for _, size in checkpoints)
        checkpoint_gb = checkpoint_size / (1024 * 1024 * 1024)
        logger.info(f"Checkpoint size: {checkpoint_gb:.2f} GB ({len(checkpoints)} directories)")
        logger.info(f"Potential savings: {checkpoint_gb:.2f} GB")

    # Show available disk space
    disk_usage = shutil.disk_usage(base_path)
    available_gb = disk_usage.free / (1024 * 1024 * 1024)
    total_disk_gb = disk_usage.total / (1024 * 1024 * 1024)
    used_percent = (disk_usage.used / disk_usage.total) * 100

    logger.info(f"\nSystem disk space:")
    logger.info(f"  Total: {total_disk_gb:.2f} GB")
    logger.info(f"  Available: {available_gb:.2f} GB")
    logger.info(f"  Used: {used_percent:.1f}%")


def main():
    """Main entry point for cleanup utility"""
    parser = argparse.ArgumentParser(
        description="Clean up fine-tuning checkpoints to free disk space"
    )
    parser.add_argument(
        '--base-dir',
        type=str,
        default='./fine_tuned_models',
        help='Base directory containing fine-tuned models'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Show what would be deleted without actually deleting'
    )
    parser.add_argument(
        '--keep-best',
        action='store_true',
        default=True,
        help='Keep best_model directories (default: True)'
    )
    parser.add_argument(
        '--show-usage',
        action='store_true',
        help='Show disk usage statistics only'
    )

    args = parser.parse_args()

    if args.show_usage:
        show_disk_usage(args.base_dir)
    else:
        cleanup_checkpoints(
            base_dir=args.base_dir,
            keep_best=args.keep_best,
            dry_run=args.dry_run
        )


if __name__ == '__main__':
    main()
