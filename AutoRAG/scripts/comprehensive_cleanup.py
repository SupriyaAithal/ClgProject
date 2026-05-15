#!/usr/bin/env python3
"""
Comprehensive cleanup script for AutoRAG
Wipes ALL workflow data, documents, and results including ChromaDB collections
"""

import json
import shutil
import logging
from pathlib import Path
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

try:
    import chromadb
    CHROMADB_AVAILABLE = True
except ImportError:
    logger.warning("ChromaDB not available - will skip collection cleanup")
    CHROMADB_AVAILABLE = False


def backup_registry(registry_path: Path, backup_dir: Path):
    """Backup a registry file before wiping"""
    if registry_path.exists():
        backup_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = backup_dir / f"{registry_path.stem}_backup_{timestamp}.json"
        shutil.copy2(registry_path, backup_path)
        logger.info(f"Backed up {registry_path} to {backup_path}")
        return backup_path
    return None


def clean_directory(directory: Path, description: str, delete_dir: bool = False):
    """Clean a directory, optionally deleting it completely"""
    if not directory.exists():
        logger.info(f"  {description}: Directory does not exist - skipping")
        return 0
    
    count = 0
    if delete_dir:
        # Delete the entire directory
        try:
            shutil.rmtree(directory)
            logger.info(f"  {description}: Deleted entire directory")
            directory.mkdir(parents=True, exist_ok=True)
            logger.info(f"  {description}: Recreated empty directory")
            return 1
        except Exception as e:
            logger.error(f"  {description}: Error deleting directory: {e}")
            return 0
    else:
        # Delete contents but keep directory
        try:
            for item in directory.iterdir():
                if item.is_dir():
                    shutil.rmtree(item)
                    count += 1
                else:
                    item.unlink()
                    count += 1
            logger.info(f"  {description}: Deleted {count} items")
            return count
        except Exception as e:
            logger.error(f"  {description}: Error cleaning directory: {e}")
            return 0


def reset_json_file(file_path: Path, default_content: dict, description: str):
    """Reset a JSON file to default content"""
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(default_content, f, indent=2)
        logger.info(f"  {description}: Reset to default")
        return True
    except Exception as e:
        logger.error(f"  {description}: Error resetting: {e}")
        return False


def cleanup_chromadb_collections(vector_db_path: Path):
    """Clean up all documents from global ChromaDB collections"""
    if not CHROMADB_AVAILABLE:
        logger.warning("  ChromaDB not available - skipping collection cleanup")
        return {
            'collections_cleaned': 0,
            'documents_deleted': 0,
            'errors': []
        }
    
    stats = {
        'collections_cleaned': 0,
        'documents_deleted': 0,
        'errors': []
    }
    
    # Global collection names
    global_collections = [
        f"{base}_{chunk}"
        for base in ['pubmedbert', 'bge_large', 'gte_large', 'med_gte_hybrid']
        for chunk in ['recursive', 'semantic', 'propositional']
    ]
    
    try:
        # Connect to ChromaDB
        client = chromadb.PersistentClient(path=str(vector_db_path))
        logger.info(f"  Connected to ChromaDB at {vector_db_path}")
        
        # List all collections
        try:
            all_collections = client.list_collections()
            logger.info(f"  Found {len(all_collections)} collections")
            
            for collection in all_collections:
                collection_name = collection.name
                logger.info(f"  Processing collection: {collection_name}")
                
                try:
                    # Get the collection
                    coll = client.get_collection(collection_name)
                    
                    # Get all document IDs
                    all_docs = coll.get()
                    doc_count = len(all_docs['ids']) if all_docs and 'ids' in all_docs else 0
                    
                    if doc_count > 0:
                        logger.info(f"    Found {doc_count} documents")
                        
                        # Delete all documents
                        if all_docs['ids']:
                            coll.delete(ids=all_docs['ids'])
                            stats['documents_deleted'] += doc_count
                            logger.info(f"    Deleted {doc_count} documents")
                    else:
                        logger.info(f"    Collection is empty")
                    
                    stats['collections_cleaned'] += 1
                    
                except Exception as e:
                    error_msg = f"Error cleaning collection {collection_name}: {e}"
                    logger.error(f"    {error_msg}")
                    stats['errors'].append(error_msg)
        
        except Exception as e:
            error_msg = f"Error listing collections: {e}"
            logger.error(f"  {error_msg}")
            stats['errors'].append(error_msg)
    
    except Exception as e:
        error_msg = f"Error connecting to ChromaDB: {e}"
        logger.error(f"  {error_msg}")
        stats['errors'].append(error_msg)
    
    return stats


def comprehensive_cleanup():
    """Perform comprehensive cleanup of all workflow data"""
    logger.info("=" * 80)
    logger.info("COMPREHENSIVE CLEANUP - AutoRAG")
    logger.info("=" * 80)
    
    base_dir = Path(__file__).parent
    backup_dir = base_dir / "cleanup_backups" / datetime.now().strftime("%Y%m%d_%H%M%S")
    
    stats = {
        'workflow_results_cleaned': 0,
        'uploads_cleaned': 0,
        'evaluation_results_cleaned': 0,
        'synthetic_datasets_cleaned': 0,
        'vector_db_reset': False,
        'chromadb_collections_cleaned': 0,
        'chromadb_documents_deleted': 0,
        'registries_reset': 0,
        'total_files_deleted': 0,
    }
    
    logger.info("\n1. Backing up registries and status files...")
    # Backup important registry files
    registries = [
        base_dir / "workflow_results" / "workflow_status.json",
        base_dir / "simple_vector_db" / "document_registry.json",
    ]
    
    for registry in registries:
        if registry.exists():
            backup_registry(registry, backup_dir)
    
    logger.info("\n2. Cleaning workflow results (including synthetic datasets)...")
    workflow_results_dir = base_dir / "workflow_results"
    if workflow_results_dir.exists():
        # Get all workflow directories
        workflow_dirs = [d for d in workflow_results_dir.iterdir() if d.is_dir()]
        logger.info(f"  Found {len(workflow_dirs)} workflow directories")
        
        for workflow_dir in workflow_dirs:
            logger.info(f"  Deleting workflow: {workflow_dir.name}")
            
            # Explicitly log synthetic dataset deletion
            synthetic_dir = workflow_dir / "synthetic_dataset"
            if synthetic_dir.exists():
                synthetic_files = list(synthetic_dir.glob("*.json"))
                if synthetic_files:
                    logger.info(f"    - Includes {len(synthetic_files)} synthetic dataset files")
                    stats['synthetic_datasets_cleaned'] += len(synthetic_files)
            
            try:
                shutil.rmtree(workflow_dir)
                stats['workflow_results_cleaned'] += 1
            except Exception as e:
                logger.error(f"    Error deleting {workflow_dir.name}: {e}")
        
        # Reset workflow_status.json
        workflow_status_file = workflow_results_dir / "workflow_status.json"
        if reset_json_file(workflow_status_file, {}, "workflow_status.json"):
            stats['registries_reset'] += 1
    
    logger.info("\n3. Cleaning uploaded files...")
    uploads_dir = base_dir / "simple_uploads"
    if uploads_dir.exists():
        # Delete workflow-specific upload directories
        upload_items = list(uploads_dir.iterdir())
        logger.info(f"  Found {len(upload_items)} items in uploads directory")
        
        for item in upload_items:
            # Keep only certain files, delete everything else
            if item.name in ['debug_test.txt']:
                logger.info(f"  Keeping: {item.name}")
                continue
            
            try:
                if item.is_dir():
                    shutil.rmtree(item)
                    logger.info(f"  Deleted directory: {item.name}")
                else:
                    # Delete PDF files and other uploads
                    item.unlink()
                    logger.info(f"  Deleted file: {item.name}")
                stats['uploads_cleaned'] += 1
            except Exception as e:
                logger.error(f"    Error deleting {item.name}: {e}")
    
    logger.info("\n4. Cleaning evaluation results...")
    eval_results_dir = base_dir / "evaluation_results"
    if eval_results_dir.exists():
        # Clean workflow-specific evaluation directories
        eval_items = [d for d in eval_results_dir.iterdir() if d.is_dir() and d.name not in ['monitoring']]
        logger.info(f"  Found {len(eval_items)} evaluation result directories")
        
        for eval_dir in eval_items:
            try:
                logger.info(f"  Deleting evaluation results: {eval_dir.name}")
                shutil.rmtree(eval_dir)
                stats['evaluation_results_cleaned'] += 1
            except Exception as e:
                logger.error(f"    Error deleting {eval_dir.name}: {e}")
        
        # Clean monitoring status files
        monitoring_dir = eval_results_dir / "monitoring"
        if monitoring_dir.exists():
            count = clean_directory(monitoring_dir, "Evaluation monitoring", delete_dir=False)
            logger.info(f"  Deleted {count} monitoring status files")
        
        # Clean visualizations
        viz_dir = eval_results_dir / "visualizations"
        if viz_dir.exists():
            count = clean_directory(viz_dir, "Evaluation visualizations", delete_dir=False)
            logger.info(f"  Deleted {count} visualization directories")
    
    logger.info("\n5. Cleaning ChromaDB collections (deleting all embeddings)...")
    vector_db_dir = base_dir / "simple_vector_db"
    if vector_db_dir.exists():
        # First, clean all documents from ChromaDB collections
        chromadb_stats = cleanup_chromadb_collections(vector_db_dir)
        stats['chromadb_collections_cleaned'] = chromadb_stats['collections_cleaned']
        stats['chromadb_documents_deleted'] = chromadb_stats['documents_deleted']
        
        if chromadb_stats['errors']:
            logger.warning(f"  ChromaDB cleanup had {len(chromadb_stats['errors'])} errors")
            for error in chromadb_stats['errors']:
                logger.warning(f"    - {error}")
        else:
            logger.info(f"  Successfully cleaned {chromadb_stats['collections_cleaned']} collections")
            logger.info(f"  Deleted {chromadb_stats['documents_deleted']} document embeddings")
    
    logger.info("\n6. Resetting vector database directory...")
    if vector_db_dir.exists():
        try:
            # Delete ChromaDB directories (UUIDs)
            chroma_dirs = [d for d in vector_db_dir.iterdir() 
                          if d.is_dir() and d.name not in ['transaction_backups']]
            
            logger.info(f"  Found {len(chroma_dirs)} ChromaDB collection directories")
            for chroma_dir in chroma_dirs:
                logger.info(f"  Deleting collection directory: {chroma_dir.name}")
                shutil.rmtree(chroma_dir)
            
            # Reset document registry
            doc_registry = vector_db_dir / "document_registry.json"
            default_registry = {
                "document_hashes": {},
                "document_workflows": {},
                "global_collections": {
                    f"{base}_{chunk}": {
                        "documents": {},
                        "created_at": datetime.now().isoformat()
                    }
                    for base in ['pubmedbert', 'bge_large', 'gte_large', 'med_gte_hybrid']
                    for chunk in ['recursive', 'semantic', 'propositional']
                },
                "last_updated": datetime.now().isoformat()
            }
            
            if reset_json_file(doc_registry, default_registry, "document_registry.json"):
                stats['registries_reset'] += 1
                stats['vector_db_reset'] = True
            
            # Delete SQLite database
            sqlite_db = vector_db_dir / "chroma.sqlite3"
            if sqlite_db.exists():
                sqlite_db.unlink()
                logger.info("  Deleted chroma.sqlite3")
            
        except Exception as e:
            logger.error(f"  Error resetting vector database: {e}")
    
    logger.info("\n7. Cleaning embedding visualizations...")
    embedding_viz_dir = base_dir / "embedding_visualizations"
    if embedding_viz_dir.exists():
        count = clean_directory(embedding_viz_dir, "Embedding visualizations", delete_dir=False)
    
    logger.info("\n8. Cleaning unified visualizations...")
    unified_viz_dir = base_dir / "unified_visualizations"
    if unified_viz_dir.exists():
        count = clean_directory(unified_viz_dir, "Unified visualizations", delete_dir=False)
    
    logger.info("\n9. Cleaning processed documents...")
    processed_docs_dir = base_dir / "processed_documents"
    if processed_docs_dir.exists():
        count = clean_directory(processed_docs_dir, "Processed documents", delete_dir=False)
    
    logger.info("\n10. Cleaning backend workflow results (legacy synthetic datasets)...")
    backend_workflow_dir = base_dir / "backend" / "workflow_results"
    if backend_workflow_dir.exists():
        backend_workflows = [d for d in backend_workflow_dir.iterdir() if d.is_dir()]
        logger.info(f"  Found {len(backend_workflows)} backend workflow directories")
        
        for workflow_dir in backend_workflows:
            synthetic_dir = workflow_dir / "synthetic_dataset"
            if synthetic_dir.exists():
                synthetic_files = list(synthetic_dir.glob("*.json"))
                if synthetic_files:
                    logger.info(f"  Deleting backend workflow: {workflow_dir.name} ({len(synthetic_files)} synthetic files)")
                    stats['synthetic_datasets_cleaned'] += len(synthetic_files)
            
            try:
                shutil.rmtree(workflow_dir)
            except Exception as e:
                logger.error(f"    Error deleting {workflow_dir.name}: {e}")
    
    logger.info("\n11. Cleaning legacy synthetic dataset directory...")
    legacy_synthetic_dirs = [
        base_dir / "synthetic_dataset",
        base_dir / "simple_workflow_results" / "synthetic_dataset",
    ]
    
    for synthetic_dir in legacy_synthetic_dirs:
        if synthetic_dir.exists():
            synthetic_files = list(synthetic_dir.glob("*.json"))
            if synthetic_files:
                logger.info(f"  Found {len(synthetic_files)} legacy synthetic dataset files in {synthetic_dir.name}")
                stats['synthetic_datasets_cleaned'] += len(synthetic_files)
                count = clean_directory(synthetic_dir, f"Legacy synthetic datasets: {synthetic_dir.name}", delete_dir=False)
    
    logger.info("\n12. Cleaning temporary files...")
    temp_dirs = [
        base_dir / "temp_images",
        base_dir / "simple_workflow_results",
    ]
    
    for temp_dir in temp_dirs:
        if temp_dir.exists():
            count = clean_directory(temp_dir, f"Temp: {temp_dir.name}", delete_dir=False)
    
    # Print summary
    logger.info("\n" + "=" * 80)
    logger.info("CLEANUP SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Workflows cleaned:             {stats['workflow_results_cleaned']}")
    logger.info(f"Synthetic dataset files:       {stats['synthetic_datasets_cleaned']}")
    logger.info(f"Upload files cleaned:          {stats['uploads_cleaned']}")
    logger.info(f"Evaluation results cleaned:    {stats['evaluation_results_cleaned']}")
    logger.info(f"ChromaDB collections cleaned:  {stats['chromadb_collections_cleaned']}")
    logger.info(f"ChromaDB documents deleted:    {stats['chromadb_documents_deleted']}")
    logger.info(f"Vector database reset:         {'Yes' if stats['vector_db_reset'] else 'No'}")
    logger.info(f"Registries reset:              {stats['registries_reset']}")
    logger.info(f"\nBackups saved to: {backup_dir}")
    logger.info("=" * 80)
    
    return stats


def main():
    """Main entry point"""
    print("\n" + "!" * 80)
    print("WARNING: This will DELETE ALL workflow data, documents, and results!")
    print("!" * 80)
    print("\nThis includes:")
    print("  - All workflow results and configurations")
    print("  - All uploaded documents")
    print("  - All evaluation results and visualizations")
    print("  - All ChromaDB collections and vector embeddings")
    print("  - All generated chunks and processed documents")
    print("  - Vector database entries and registries")
    print("\nBackups will be created in: cleanup_backups/")
    print("\n" + "!" * 80)
    
    response = input("\nAre you sure you want to continue? (yes/no): ")
    
    if response.lower() != 'yes':
        print("Cleanup cancelled.")
        return
    
    print("\nStarting comprehensive cleanup...\n")
    stats = comprehensive_cleanup()
    print("\nCleanup completed successfully!")


if __name__ == "__main__":
    main()

