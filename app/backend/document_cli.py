#!/usr/bin/env python3
"""
Command-line interface for managing documents in the vector database.
Provides easy-to-use commands for adding, removing, updating, and listing documents.
"""

import argparse
import sys
import os
import json
from pathlib import Path
from typing import List, Dict

# Add current directory to path for imports
sys.path.append(os.path.dirname(__file__))

from document_manager import create_document_manager

def print_result(result: dict, verbose: bool = False):
    """Print operation result in a formatted way."""
    if result.get('status') == 'success':
        print("Success!")
        if verbose:
            print(json.dumps(result, indent=2))
        else:
            # Print key information
            if 'document_name' in result:
                print(f"Document: {result['document_name']}")
            if 'pages_processed' in result:
                print(f"Pages processed: {result['pages_processed']}")
            if 'chunks_created' in result:
                print(f"Chunks created:")
                total_chunks = 0
                for chunk_type, count in result['chunks_created'].items():
                    print(f"   • {chunk_type.capitalize()}: {count}")
                    total_chunks += count
                print(f"   Total: {total_chunks}")
            
            # Print preprocessing statistics if available
            if 'preprocessing_summary' in result:
                preprocessing = result['preprocessing_summary']
                print(f"\nPreprocessing Summary:")
                print(f"   • Pages processed: {preprocessing.get('total_pages_processed', 0)}")
                print(f"   • Pages with content: {preprocessing.get('total_pages_with_content', 0)}")
                
                if preprocessing.get('total_citations_removed', 0) > 0:
                    print(f"   • Citations removed: {preprocessing['total_citations_removed']}")
                if preprocessing.get('total_lines_fixed', 0) > 0:
                    print(f"   • Line breaks fixed: {preprocessing['total_lines_fixed']}")
                if preprocessing.get('average_processing_reduction', 0) > 0:
                    print(f"   • Content reduction: {preprocessing['average_processing_reduction']:.1f}%")
                
                if preprocessing.get('steps_applied_summary'):
                    print(f"   • Processing steps applied:")
                    for step, count in preprocessing['steps_applied_summary'].items():
                        step_name = step.replace('_', ' ').title()
                        print(f"     - {step_name}: {count} pages")
                
                if preprocessing.get('quality_issues_found', 0) > 0:
                    print(f"   • Quality issues found: {preprocessing['quality_issues_found']}")
            
            if 'chunk_files_saved' in result:
                print(f"\nChunk files saved:")
                for chunk_type, file_path in result['chunk_files_saved'].items():
                    print(f"   • {chunk_type.capitalize()}: {file_path}")
                
    elif result.get('status') == 'no_change':
        print("No changes detected - document is up to date.")
    else:
        print(f"Error: {result.get('message', 'Unknown error')}")
        if verbose and 'details' in result:
            print(f"Details: {result['details']}")

def add_document(args):
    """Add a document to the vector database."""
    try:
        # Determine document name
        document_name = args.name or os.path.basename(args.file_path)
        
        # First, check if document already exists without initializing models
        document_exists = check_document_exists(document_name, args.chroma_path, args.embedding_model)
        
        if document_exists:
            print(f"Document '{document_name}' already exists in the vector database.")
            print("Use update command to modify an existing document.")
            return False
        
        # Document doesn't exist, proceed with adding
        manager = create_document_manager(args.chroma_path, args.embedding_model, args.output_chunks_path)
        
        chunk_types = None
        if args.chunk_types:
            chunk_types = [ct.strip() for ct in args.chunk_types.split(',')]
        
        result = manager.add_document(args.file_path, args.name, chunk_types)
        print_result(result, args.verbose)
        
        return result['status'] == 'success'
        
    except Exception as e:
        print(f"Error: {e}")
        return False

def remove_document(args):
    """Remove a document from the vector database."""
    try:
        # Set default ChromaDB path
        chroma_db_path = args.chroma_path
        if chroma_db_path is None:
            import os
            current_dir = os.path.dirname(os.path.abspath(__file__))
            chroma_db_path = os.path.abspath(os.path.join(current_dir, '..', 'chroma'))

        # Load metadata
        metadata_file = os.path.join(chroma_db_path, "document_metadata.json")
        import json
        with open(metadata_file, 'r') as f:
            document_metadata = json.load(f)

        if args.document_name not in document_metadata:
            print(f"Document '{args.document_name}' does not exist in the vector database.")
            return True

        # Document exists, confirm removal unless --force is used
        if not args.force:
            response = input(f"Are you sure you want to remove '{args.document_name}'? (y/N): ")
            if response.lower() not in ['y', 'yes']:
                print("Operation cancelled.")
                return True

        print(f"Removing document: {args.document_name}")
        
        doc_metadata = document_metadata[args.document_name]
        results = {}
        
        # Connect to ChromaDB
        import chromadb
        client = chromadb.PersistentClient(path=chroma_db_path)
        
        # Remove from each chunk type collection
        chunk_types = doc_metadata.get("chunk_types", ["recursive", "semantical", "propositional"])
        for chunk_type in chunk_types:
            # Generate collection name
            import re
            model_name = args.embedding_model.lower()
            model_name = re.sub(r'[^a-zA-Z0-9]', '_', model_name)
            collection_name = f"{model_name}_{chunk_type}"
            
            try:
                collection = client.get_collection(name=collection_name)
                
                # Find all chunks for this document
                result = collection.get(
                    where={"document_name": args.document_name}
                )
                
                if result['ids']:
                    # Delete the chunks
                    collection.delete(ids=result['ids'])
                    results[chunk_type] = len(result['ids'])
                    print(f"Removed {len(result['ids'])} {chunk_type} chunks")
                
            except Exception as e:
                print(f"Error removing {chunk_type} chunks: {e}")
                results[chunk_type] = 0
        
        # Remove from metadata
        del document_metadata[args.document_name]
        
        # Save updated metadata
        with open(metadata_file, 'w') as f:
            json.dump(document_metadata, f, indent=2)

        result = {
            "status": "success",
            "document_name": args.document_name,
            "chunks_removed": results
        }
        print_result(result, args.verbose)
        
        return result['status'] == 'success'
        
    except Exception as e:
        print(f"Error: {e}")
        return False

def check_document_exists(document_name: str, chroma_db_path: str = None, embedding_model: str = "Alibaba-NLP/gte-large-en-v1.5") -> bool:
    """Check if a document exists in the vector database without initializing models."""
    try:
        # Set default ChromaDB path
        if chroma_db_path is None:
            import os
            current_dir = os.path.dirname(os.path.abspath(__file__))
            chroma_db_path = os.path.abspath(os.path.join(current_dir, '..', 'chroma'))
        
        # Check metadata file first (fastest check)
        metadata_file = os.path.join(chroma_db_path, "document_metadata.json")
        if os.path.exists(metadata_file):
            import json
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
                if document_name in metadata:
                    return True
        
        # If not in metadata, check ChromaDB collections directly
        import chromadb
        client = chromadb.PersistentClient(path=chroma_db_path)
        collections = client.list_collections()
        
        if not collections:
            return False
        
        # Check first collection for the document
        collection = collections[0]
        result = collection.get(where={"document_name": document_name})
        return len(result['ids']) > 0
        
    except Exception:
        # If any error occurs during checking, assume document doesn't exist
        return False

def update_document(args):
    """Update a document in the vector database."""
    try:
        manager = create_document_manager(args.chroma_path, args.embedding_model, args.output_chunks_path)
        result = manager.update_document(args.file_path, args.name)
        print_result(result, args.verbose)
        
        return result['status'] in ['success', 'no_change']
        
    except Exception as e:
        print(f"Error: {e}")
        return False

def list_documents(args):
    """List documents in the vector database."""
    try:
        # Set default ChromaDB path
        if args.chroma_path is None:
            import os
            current_dir = os.path.dirname(os.path.abspath(__file__))
            chroma_db_path = os.path.abspath(os.path.join(current_dir, '..', 'chroma'))
        else:
            chroma_db_path = args.chroma_path
        
        # Read metadata file directly
        metadata_file = os.path.join(chroma_db_path, "document_metadata.json")
        documents = []
        metadata = {}
        
        if os.path.exists(metadata_file):
            import json
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
                documents = list(metadata.keys())
        
        print(f"Found {len(documents)} documents:")
        print()
        
        if len(documents) == 0:
            print("No documents in the database.")
            return True
        
        for doc_name in documents:
            print(f"📄 {doc_name}")
            
            if args.detailed and doc_name in metadata:
                doc_metadata = metadata[doc_name]
                print(f"File: {doc_metadata.get('file_path', 'Unknown')}")
                print(f"Added: {doc_metadata.get('added_date', 'Unknown')}")
                print(f"Pages: {doc_metadata.get('page_count', 'Unknown')}")
                
                # Show chunk counts
                chunk_info = []
                for chunk_type in ['recursive', 'semantical', 'propositional']:
                    count = doc_metadata.get(f"{chunk_type}_chunks", 0)
                    if count > 0:
                        chunk_info.append(f"{chunk_type}: {count}")
                
                if chunk_info:
                    print(f"   🔗 Chunks: {', '.join(chunk_info)}")
                print()
        
        return True
        
    except Exception as e:
        print(f"Error: {e}")
        return False

def show_stats(args):
    """Show statistics about the vector database."""
    try:
        manager = create_document_manager(args.chroma_path, args.embedding_model, args.output_chunks_path)
        
        # Get collection stats
        stats = manager.get_collection_stats()
        doc_list = manager.list_documents()
        
        print("📊 Vector Database Statistics")
        print("=" * 40)
        print(f"Documents: {doc_list['count']}")
        print()
        
        print("Collection Statistics:")
        total_chunks = 0
        for chunk_type, info in stats.items():
            print(f"  {chunk_type.capitalize()}: {info['total_chunks']} chunks")
            total_chunks += info['total_chunks']
        
        print(f"\nTotal chunks: {total_chunks}")
        
        # Check if verbose flag exists and is True
        if hasattr(args, 'verbose') and args.verbose:
            print(f"\nChroma DB Path: {manager.chroma_db_path}")
            print(f"Embedding Model: {manager.embedding_model_name}")
            print(f"Output Chunks Path: {manager.output_chunks_path}")
        
        return True
        
    except Exception as e:
        print(f"Error: {e}")
        return False

def cleanup_orphaned(args):
    """Clean up orphaned chunks."""
    try:
        manager = create_document_manager(args.chroma_path, args.embedding_model, args.output_chunks_path)
        
        # Confirm cleanup unless --force is used
        if not args.force:
            response = input("Are you sure you want to clean up orphaned chunks? (y/N): ")
            if response.lower() not in ['y', 'yes']:
                print("Operation cancelled.")
                return True
        
        result = manager.cleanup_orphaned_chunks()
        print_result(result, args.verbose)
        
        return result['status'] == 'success'
        
    except Exception as e:
        print(f"Error: {e}")
        return False

def clear_all(args):
    """Clear all documents from the vector database."""
    try:
        import os
        import json
        import re
        import chromadb
        
        # Set default ChromaDB path
        chroma_db_path = args.chroma_path
        if chroma_db_path is None:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            chroma_db_path = os.path.abspath(os.path.join(current_dir, '..', 'chroma'))

        # Check if there are any documents
        metadata_file = os.path.join(chroma_db_path, "document_metadata.json")
        if not os.path.exists(metadata_file):
            print("No documents found in the vector database.")
            return True
            
        with open(metadata_file, 'r') as f:
            document_metadata = json.load(f)

        if not document_metadata:
            print("No documents found in the vector database.")
            return True

        print(f"Found {len(document_metadata)} documents in the vector database.")
        
        # Confirm removal unless --force is used
        if not args.force:
            response = input("Are you sure you want to remove ALL documents from the vector database? This action cannot be undone. (y/N): ")
            if response.lower() not in ['y', 'yes']:
                print("Operation cancelled.")
                return True

        print("Clearing all documents from vector database...")
        
        # Connect to ChromaDB
        client = chromadb.PersistentClient(path=chroma_db_path)
        
        total_removed = {}
        documents_processed = 0
        
        # Process each document
        for doc_name, doc_metadata in document_metadata.items():
            print(f"Removing document: {doc_name}")
            documents_processed += 1
            
            # Remove from each chunk type collection
            chunk_types = doc_metadata.get("chunk_types", ["recursive", "semantical", "propositional"])
            for chunk_type in chunk_types:
                # Generate collection name
                model_name = args.embedding_model.lower()
                model_name = re.sub(r'[^a-zA-Z0-9]', '_', model_name)
                collection_name = f"{model_name}_{chunk_type}"
                
                try:
                    collection = client.get_collection(name=collection_name)
                    
                    # Find all chunks for this document
                    result = collection.get(
                        where={"document_name": doc_name}
                    )
                    
                    if result['ids']:
                        # Delete the chunks
                        collection.delete(ids=result['ids'])
                        if chunk_type not in total_removed:
                            total_removed[chunk_type] = 0
                        total_removed[chunk_type] += len(result['ids'])
                        print(f"  Removed {len(result['ids'])} {chunk_type} chunks")
                    
                except Exception as e:
                    print(f"  Error removing {chunk_type} chunks: {e}")
        
        # Clear metadata file
        with open(metadata_file, 'w') as f:
            json.dump({}, f, indent=2)
        
        # Print summary
        print()
        print("=" * 50)
        print("CLEAR ALL OPERATION COMPLETE")
        print("=" * 50)
        print(f"Documents removed: {documents_processed}")
        print("Chunks removed:")
        total_chunks_removed = 0
        for chunk_type, count in total_removed.items():
            print(f"   • {chunk_type.capitalize()}: {count} chunks")
            total_chunks_removed += count
        print(f"Total chunks removed: {total_chunks_removed}")
        print()
        print("Vector database is now empty.")
        
        return True
        
    except Exception as e:
        print(f"Error: {e}")
        return False

def batch_add(args):
    """Add multiple documents from a directory or file list."""
    try:
        manager = create_document_manager(args.chroma_path, args.embedding_model, args.output_chunks_path)
        
        files_to_add = []
        
        if args.directory:
            # Add all PDF files from directory
            directory = Path(args.directory)
            if not directory.exists():
                print(f"Directory not found: {args.directory}")
                return False
            
            pattern = args.pattern or "*.pdf"
            files_to_add = list(directory.glob(pattern))
            
            if not files_to_add:
                print(f"No files matching '{pattern}' found in {args.directory}")
                return True
        
        elif args.file_list:
            # Read file list from file
            with open(args.file_list, 'r') as f:
                file_paths = [line.strip() for line in f if line.strip()]
            
            files_to_add = [Path(fp) for fp in file_paths if Path(fp).exists()]
        
        else:
            print("Either --directory or --file-list must be specified")
            return False
        
        if not files_to_add:
            print("No valid files to add")
            return True
        
        chunk_types = None
        if args.chunk_types:
            chunk_types = [ct.strip() for ct in args.chunk_types.split(',')]
        
        print(f"Adding {len(files_to_add)} documents...")
        print()
        
        successful = 0
        failed = 0
        
        for file_path in files_to_add:
            print(f"Processing: {file_path.name}")
            try:
                result = manager.add_document(str(file_path), None, chunk_types)
                if result['status'] == 'success':
                    successful += 1
                    print(f"  ✅ Success - {result.get('pages_processed', 0)} pages, chunks: {result.get('chunks_created', {})}")
                else:
                    failed += 1
                    print(f"  ❌ Failed - {result.get('message', 'Unknown error')}")
            except Exception as e:
                failed += 1
                print(f"  ❌ Error - {e}")
        
        print()
        print(f"Batch operation complete: {successful} successful, {failed} failed")
        
        return failed == 0
        
    except Exception as e:
        print(f"Error: {e}")
        return False

def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Manage documents in the vector database",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s add document.pdf --name "My Document" --chunk-types recursive,semantical
  %(prog)s remove "My Document" --force
  %(prog)s update document.pdf --name "My Document"
  %(prog)s list --detailed
  %(prog)s stats
  %(prog)s batch-add --directory /path/to/docs --pattern "*.pdf"
  %(prog)s cleanup --force
  %(prog)s clear-all --chroma-path ./app/chroma --force
        """
    )
    
    # Global options
    parser.add_argument('--chroma-path', help='Path to ChromaDB database')
    parser.add_argument('--embedding-model', default='Alibaba-NLP/gte-large-en-v1.5', 
                       help='Embedding model to use')
    parser.add_argument('--output-chunks-path', help='Path to save JSON chunk files (default: output/chunks/)')
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Add document
    add_parser = subparsers.add_parser('add', help='Add a document')
    add_parser.add_argument('file_path', help='Path to the document file')
    add_parser.add_argument('--name', help='Name for the document (default: filename)')
    add_parser.add_argument('--chunk-types', help='Comma-separated chunk types (recursive,semantical,propositional)')
    add_parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    add_parser.set_defaults(func=add_document)
    
    # Remove document
    remove_parser = subparsers.add_parser('remove', help='Remove a document')
    remove_parser.add_argument('document_name', help='Name of the document to remove')
    remove_parser.add_argument('--force', action='store_true', help='Skip confirmation prompt')
    remove_parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    remove_parser.set_defaults(func=remove_document)
    
    # Update document
    update_parser = subparsers.add_parser('update', help='Update a document')
    update_parser.add_argument('file_path', help='Path to the updated document file')
    update_parser.add_argument('--name', help='Name of the document (default: filename)')
    update_parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    update_parser.set_defaults(func=update_document)
    
    # List documents
    list_parser = subparsers.add_parser('list', help='List documents')
    list_parser.add_argument('--detailed', action='store_true', help='Show detailed information')
    list_parser.set_defaults(func=list_documents)
    
    # Show stats
    stats_parser = subparsers.add_parser('stats', help='Show database statistics')
    stats_parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    stats_parser.set_defaults(func=show_stats)
    
    # Cleanup orphaned chunks
    cleanup_parser = subparsers.add_parser('cleanup', help='Clean up orphaned chunks')
    cleanup_parser.add_argument('--force', action='store_true', help='Skip confirmation prompt')
    cleanup_parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    cleanup_parser.set_defaults(func=cleanup_orphaned)
    
    # Clear all documents
    clear_parser = subparsers.add_parser('clear-all', help='Clear all documents from the vector database')
    clear_parser.add_argument('--chroma-path', help='Path to ChromaDB database')
    clear_parser.add_argument('--embedding-model', default='Alibaba-NLP/gte-large-en-v1.5', 
                             help='Embedding model to use')
    clear_parser.add_argument('--force', action='store_true', help='Skip confirmation prompt')
    clear_parser.set_defaults(func=clear_all)
    
    # Batch add
    batch_parser = subparsers.add_parser('batch-add', help='Add multiple documents')
    batch_group = batch_parser.add_mutually_exclusive_group(required=True)
    batch_group.add_argument('--directory', help='Directory containing documents')
    batch_group.add_argument('--file-list', help='File containing list of document paths')
    batch_parser.add_argument('--pattern', default='*.pdf', help='File pattern for directory mode (default: *.pdf)')
    batch_parser.add_argument('--chunk-types', help='Comma-separated chunk types (recursive,semantical,propositional)')
    batch_parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    batch_parser.set_defaults(func=batch_add)
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 1
    
    # Run the command
    success = args.func(args)
    return 0 if success else 1

if __name__ == '__main__':
    sys.exit(main()) 