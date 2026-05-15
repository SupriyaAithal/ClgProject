"""
Load existing embeddings into ChromaDB for evaluation
"""
import sys
import json
import numpy as np
from pathlib import Path
import chromadb
from tqdm import tqdm

# Add parent directory to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Change to project root for relative imports
import os
os.chdir(str(project_root))

from vector_db_manager import VectorDatabaseManager

def load_embeddings_to_chromadb(workflow_id: str):
    """Load embeddings from workflow into ChromaDB global collections"""

    print(f"\n{'='*60}")
    print(f"Loading Embeddings to ChromaDB")
    print(f"{'='*60}\n")

    # Paths
    workflow_dir = Path(f"workflow_results/{workflow_id}")
    embeddings_dir = workflow_dir / "embeddings"
    chunks_dir = workflow_dir / "chunks"

    if not embeddings_dir.exists():
        print(f"❌ Embeddings directory not found: {embeddings_dir}")
        return False

    # Initialize ChromaDB
    client = chromadb.PersistentClient(path="./simple_vector_db")

    # Model mapping
    # NOTE: This legacy script loads pre-computed embeddings. The collection name
    # should include the chunk type — default to 'semantic' since these are from
    # the original notebook's semantic chunks.
    model_mapping = {
        'gte-large_embeddings.npy': ('Alibaba-NLP/gte-large-en-v1.5', 'gte_large_semantic'),
        'bge-large_embeddings.npy': ('BAAI/bge-large-en-v1.5', 'bge_large_semantic'),
        'pubmed-bert_embeddings.npy': ('neuml/pubmedbert-base-embeddings', 'pubmedbert_semantic'),
    }

    # Load semantic chunks (used for synthetic dataset generation)
    chunks_file = chunks_dir / "semantic_chunks.json"
    if not chunks_file.exists():
        print(f"❌ Chunks file not found: {chunks_file}")
        return False

    print(f"Loading chunks from {chunks_file}")
    with open(chunks_file, 'r') as f:
        chunks = json.load(f)

    print(f"✅ Loaded {len(chunks)} chunks\n")

    # Process each embedding file
    for emb_file, (model_name, collection_name) in model_mapping.items():
        emb_path = embeddings_dir / emb_file

        if not emb_path.exists():
            print(f"⚠️  Skipping {model_name}: embeddings not found")
            continue

        print(f"Processing {model_name}...")
        print(f"  Collection: {collection_name}")

        # Load embeddings
        embeddings = np.load(emb_path)
        print(f"  Loaded embeddings shape: {embeddings.shape}")

        if len(embeddings) != len(chunks):
            print(f"  ⚠️  Mismatch: {len(embeddings)} embeddings vs {len(chunks)} chunks")
            print(f"  Using minimum: {min(len(embeddings), len(chunks))}")

        # Get or create collection
        try:
            collection = client.get_collection(name=collection_name)
            print(f"  Found existing collection with {collection.count()} documents")

            # Delete and recreate to ensure clean state
            client.delete_collection(name=collection_name)
            print(f"  Deleted existing collection")
        except:
            pass

        # Create collection
        collection = client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        print(f"  Created new collection")

        # Prepare data for batch insertion
        num_chunks = min(len(embeddings), len(chunks))
        ids = []
        documents = []
        metadatas = []
        embedding_list = []

        for i in range(num_chunks):
            chunk = chunks[i]
            embedding = embeddings[i]

            # Create unique ID
            doc_id = f"{workflow_id}_chunk_{i}"
            ids.append(doc_id)

            # Document content
            content = chunk.get('content', chunk.get('text', ''))
            documents.append(content)

            # Metadata
            metadata = {
                'chunk_id': str(chunk.get('chunk_id', i)),
                'document_name': chunk.get('document_name', 'unknown'),
                'method': chunk.get('method', 'semantic'),
                'workflow_id': workflow_id
            }
            metadatas.append(metadata)

            # Embedding
            embedding_list.append(embedding.tolist())

        # Batch insert (ChromaDB has a limit, so we batch in chunks of 1000)
        batch_size = 1000
        for i in tqdm(range(0, len(ids), batch_size), desc="  Inserting batches"):
            batch_end = min(i + batch_size, len(ids))

            collection.add(
                ids=ids[i:batch_end],
                documents=documents[i:batch_end],
                metadatas=metadatas[i:batch_end],
                embeddings=embedding_list[i:batch_end]
            )

        # Verify
        final_count = collection.count()
        print(f"  ✅ Inserted {final_count} documents into {collection_name}\n")

    print(f"\n{'='*60}")
    print(f"✅ Successfully loaded all embeddings!")
    print(f"{'='*60}\n")

    # Show final collection status
    collections = client.list_collections()
    print("ChromaDB Collections:")
    for col in collections:
        print(f"  - {col.name}: {col.count()} documents")

    # Ensure the registry reflects the freshly loaded data
    try:
        manager = VectorDatabaseManager(str(Path("./simple_vector_db")))
        rebuild_summary = manager.rebuild_registry_from_chromadb()
        print("\nRegistry synchronised with ChromaDB:")
        print(json.dumps(rebuild_summary, indent=2))
    except Exception as exc:
        print(f"\n⚠️  Unable to rebuild registry automatically: {exc}")

    return True

if __name__ == "__main__":
    import sys

    workflow_id = "f08aa229-d4d9-4283-a253-5666c83437ce"

    if len(sys.argv) > 1:
        workflow_id = sys.argv[1]

    success = load_embeddings_to_chromadb(workflow_id)
    sys.exit(0 if success else 1)
