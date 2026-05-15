import os 

import chromadb

CHROMA_DB_PATH = os.path.abspath(os.path.join(os.getcwd(), '..', 'chroma'))  # Moves one level up


# Initialize ChromaDB client
client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
print("Available Collections:", client.list_collections())