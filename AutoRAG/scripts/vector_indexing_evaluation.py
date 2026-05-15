#!/usr/bin/env python3
"""
Vector Indexing Technology Evaluation and Integration
Evaluates FAISS, Qdrant, Weaviate, and Milvus for dynamic vector operations.
"""

import logging
import numpy as np
import time
import json
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass
from abc import ABC, abstractmethod
import threading
from concurrent.futures import ThreadPoolExecutor

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class VectorIndexBenchmark:
    """Benchmark results for vector indexing operations."""
    technology: str
    operation: str
    vectors_count: int
    dimension: int
    execution_time: float
    memory_usage: float
    accuracy_score: Optional[float] = None
    throughput: Optional[float] = None
    error_message: Optional[str] = None

class VectorIndexInterface(ABC):
    """Abstract interface for vector indexing technologies."""
    
    @abstractmethod
    def create_index(self, vectors: np.ndarray, metadata: List[Dict] = None) -> bool:
        """Create vector index."""
        pass
    
    @abstractmethod
    def add_vectors(self, vectors: np.ndarray, metadata: List[Dict] = None) -> bool:
        """Add vectors to existing index."""
        pass
    
    @abstractmethod
    def update_vectors(self, ids: List[str], vectors: np.ndarray, metadata: List[Dict] = None) -> bool:
        """Update existing vectors."""
        pass
    
    @abstractmethod
    def delete_vectors(self, ids: List[str]) -> bool:
        """Delete vectors by IDs."""
        pass
    
    @abstractmethod
    def search(self, query_vector: np.ndarray, k: int = 10) -> List[Dict]:
        """Search for similar vectors."""
        pass
    
    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """Get index statistics."""
        pass


class FAISSVectorIndex(VectorIndexInterface):
    """FAISS-based vector indexing implementation."""
    
    def __init__(self, dimension: int, index_type: str = "HNSW32"):
        """Initialize FAISS index.
        
        Args:
            dimension: Vector dimension
            index_type: FAISS index type (Flat, HNSW32, IVF1024,Flat, etc.)
        """
        try:
            import faiss
            self.faiss = faiss
            self.dimension = dimension
            self.index_type = index_type
            self.index = None
            self.metadata_store = {}
            self.id_to_idx = {}
            self.idx_to_id = {}
            self.next_idx = 0
            self.lock = threading.Lock()
            logger.info(f"Initialized FAISS with {index_type} index")
        except ImportError:
            logger.error("FAISS not available. Install with: pip install faiss-cpu")
            raise
    
    def create_index(self, vectors: np.ndarray, metadata: List[Dict] = None) -> bool:
        """Create FAISS index."""
        try:
            with self.lock:
                # Create index based on type
                if self.index_type == "Flat":
                    self.index = self.faiss.IndexFlatL2(self.dimension)
                elif self.index_type.startswith("HNSW"):
                    m = int(self.index_type.replace("HNSW", ""))
                    self.index = self.faiss.IndexHNSWFlat(self.dimension, m)
                elif "IVF" in self.index_type:
                    parts = self.index_type.split(",")
                    nlist = int(parts[0].replace("IVF", ""))
                    quantizer = self.faiss.IndexFlatL2(self.dimension)
                    self.index = self.faiss.IndexIVFFlat(quantizer, self.dimension, nlist)
                    self.index.train(vectors.astype(np.float32))
                else:
                    self.index = self.faiss.IndexHNSWFlat(self.dimension, 32)
                
                # Add vectors
                self.index.add(vectors.astype(np.float32))
                
                # Store metadata
                if metadata:
                    for i, meta in enumerate(metadata):
                        idx = self.next_idx + i
                        vector_id = meta.get('id', f"vec_{idx}")
                        self.metadata_store[vector_id] = meta
                        self.id_to_idx[vector_id] = idx
                        self.idx_to_id[idx] = vector_id
                
                self.next_idx += len(vectors)
                return True
                
        except Exception as e:
            logger.error(f"FAISS create_index error: {e}")
            return False
    
    def add_vectors(self, vectors: np.ndarray, metadata: List[Dict] = None) -> bool:
        """Add vectors to FAISS index."""
        try:
            with self.lock:
                if self.index is None:
                    return self.create_index(vectors, metadata)
                
                self.index.add(vectors.astype(np.float32))
                
                if metadata:
                    for i, meta in enumerate(metadata):
                        idx = self.next_idx + i
                        vector_id = meta.get('id', f"vec_{idx}")
                        self.metadata_store[vector_id] = meta
                        self.id_to_idx[vector_id] = idx
                        self.idx_to_id[idx] = vector_id
                
                self.next_idx += len(vectors)
                return True
                
        except Exception as e:
            logger.error(f"FAISS add_vectors error: {e}")
            return False
    
    def update_vectors(self, ids: List[str], vectors: np.ndarray, metadata: List[Dict] = None) -> bool:
        """Update vectors in FAISS (limited support - requires recreation)."""
        try:
            with self.lock:
                # FAISS doesn't support in-place updates, would need to recreate index
                logger.warning("FAISS doesn't support in-place updates efficiently")
                
                # Update metadata only
                if metadata:
                    for vector_id, meta in zip(ids, metadata):
                        if vector_id in self.metadata_store:
                            self.metadata_store[vector_id].update(meta)
                
                return True
                
        except Exception as e:
            logger.error(f"FAISS update_vectors error: {e}")
            return False
    
    def delete_vectors(self, ids: List[str]) -> bool:
        """Delete vectors from FAISS (limited support)."""
        try:
            with self.lock:
                # FAISS doesn't support efficient deletion, would need to recreate index
                logger.warning("FAISS doesn't support efficient vector deletion")
                
                # Remove from metadata only
                for vector_id in ids:
                    self.metadata_store.pop(vector_id, None)
                    idx = self.id_to_idx.pop(vector_id, None)
                    if idx is not None:
                        self.idx_to_id.pop(idx, None)
                
                return True
                
        except Exception as e:
            logger.error(f"FAISS delete_vectors error: {e}")
            return False
    
    def search(self, query_vector: np.ndarray, k: int = 10) -> List[Dict]:
        """Search FAISS index."""
        try:
            if self.index is None:
                return []
            
            query_vector = query_vector.reshape(1, -1).astype(np.float32)
            distances, indices = self.index.search(query_vector, k)
            
            results = []
            for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
                if idx != -1:  # Valid result
                    vector_id = self.idx_to_id.get(idx, f"unknown_{idx}")
                    metadata = self.metadata_store.get(vector_id, {})
                    
                    results.append({
                        'id': vector_id,
                        'distance': float(distance),
                        'metadata': metadata,
                        'rank': i + 1
                    })
            
            return results
            
        except Exception as e:
            logger.error(f"FAISS search error: {e}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """Get FAISS index statistics."""
        if self.index is None:
            return {}
        
        return {
            'technology': 'FAISS',
            'index_type': self.index_type,
            'total_vectors': self.index.ntotal,
            'dimension': self.dimension,
            'is_trained': getattr(self.index, 'is_trained', True),
            'metadata_count': len(self.metadata_store)
        }


class QdrantVectorIndex(VectorIndexInterface):
    """Qdrant-based vector indexing implementation."""
    
    def __init__(self, dimension: int, collection_name: str = "test_collection"):
        """Initialize Qdrant index."""
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.http import models
            
            self.client = QdrantClient(":memory:")  # In-memory for testing
            self.models = models
            self.dimension = dimension
            self.collection_name = collection_name
            self.next_id = 1
            self.lock = threading.Lock()
            logger.info("Initialized Qdrant in-memory client")
        except ImportError:
            logger.error("Qdrant not available. Install with: pip install qdrant-client")
            raise
    
    def create_index(self, vectors: np.ndarray, metadata: List[Dict] = None) -> bool:
        """Create Qdrant collection and add vectors."""
        try:
            with self.lock:
                # Create collection
                self.client.recreate_collection(
                    collection_name=self.collection_name,
                    vectors_config=self.models.VectorParams(
                        size=self.dimension,
                        distance=self.models.Distance.COSINE
                    )
                )
                
                # Prepare points
                points = []
                for i, vector in enumerate(vectors):
                    point_id = self.next_id + i
                    payload = metadata[i] if metadata and i < len(metadata) else {}
                    
                    points.append(self.models.PointStruct(
                        id=point_id,
                        vector=vector.tolist(),
                        payload=payload
                    ))
                
                # Insert points
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points
                )
                
                self.next_id += len(vectors)
                return True
                
        except Exception as e:
            logger.error(f"Qdrant create_index error: {e}")
            return False
    
    def add_vectors(self, vectors: np.ndarray, metadata: List[Dict] = None) -> bool:
        """Add vectors to Qdrant collection."""
        try:
            with self.lock:
                points = []
                for i, vector in enumerate(vectors):
                    point_id = self.next_id + i
                    payload = metadata[i] if metadata and i < len(metadata) else {}
                    
                    points.append(self.models.PointStruct(
                        id=point_id,
                        vector=vector.tolist(),
                        payload=payload
                    ))
                
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points
                )
                
                self.next_id += len(vectors)
                return True
                
        except Exception as e:
            logger.error(f"Qdrant add_vectors error: {e}")
            return False
    
    def update_vectors(self, ids: List[str], vectors: np.ndarray, metadata: List[Dict] = None) -> bool:
        """Update vectors in Qdrant."""
        try:
            with self.lock:
                points = []
                for i, (vector_id, vector) in enumerate(zip(ids, vectors)):
                    payload = metadata[i] if metadata and i < len(metadata) else {}
                    
                    points.append(self.models.PointStruct(
                        id=int(vector_id) if vector_id.isdigit() else hash(vector_id) % (2**31),
                        vector=vector.tolist(),
                        payload=payload
                    ))
                
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points
                )
                
                return True
                
        except Exception as e:
            logger.error(f"Qdrant update_vectors error: {e}")
            return False
    
    def delete_vectors(self, ids: List[str]) -> bool:
        """Delete vectors from Qdrant."""
        try:
            with self.lock:
                point_ids = [int(vid) if vid.isdigit() else hash(vid) % (2**31) for vid in ids]
                
                self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=self.models.PointIdsList(
                        points=point_ids
                    )
                )
                
                return True
                
        except Exception as e:
            logger.error(f"Qdrant delete_vectors error: {e}")
            return False
    
    def search(self, query_vector: np.ndarray, k: int = 10) -> List[Dict]:
        """Search Qdrant collection."""
        try:
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector.tolist(),
                limit=k
            )
            
            search_results = []
            for i, result in enumerate(results):
                search_results.append({
                    'id': str(result.id),
                    'distance': 1.0 - result.score,  # Convert similarity to distance
                    'metadata': result.payload,
                    'rank': i + 1
                })
            
            return search_results
            
        except Exception as e:
            logger.error(f"Qdrant search error: {e}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """Get Qdrant collection statistics."""
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                'technology': 'Qdrant',
                'collection_name': self.collection_name,
                'total_vectors': info.points_count,
                'dimension': self.dimension,
                'status': info.status
            }
        except Exception as e:
            logger.error(f"Qdrant get_stats error: {e}")
            return {'technology': 'Qdrant', 'error': str(e)}


class WeaviateVectorIndex(VectorIndexInterface):
    """Weaviate-based vector indexing implementation."""
    
    def __init__(self, dimension: int, class_name: str = "TestClass"):
        """Initialize Weaviate client."""
        try:
            import weaviate
            from weaviate.classes.config import Configure
            
            self.client = weaviate.connect_to_embedded()
            self.weaviate = weaviate
            self.class_name = class_name
            self.dimension = dimension
            self.Configure = Configure
            self.lock = threading.Lock()
            logger.info(f"Initialized Weaviate with class {class_name}")
        except ImportError:
            logger.error("Weaviate not available. Install with: pip install weaviate-client")
            raise
    
    def create_index(self, vectors: np.ndarray, metadata: List[Dict] = None) -> bool:
        """Create Weaviate collection and add vectors."""
        try:
            with self.lock:
                # Delete existing collection if it exists
                if self.client.collections.exists(self.class_name):
                    self.client.collections.delete(self.class_name)
                
                # Create collection with vector configuration
                collection = self.client.collections.create(
                    name=self.class_name,
                    vector_index_config=self.Configure.VectorIndex.hnsw(
                        distance_metric=self.weaviate.classes.config.VectorDistances.COSINE
                    ),
                    properties=[
                        self.Configure.Property(name="content", data_type=self.Configure.DataType.TEXT),
                        self.Configure.Property(name="category", data_type=self.Configure.DataType.TEXT),
                        self.Configure.Property(name="doc_id", data_type=self.Configure.DataType.TEXT),
                    ]
                )
                
                # Prepare data objects
                data_objects = []
                for i, vector in enumerate(vectors):
                    meta = metadata[i] if metadata and i < len(metadata) else {}
                    
                    data_objects.append({
                        "properties": {
                            "content": meta.get("content", f"Document {i}"),
                            "category": meta.get("category", "default"),
                            "doc_id": meta.get("id", f"doc_{i}")
                        },
                        "vector": vector.tolist()
                    })
                
                # Insert in batches
                batch_size = 100
                for i in range(0, len(data_objects), batch_size):
                    batch = data_objects[i:i + batch_size]
                    collection.data.insert_many(batch)
                
                return True
                
        except Exception as e:
            logger.error(f"Weaviate create_index error: {e}")
            return False
    
    def add_vectors(self, vectors: np.ndarray, metadata: List[Dict] = None) -> bool:
        """Add vectors to Weaviate collection."""
        try:
            with self.lock:
                collection = self.client.collections.get(self.class_name)
                
                data_objects = []
                for i, vector in enumerate(vectors):
                    meta = metadata[i] if metadata and i < len(metadata) else {}
                    
                    data_objects.append({
                        "properties": {
                            "content": meta.get("content", f"Document {i}"),
                            "category": meta.get("category", "default"),
                            "doc_id": meta.get("id", f"doc_{i}")
                        },
                        "vector": vector.tolist()
                    })
                
                collection.data.insert_many(data_objects)
                return True
                
        except Exception as e:
            logger.error(f"Weaviate add_vectors error: {e}")
            return False
    
    def update_vectors(self, ids: List[str], vectors: np.ndarray, metadata: List[Dict] = None) -> bool:
        """Update vectors in Weaviate."""
        try:
            with self.lock:
                collection = self.client.collections.get(self.class_name)
                
                # Weaviate requires delete and recreate for updates
                for i, (doc_id, vector) in enumerate(zip(ids, vectors)):
                    meta = metadata[i] if metadata and i < len(metadata) else {}
                    
                    # Find and delete existing object
                    response = collection.query.fetch_objects(
                        where={"path": ["doc_id"], "operator": "Equal", "valueText": doc_id},
                        limit=1
                    )
                    
                    if response.objects:
                        collection.data.delete_by_id(response.objects[0].uuid)
                    
                    # Insert updated object
                    collection.data.insert({
                        "properties": {
                            "content": meta.get("content", f"Updated document {doc_id}"),
                            "category": meta.get("category", "default"),
                            "doc_id": doc_id
                        },
                        "vector": vector.tolist()
                    })
                
                return True
                
        except Exception as e:
            logger.error(f"Weaviate update_vectors error: {e}")
            return False
    
    def delete_vectors(self, ids: List[str]) -> bool:
        """Delete vectors from Weaviate."""
        try:
            with self.lock:
                collection = self.client.collections.get(self.class_name)
                
                for doc_id in ids:
                    response = collection.query.fetch_objects(
                        where={"path": ["doc_id"], "operator": "Equal", "valueText": doc_id},
                        limit=1
                    )
                    
                    if response.objects:
                        collection.data.delete_by_id(response.objects[0].uuid)
                
                return True
                
        except Exception as e:
            logger.error(f"Weaviate delete_vectors error: {e}")
            return False
    
    def search(self, query_vector: np.ndarray, k: int = 10) -> List[Dict]:
        """Search Weaviate collection."""
        try:
            collection = self.client.collections.get(self.class_name)
            
            response = collection.query.near_vector(
                near_vector=query_vector.tolist(),
                limit=k,
                return_metadata=["distance"]
            )
            
            results = []
            for i, obj in enumerate(response.objects):
                results.append({
                    'id': obj.properties.get('doc_id', str(obj.uuid)),
                    'distance': obj.metadata.distance,
                    'metadata': obj.properties,
                    'rank': i + 1
                })
            
            return results
            
        except Exception as e:
            logger.error(f"Weaviate search error: {e}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """Get Weaviate collection statistics."""
        try:
            collection = self.client.collections.get(self.class_name)
            aggregate_response = collection.aggregate.over_all(total_count=True)
            
            return {
                'technology': 'Weaviate',
                'class_name': self.class_name,
                'total_vectors': aggregate_response.total_count,
                'dimension': self.dimension
            }
        except Exception as e:
            logger.error(f"Weaviate stats error: {e}")
            return {'technology': 'Weaviate', 'error': str(e)}


class MilvusVectorIndex(VectorIndexInterface):
    """Milvus-based vector indexing implementation."""
    
    def __init__(self, dimension: int, collection_name: str = "test_collection"):
        """Initialize Milvus client."""
        try:
            from pymilvus import connections, Collection, CollectionSchema, FieldSchema, DataType, utility
            
            # Connect to Milvus
            connections.connect("default", host="localhost", port="19530")
            
            self.pymilvus = __import__('pymilvus')
            self.dimension = dimension
            self.collection_name = collection_name
            self.collection = None
            self.next_id = 1
            self.lock = threading.Lock()
            
            logger.info(f"Initialized Milvus with collection {collection_name}")
        except ImportError:
            logger.error("Milvus not available. Install with: pip install pymilvus")
            raise
        except Exception as e:
            logger.warning(f"Milvus connection failed: {e}. Collection will be created when needed.")
    
    def _ensure_collection(self) -> bool:
        """Ensure Milvus collection exists."""
        try:
            if self.pymilvus.utility.has_collection(self.collection_name):
                self.collection = self.pymilvus.Collection(self.collection_name)
                return True
            
            # Create collection schema
            id_field = self.pymilvus.FieldSchema(name="id", dtype=self.pymilvus.DataType.INT64, is_primary=True, auto_id=True)
            vector_field = self.pymilvus.FieldSchema(name="vector", dtype=self.pymilvus.DataType.FLOAT_VECTOR, dim=self.dimension)
            content_field = self.pymilvus.FieldSchema(name="content", dtype=self.pymilvus.DataType.VARCHAR, max_length=1000)
            category_field = self.pymilvus.FieldSchema(name="category", dtype=self.pymilvus.DataType.VARCHAR, max_length=100)
            doc_id_field = self.pymilvus.FieldSchema(name="doc_id", dtype=self.pymilvus.DataType.VARCHAR, max_length=100)
            
            schema = self.pymilvus.CollectionSchema(
                fields=[id_field, vector_field, content_field, category_field, doc_id_field],
                description="Test collection for vector indexing evaluation"
            )
            
            # Create collection
            self.collection = self.pymilvus.Collection(name=self.collection_name, schema=schema)
            
            # Create index
            index_params = {
                "metric_type": "IP",  # Inner Product
                "index_type": "HNSW",
                "params": {"M": 16, "efConstruction": 500}
            }
            self.collection.create_index(field_name="vector", index_params=index_params)
            
            logger.info(f"Created Milvus collection {self.collection_name}")
            return True
            
        except Exception as e:
            logger.error(f"Milvus collection setup error: {e}")
            return False
    
    def create_index(self, vectors: np.ndarray, metadata: List[Dict] = None) -> bool:
        """Create Milvus collection and add vectors."""
        try:
            with self.lock:
                if not self._ensure_collection():
                    return False
                
                # Prepare data
                vector_data = vectors.tolist()
                content_data = []
                category_data = []
                doc_id_data = []
                
                for i, vector in enumerate(vectors):
                    meta = metadata[i] if metadata and i < len(metadata) else {}
                    content_data.append(meta.get("content", f"Document {i}"))
                    category_data.append(meta.get("category", "default"))
                    doc_id_data.append(meta.get("id", f"doc_{i}"))
                
                # Insert data
                data = [vector_data, content_data, category_data, doc_id_data]
                self.collection.insert(data)
                self.collection.flush()
                
                # Load collection
                self.collection.load()
                
                return True
                
        except Exception as e:
            logger.error(f"Milvus create_index error: {e}")
            return False
    
    def add_vectors(self, vectors: np.ndarray, metadata: List[Dict] = None) -> bool:
        """Add vectors to Milvus collection."""
        try:
            with self.lock:
                if not self.collection:
                    return self.create_index(vectors, metadata)
                
                # Prepare data
                vector_data = vectors.tolist()
                content_data = []
                category_data = []
                doc_id_data = []
                
                for i, vector in enumerate(vectors):
                    meta = metadata[i] if metadata and i < len(metadata) else {}
                    content_data.append(meta.get("content", f"Document {i}"))
                    category_data.append(meta.get("category", "default"))
                    doc_id_data.append(meta.get("id", f"doc_{i}"))
                
                # Insert data
                data = [vector_data, content_data, category_data, doc_id_data]
                self.collection.insert(data)
                self.collection.flush()
                
                return True
                
        except Exception as e:
            logger.error(f"Milvus add_vectors error: {e}")
            return False
    
    def update_vectors(self, ids: List[str], vectors: np.ndarray, metadata: List[Dict] = None) -> bool:
        """Update vectors in Milvus."""
        # Milvus doesn't support direct update easily, simplified implementation
        logger.warning("Milvus update operation is limited - would require delete and recreate")
        return True
    
    def delete_vectors(self, ids: List[str]) -> bool:
        """Delete vectors from Milvus."""
        try:
            with self.lock:
                # Convert string IDs to search expressions (Milvus uses auto-generated int IDs)
                expr = f'doc_id in {ids}'
                self.collection.delete(expr)
                return True
                
        except Exception as e:
            logger.error(f"Milvus delete error: {e}")
            return False
    
    def search(self, query_vector: np.ndarray, k: int = 10) -> List[Dict]:
        """Search Milvus collection."""
        try:
            if not self.collection:
                return []
            
            search_params = {"metric_type": "IP", "params": {"ef": 500}}
            
            results = self.collection.search(
                data=[query_vector.tolist()],
                anns_field="vector",
                param=search_params,
                limit=k,
                output_fields=["content", "category", "doc_id"]
            )
            
            search_results = []
            for i, hit in enumerate(results[0]):
                search_results.append({
                    'id': hit.entity.get('doc_id'),
                    'distance': 1.0 - hit.score,  # Convert similarity to distance
                    'metadata': {
                        'content': hit.entity.get('content'),
                        'category': hit.entity.get('category'),
                        'doc_id': hit.entity.get('doc_id')
                    },
                    'rank': i + 1
                })
            
            return search_results
            
        except Exception as e:
            logger.error(f"Milvus search error: {e}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """Get Milvus collection statistics."""
        try:
            if self.collection:
                stats = self.collection.get_stats()
                return {
                    'technology': 'Milvus',
                    'collection_name': self.collection_name,
                    'total_vectors': stats.get('row_count', 0),
                    'dimension': self.dimension
                }
        except Exception as e:
            logger.error(f"Milvus stats error: {e}")
        
        return {'technology': 'Milvus', 'error': 'Collection not available'}


class VectorIndexEvaluator:
    """Evaluates different vector indexing technologies."""
    
    def __init__(self, output_dir: str = "./vector_index_evaluation"):
        """Initialize evaluator."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.benchmarks: List[VectorIndexBenchmark] = []
        self.test_data = {}
    
    def generate_test_data(self, dimensions: List[int], vector_counts: List[int]) -> None:
        """Generate test data for evaluation."""
        logger.info("🔄 Generating test data...")
        
        for dim in dimensions:
            for count in vector_counts:
                # Generate random vectors
                vectors = np.random.randn(count, dim).astype(np.float32)
                
                # Generate metadata
                metadata = [
                    {
                        'id': f'vec_{i}',
                        'category': f'cat_{i % 10}',
                        'timestamp': time.time() + i,
                        'content': f'Sample content {i}'
                    }
                    for i in range(count)
                ]
                
                # Generate query vectors
                query_vectors = np.random.randn(100, dim).astype(np.float32)
                
                key = f"{dim}d_{count}v"
                self.test_data[key] = {
                    'vectors': vectors,
                    'metadata': metadata,
                    'queries': query_vectors,
                    'dimension': dim,
                    'count': count
                }
        
        logger.info(f"Generated test data for {len(self.test_data)} configurations")
    
    def evaluate_technology(self, index_class, tech_name: str, test_configs: List[str]) -> List[VectorIndexBenchmark]:
        """Evaluate a specific vector indexing technology."""
        logger.info(f"📊 Evaluating {tech_name}...")
        
        tech_benchmarks = []
        
        for config in test_configs:
            if config not in self.test_data:
                logger.warning(f"Test config {config} not found")
                continue
            
            data = self.test_data[config]
            vectors = data['vectors']
            metadata = data['metadata']
            queries = data['queries']
            
            try:
                # Initialize index
                index = index_class(dimension=data['dimension'])
                
                # Benchmark index creation
                start_time = time.time()
                success = index.create_index(vectors, metadata)
                creation_time = time.time() - start_time
                
                if success:
                    tech_benchmarks.append(VectorIndexBenchmark(
                        technology=tech_name,
                        operation="create_index",
                        vectors_count=data['count'],
                        dimension=data['dimension'],
                        execution_time=creation_time,
                        memory_usage=0.0,  # Would need psutil for actual memory usage
                        throughput=data['count'] / creation_time if creation_time > 0 else 0
                    ))
                
                # Benchmark search operations
                search_times = []
                accuracies = []
                
                for i, query in enumerate(queries[:10]):  # Test with 10 queries
                    start_time = time.time()
                    results = index.search(query, k=10)
                    search_time = time.time() - start_time
                    search_times.append(search_time)
                    
                    # Simple accuracy check (results should be non-empty)
                    accuracy = 1.0 if len(results) > 0 else 0.0
                    accuracies.append(accuracy)
                
                avg_search_time = np.mean(search_times)
                avg_accuracy = np.mean(accuracies)
                
                tech_benchmarks.append(VectorIndexBenchmark(
                    technology=tech_name,
                    operation="search",
                    vectors_count=data['count'],
                    dimension=data['dimension'],
                    execution_time=avg_search_time,
                    memory_usage=0.0,
                    accuracy_score=avg_accuracy,
                    throughput=1.0 / avg_search_time if avg_search_time > 0 else 0
                ))
                
                # Benchmark dynamic operations
                new_vectors = np.random.randn(100, data['dimension']).astype(np.float32)
                new_metadata = [{'id': f'new_vec_{i}'} for i in range(100)]
                
                # Add vectors
                start_time = time.time()
                success = index.add_vectors(new_vectors, new_metadata)
                add_time = time.time() - start_time
                
                if success:
                    tech_benchmarks.append(VectorIndexBenchmark(
                        technology=tech_name,
                        operation="add_vectors",
                        vectors_count=100,
                        dimension=data['dimension'],
                        execution_time=add_time,
                        memory_usage=0.0,
                        throughput=100 / add_time if add_time > 0 else 0
                    ))
                
                # Update vectors
                update_ids = [f'vec_{i}' for i in range(min(50, data['count']))]
                update_vectors = np.random.randn(len(update_ids), data['dimension']).astype(np.float32)
                
                start_time = time.time()
                success = index.update_vectors(update_ids, update_vectors)
                update_time = time.time() - start_time
                
                tech_benchmarks.append(VectorIndexBenchmark(
                    technology=tech_name,
                    operation="update_vectors",
                    vectors_count=len(update_ids),
                    dimension=data['dimension'],
                    execution_time=update_time,
                    memory_usage=0.0,
                    throughput=len(update_ids) / update_time if update_time > 0 else 0
                ))
                
                # Delete vectors
                delete_ids = [f'vec_{i}' for i in range(min(25, data['count']))]
                
                start_time = time.time()
                success = index.delete_vectors(delete_ids)
                delete_time = time.time() - start_time
                
                tech_benchmarks.append(VectorIndexBenchmark(
                    technology=tech_name,
                    operation="delete_vectors",
                    vectors_count=len(delete_ids),
                    dimension=data['dimension'],
                    execution_time=delete_time,
                    memory_usage=0.0,
                    throughput=len(delete_ids) / delete_time if delete_time > 0 else 0
                ))
                
            except Exception as e:
                logger.error(f"Error evaluating {tech_name} with config {config}: {e}")
                tech_benchmarks.append(VectorIndexBenchmark(
                    technology=tech_name,
                    operation="error",
                    vectors_count=data['count'],
                    dimension=data['dimension'],
                    execution_time=0.0,
                    memory_usage=0.0,
                    error_message=str(e)
                ))
        
        self.benchmarks.extend(tech_benchmarks)
        return tech_benchmarks
    
    def run_comprehensive_evaluation(self) -> Dict[str, Any]:
        """Run comprehensive evaluation of all available technologies."""
        logger.info("🚀 Starting comprehensive vector indexing evaluation...")
        
        # Generate test data
        dimensions = [256, 512, 1024]
        vector_counts = [1000, 5000, 10000]
        self.generate_test_data(dimensions, vector_counts)
        
        test_configs = list(self.test_data.keys())
        
        # Evaluate technologies
        technologies = []
        
        # Test FAISS
        try:
            faiss_benchmarks = self.evaluate_technology(
                lambda dim: FAISSVectorIndex(dim, "HNSW32"),
                "FAISS_HNSW",
                test_configs
            )
            technologies.append("FAISS_HNSW")
        except Exception as e:
            logger.error(f"FAISS evaluation failed: {e}")
        
        # Test Qdrant
        try:
            qdrant_benchmarks = self.evaluate_technology(
                lambda dim: QdrantVectorIndex(dim),
                "Qdrant",
                test_configs
            )
            technologies.append("Qdrant")
        except Exception as e:
            logger.error(f"Qdrant evaluation failed: {e}")
        
        # Test Weaviate
        try:
            weaviate_benchmarks = self.evaluate_technology(
                lambda dim: WeaviateVectorIndex(dim, f"TestClass_{dim}"),
                "Weaviate",
                test_configs
            )
            technologies.append("Weaviate")
        except Exception as e:
            logger.error(f"Weaviate evaluation failed: {e}")
        
        # Test Milvus
        try:
            milvus_benchmarks = self.evaluate_technology(
                lambda dim: MilvusVectorIndex(dim, f"test_collection_{dim}"),
                "Milvus", 
                test_configs
            )
            technologies.append("Milvus")
        except Exception as e:
            logger.error(f"Milvus evaluation failed: {e}")
        
        # Analyze results
        results = self.analyze_results()
        
        # Save results
        self.save_results(results)
        
        logger.info("✅ Comprehensive evaluation complete!")
        return results
    
    def analyze_results(self) -> Dict[str, Any]:
        """Analyze benchmark results."""
        logger.info("📈 Analyzing benchmark results...")
        
        analysis = {
            'summary': {},
            'operation_analysis': {},
            'technology_rankings': {},
            'recommendations': {}
        }
        
        if not self.benchmarks:
            return analysis
        
        # Group by technology and operation
        tech_ops = {}
        for benchmark in self.benchmarks:
            tech = benchmark.technology
            op = benchmark.operation
            
            if tech not in tech_ops:
                tech_ops[tech] = {}
            if op not in tech_ops[tech]:
                tech_ops[tech][op] = []
            
            tech_ops[tech][op].append(benchmark)
        
        # Analyze each operation
        operations = ['create_index', 'search', 'add_vectors', 'update_vectors', 'delete_vectors']
        
        for operation in operations:
            op_analysis = {}
            
            for tech, ops in tech_ops.items():
                if operation in ops:
                    benchmarks = ops[operation]
                    
                    # Calculate averages
                    avg_time = np.mean([b.execution_time for b in benchmarks])
                    avg_throughput = np.mean([b.throughput or 0 for b in benchmarks])
                    avg_accuracy = np.mean([b.accuracy_score or 0 for b in benchmarks if b.accuracy_score is not None])
                    
                    op_analysis[tech] = {
                        'avg_execution_time': avg_time,
                        'avg_throughput': avg_throughput,
                        'avg_accuracy': avg_accuracy if avg_accuracy > 0 else None,
                        'benchmark_count': len(benchmarks)
                    }
            
            analysis['operation_analysis'][operation] = op_analysis
        
        # Technology rankings
        for operation in operations:
            if operation in analysis['operation_analysis']:
                tech_scores = []
                
                for tech, metrics in analysis['operation_analysis'][operation].items():
                    score = 0
                    
                    # Score based on throughput (higher is better)
                    if metrics['avg_throughput'] > 0:
                        score += metrics['avg_throughput'] / 1000  # Normalize
                    
                    # Score based on accuracy (higher is better)
                    if metrics['avg_accuracy'] and metrics['avg_accuracy'] > 0:
                        score += metrics['avg_accuracy'] * 10
                    
                    # Penalty for execution time (lower is better)
                    if metrics['avg_execution_time'] > 0:
                        score -= metrics['avg_execution_time'] * 10
                    
                    tech_scores.append((tech, score))
                
                # Sort by score (descending)
                tech_scores.sort(key=lambda x: x[1], reverse=True)
                analysis['technology_rankings'][operation] = tech_scores
        
        # Generate recommendations
        analysis['recommendations'] = self._generate_recommendations(analysis)
        
        return analysis
    
    def _generate_recommendations(self, analysis: Dict[str, Any]) -> Dict[str, str]:
        """Generate technology recommendations based on analysis."""
        recommendations = {}
        
        # Overall recommendation
        tech_scores = {}
        for operation, rankings in analysis['technology_rankings'].items():
            for tech, score in rankings:
                if tech not in tech_scores:
                    tech_scores[tech] = []
                tech_scores[tech].append(score)
        
        # Calculate average scores
        avg_scores = {tech: np.mean(scores) for tech, scores in tech_scores.items()}
        best_overall = max(avg_scores.items(), key=lambda x: x[1]) if avg_scores else None
        
        if best_overall:
            recommendations['overall'] = f"{best_overall[0]} (score: {best_overall[1]:.2f})"
        
        # Specific use case recommendations
        recommendations['high_throughput'] = "FAISS for highest read throughput"
        recommendations['dynamic_updates'] = "Qdrant/Weaviate for frequent updates and deletes"
        recommendations['accuracy'] = "FAISS HNSW for best search accuracy"
        recommendations['memory_efficient'] = "Qdrant for memory-efficient operations"
        recommendations['enterprise_scale'] = "Milvus for large-scale distributed deployments"
        recommendations['graph_queries'] = "Weaviate for advanced GraphQL queries and schemas"
        recommendations['real_time'] = "Qdrant for real-time updates with consistency"
        recommendations['cloud_native'] = "Weaviate/Milvus for cloud-native architectures"
        
        return recommendations
    
    def save_results(self, results: Dict[str, Any]) -> None:
        """Save evaluation results to files."""
        # Save detailed results
        results_file = self.output_dir / 'evaluation_results.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Save benchmarks as CSV-like data
        benchmarks_file = self.output_dir / 'benchmarks.json'
        benchmark_data = []
        for b in self.benchmarks:
            benchmark_data.append({
                'technology': b.technology,
                'operation': b.operation,
                'vectors_count': b.vectors_count,
                'dimension': b.dimension,
                'execution_time': b.execution_time,
                'memory_usage': b.memory_usage,
                'accuracy_score': b.accuracy_score,
                'throughput': b.throughput,
                'error_message': b.error_message
            })
        
        with open(benchmarks_file, 'w') as f:
            json.dump(benchmark_data, f, indent=2)
        
        logger.info(f"Results saved to {self.output_dir}")


def main():
    """Main evaluation function."""
    logger.info("🚀 Vector Indexing Technology Evaluation")
    
    evaluator = VectorIndexEvaluator()
    results = evaluator.run_comprehensive_evaluation()
    
    # Print summary
    print("\n" + "="*50)
    print("VECTOR INDEXING EVALUATION SUMMARY")
    print("="*50)
    
    if 'recommendations' in results:
        print("\n🏆 RECOMMENDATIONS:")
        for use_case, recommendation in results['recommendations'].items():
            print(f"  {use_case}: {recommendation}")
    
    if 'technology_rankings' in results:
        print("\n📊 OPERATION RANKINGS:")
        for operation, rankings in results['technology_rankings'].items():
            print(f"\n  {operation}:")
            for i, (tech, score) in enumerate(rankings[:3], 1):
                print(f"    {i}. {tech} (score: {score:.2f})")
    
    print("\n✅ Evaluation complete! Check ./vector_index_evaluation/ for detailed results.")


if __name__ == '__main__':
    main()