#!/usr/bin/env python3
"""
Pipeline Validation Module

Ensures data consistency between chunks, embeddings, vector database, and synthetic datasets.
Prevents the mismatch issue where synthetic datasets reference chunks not in the vector database.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import chromadb
import numpy as np
from utils.workflow_paths import get_root, get_workflow_dirs

logger = logging.getLogger(__name__)


class PipelineValidator:
    """Validates consistency across the entire RAG pipeline"""

     # Class-level cache for ChromaDB clients (same pattern as VectorDatabaseManager)
    _client_cache: Dict[str, Any] = {}

    @classmethod
    def reset_client_cache(cls):
        """Reset the client cache to clear all cached ChromaDB clients"""
        cls._client_cache.clear()

    def __init__(self, vector_db_path: str = "./simple_vector_db"):
        self.vector_db_path = Path(vector_db_path)
        self.client = None
        if self.vector_db_path.exists():
            # First, try to use VectorDatabaseManager's client creation method
            # This ensures we use the same settings and avoid conflicts
            try:
                # Try relative import first (works when called from same package)
                try:
                    from .vector_db_manager import VectorDatabaseManager
                except ImportError:
                    # Fallback to absolute import (works when called from elsewhere)
                    try:
                        from vector_db_manager import VectorDatabaseManager
                    except ImportError:
                        # Try importing from AutoRAG
                        try:
                            import sys
                            import os
                            lab_path = Path(__file__).parent.parent
                            if str(lab_path) not in sys.path:
                                sys.path.insert(0, str(lab_path))
                            from AutoRAG.vector_db_manager import VectorDatabaseManager
                        except ImportError:
                            VectorDatabaseManager = None
                
                if VectorDatabaseManager is not None:
                    # Use VectorDatabaseManager's method to get/create client
                    # This ensures same settings and proper caching
                    self.client = VectorDatabaseManager.get_or_create_client(str(self.vector_db_path))
                    cache_key = str(self.vector_db_path.absolute())
                    self._client_cache[cache_key] = self.client
                    logger.info(f"Successfully created/reused ChromaDB client via VectorDatabaseManager for validation")
                else:
                    raise ImportError("Could not import VectorDatabaseManager")
                    
            except (ImportError, Exception) as e:
                # Fallback: create client with same settings as VectorDatabaseManager
                logger.warning(f"Could not use VectorDatabaseManager, creating client directly: {e}")
                try:
                    from chromadb.config import Settings
                    cache_key = str(self.vector_db_path.absolute())
                    if cache_key in self._client_cache:
                        self.client = self._client_cache[cache_key]
                        logger.debug(f"Reusing cached ChromaDB client for validation: {self.vector_db_path}")
                    else:
                        # Use same settings as VectorDatabaseManager
                        self.client = chromadb.PersistentClient(
                            path=str(self.vector_db_path),
                            settings=Settings(
                                anonymized_telemetry=False,
                                allow_reset=True
                            )
                        )
                        self._client_cache[cache_key] = self.client
                        logger.debug(f"Created new ChromaDB client for validation with compatible settings: {self.vector_db_path}")
                except Exception as fallback_error:
                    logger.error(f"Failed to create ChromaDB client: {fallback_error}")
                    self.client = None
        else:
            logger.warning(f"Vector database path does not exist: {self.vector_db_path}")

    @staticmethod
    def _infer_chunking_method(name: str) -> Optional[str]:
        """Infer the chunking method from a collection or file name.

        Checks for known chunking method keywords in the name.
        Returns 'semantic', 'recursive', 'propositional', or None.
        """
        for method in ("semantic", "recursive", "propositional"):
            if method in name:
                return method
        return None

    def _load_chunks_for_method(
        self, chunks_file: str, method: str
    ) -> Optional[List[Dict]]:
        """Load the chunks file matching *method* from the same directory as *chunks_file*.

        If the directory contains ``<method>_chunks.json`` it is loaded; otherwise
        returns ``None``.
        """
        chunks_dir = Path(chunks_file).parent
        method_file = chunks_dir / f"{method}_chunks.json"
        if not method_file.exists():
            return None
        with open(method_file, "r") as f:
            content = f.read()
            try:
                import json_repair
                return json_repair.loads(content)
            except ImportError:
                return json.loads(content)

    @staticmethod
    def _extract_chunk_ids(chunks: List[Dict]) -> set:
        """Return a set of string chunk IDs from a chunks list."""
        ids = set()
        for i, chunk in enumerate(chunks):
            chunk_id = chunk.get("chunk_id", chunk.get("id", i))
            ids.add(str(chunk_id) if chunk_id is not None else str(i))
        return ids

    def validate_chunk_coverage(
        self,
        chunks_file: str,
        collection_names: List[str],
        workflow_id: Optional[str] = None,
        document_ids: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Validate that all chunks have corresponding embeddings in vector database.

        Each collection is compared against the chunks file that matches its
        chunking method (e.g. ``pubmedbert_semantic`` is compared against
        ``semantic_chunks.json``).  If no method-specific file is found the
        provided *chunks_file* is used as fallback.

        When document_ids is provided, scope checks to those documents (matches retrieval
        scoping). Otherwise workflow_id is used for metadata filtering if provided.

        Args:
            chunks_file: Path to chunks JSON file (used as default / fallback)
            collection_names: List of collection names to check
            workflow_id: Optional workflow ID for metadata filter (legacy)
            document_ids: Optional list of document IDs to scope to (aligns with retrieval)

        Returns:
            Validation results with coverage statistics
        """
        results = {
            "valid": True,
            "total_chunks": 0,
            "collections_checked": len(collection_names),
            "coverage_per_collection": {},
            "missing_chunks": {},
            "errors": []
        }

        try:
            # Load the default chunks file (fallback)
            with open(chunks_file, 'r') as f:
                content = f.read()
                try:
                    import json_repair
                    default_chunks = json_repair.loads(content)
                except ImportError:
                    default_chunks = json.loads(content)

            default_method = self._infer_chunking_method(Path(chunks_file).name)
            default_expected = self._extract_chunk_ids(default_chunks)
            results["total_chunks"] = len(default_chunks)

            # Cache per-method chunks to avoid re-reading
            method_chunks_cache: Dict[str, set] = {}
            if default_method:
                method_chunks_cache[default_method] = default_expected

            logger.info(f"Default chunks file ({default_method or 'unknown'} method): "
                        f"{len(default_expected)} unique chunk IDs from {len(default_chunks)} chunks")

            # Check each collection
            if not self.client:
                results["valid"] = False
                results["errors"].append("Vector database client not available")
                return results

            for collection_name in collection_names:
                try:
                    collection = self.client.get_collection(collection_name)

                    # Determine which chunk IDs to expect for THIS collection
                    col_method = self._infer_chunking_method(collection_name)
                    if col_method and col_method not in method_chunks_cache:
                        method_specific = self._load_chunks_for_method(chunks_file, col_method)
                        if method_specific is not None:
                            method_chunks_cache[col_method] = self._extract_chunk_ids(method_specific)
                        else:
                            # No file for this method; fall back to default
                            method_chunks_cache[col_method] = default_expected

                    expected_chunk_ids = (
                        method_chunks_cache.get(col_method, default_expected)
                        if col_method
                        else default_expected
                    )

                    # Scope by document_id when provided (matches retrieval); else optional workflow_id
                    try:
                        if document_ids:
                            all_docs = collection.get(
                                where={"document_id": {"$in": document_ids}},
                                include=['metadatas']
                            )
                        elif workflow_id:
                            try:
                                all_docs = collection.get(
                                    where={"workflow_id": workflow_id},
                                    include=['metadatas']
                                )
                            except Exception:
                                all_docs = collection.get(include=['metadatas'])
                        else:
                            all_docs = collection.get(include=['metadatas'])
                    except Exception as e:
                        logger.warning(f"Error querying collection {collection_name}: {e}, trying fallback")
                        all_docs = collection.get(include=['metadatas'])

                    # Extract chunk IDs from metadata (scope by document_id or workflow_id when set)
                    found_chunk_ids = set()
                    for meta in all_docs.get('metadatas', []):
                        if not meta:
                            continue
                        if document_ids and meta.get('document_id') not in document_ids:
                            continue
                        if workflow_id and not document_ids and meta.get('workflow_id') != workflow_id:
                            continue
                        chunk_id = meta.get('chunk_id') or meta.get('original_chunk_id')
                        if chunk_id is not None:
                            # Convert to string for consistent comparison
                            found_chunk_ids.add(str(chunk_id))

                    # Calculate coverage
                    missing = expected_chunk_ids - found_chunk_ids
                    coverage_percent = (len(found_chunk_ids) / len(expected_chunk_ids) * 100) if expected_chunk_ids else 0

                    results["coverage_per_collection"][collection_name] = {
                        "found_chunks": len(found_chunk_ids),
                        "expected_chunks": len(expected_chunk_ids),
                        "coverage_percent": round(coverage_percent, 2),
                        "missing_count": len(missing)
                    }

                    if missing:
                        results["missing_chunks"][collection_name] = sorted(list(missing))[:100]  # Store first 100
                        results["valid"] = False
                        logger.warning(f"❌ Collection {collection_name}: Only {coverage_percent:.1f}% coverage ({len(found_chunk_ids)}/{len(expected_chunk_ids)})")
                    else:
                        logger.info(f"✅ Collection {collection_name}: 100% coverage ({len(found_chunk_ids)} chunks)")

                except Exception as e:
                    error_msg = f"Error checking collection {collection_name}: {e}"
                    results["errors"].append(error_msg)
                    logger.error(error_msg)
                    results["valid"] = False

            return results

        except Exception as e:
            logger.error(f"Error validating chunk coverage: {e}")
            results["valid"] = False
            results["errors"].append(str(e))
            return results

    def validate_synthetic_dataset_compatibility(
        self,
        synthetic_dataset_file: str,
        chunks_file: str,
        collection_names: List[str],
        workflow_id: Optional[str] = None,
        document_ids: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Validate that synthetic dataset is compatible with vector database.

        When document_ids is provided, scope checks to those documents (matches retrieval).

        Args:
            synthetic_dataset_file: Path to synthetic dataset JSON
            chunks_file: Path to chunks JSON file
            collection_names: List of collection names to check
            workflow_id: Optional workflow ID (legacy filter)
            document_ids: Optional list of document IDs to scope to (aligns with retrieval)

        Returns:
            Validation results with compatibility status
        """
        results = {
            "valid": True,
            "total_questions": 0,
            "retrievable_questions": 0,
            "unretrievable_questions": 0,
            "coverage_percent": 0.0,
            "missing_chunk_ids": [],
            "affected_questions": [],
            "errors": []
        }

        try:
            # Load synthetic dataset
            with open(synthetic_dataset_file, 'r') as f:
                questions = json.load(f)

            results["total_questions"] = len(questions)

            # Load chunks to get expected chunk IDs
            with open(chunks_file, 'r') as f:
                content = f.read()
                try:
                    import json_repair
                    chunks = json_repair.loads(content)
                except ImportError:
                    chunks = json.loads(content)

            available_chunk_ids = set()
            for chunk in chunks:
                chunk_id = chunk.get('chunk_id', chunk.get('id'))
                if chunk_id is not None:
                    # Convert to string for consistent comparison
                    available_chunk_ids.add(str(chunk_id))

            # Check vector database coverage
            if not self.client:
                results["valid"] = False
                results["errors"].append("Vector database client not available")
                return results

            # Pick a representative collection that matches the chunks file's
            # chunking method.  The synthetic dataset was generated from a
            # specific chunking method (e.g. semantic) so we must compare against
            # a collection that stores the same chunk IDs.
            chunks_method = self._infer_chunking_method(Path(chunks_file).name)
            representative = None
            if chunks_method and collection_names:
                for cn in collection_names:
                    if self._infer_chunking_method(cn) == chunks_method:
                        representative = cn
                        break
            if representative is None and collection_names:
                representative = collection_names[0]

            if representative:
                logger.info(f"Using representative collection '{representative}' "
                            f"(chunks method: {chunks_method or 'unknown'})")
                try:
                    collection = self.client.get_collection(representative)
                    
                    # Scope by document_id when provided (matches retrieval); else optional workflow_id
                    try:
                        if document_ids:
                            all_docs = collection.get(
                                where={"document_id": {"$in": document_ids}},
                                include=['metadatas']
                            )
                        elif workflow_id:
                            try:
                                all_docs = collection.get(
                                    where={"workflow_id": workflow_id},
                                    include=['metadatas']
                                )
                            except Exception:
                                all_docs = collection.get(include=['metadatas'])
                        else:
                            all_docs = collection.get(include=['metadatas'])
                    except Exception as e:
                        logger.warning(f"Error querying collection {representative}: {e}, trying fallback")
                        all_docs = collection.get(include=['metadatas'])

                    embedded_chunk_ids = set()
                    for meta in all_docs.get('metadatas', []):
                        if not meta:
                            continue
                        if document_ids and meta.get('document_id') not in document_ids:
                            continue
                        if workflow_id and not document_ids and meta.get('workflow_id') != workflow_id:
                            continue
                        chunk_id = meta.get('chunk_id') or meta.get('original_chunk_id')
                        if chunk_id is not None:
                            # Convert to string for consistent comparison
                            embedded_chunk_ids.add(str(chunk_id))

                    logger.info(f"Vector DB has {len(embedded_chunk_ids)} embedded chunks")
                    logger.info(f"Chunks file has {len(available_chunk_ids)} chunks")
                    
                    # Log document IDs for debugging
                    chunks_file_doc_ids = set()
                    for chunk in chunks:
                        doc_id = chunk.get('document_id') or chunk.get('document_name', '')
                        if doc_id:
                            chunks_file_doc_ids.add(str(doc_id))
                    logger.info(f"Chunks file document IDs: {sorted(chunks_file_doc_ids)}")
                    
                    # Get sample document IDs from vector DB
                    db_doc_ids = set()
                    for meta in all_docs.get('metadatas', [])[:20]:  # Check first 20
                        doc_id = meta.get('document_id', '')
                        if doc_id:
                            db_doc_ids.add(str(doc_id))
                    logger.info(f"Vector DB document IDs (sample): {sorted(db_doc_ids)}")

                except Exception as e:
                    logger.error(f"Error accessing vector database: {e}")
                    results["valid"] = False
                    results["errors"].append(f"Vector DB access error: {e}")
                    return results
            else:
                results["valid"] = False
                results["errors"].append("No collections specified for validation")
                return results

            # Handle empty dataset
            if not questions or len(questions) == 0:
                results["valid"] = False
                results["errors"].append("Synthetic dataset is empty - no questions to validate")
                logger.error("❌ Synthetic dataset validation FAILED: Dataset is empty")
                return results

            # Check each question.
            # Separate "empty context" (data quality warning, does not block
            # evaluation) from "broken references" (chunk IDs that should be in
            # the vector DB but are not — this is the real pipeline failure).
            retrievable_count = 0
            unretrievable_count = 0
            empty_context_count = 0
            questions_with_context = 0
            missing_chunks = set()
            affected_questions = []

            for q in questions:
                context_ids = q.get('context', [])
                if not context_ids:
                    # Questions generated without context — data quality issue,
                    # not a pipeline integrity failure.
                    empty_context_count += 1
                    continue

                questions_with_context += 1

                # Resolve context references to chunk IDs for validation.
                # Context values may be:
                #   - integers: list-position indices into the chunks file
                #   - strings: literal chunk IDs (legacy format)
                context_ids_str = []
                for cid in context_ids:
                    if isinstance(cid, int) or (isinstance(cid, str) and cid.isdigit()):
                        # Integer index into chunks list
                        idx = int(cid)
                        if 0 <= idx < len(chunks):
                            resolved_id = chunks[idx].get('chunk_id', chunks[idx].get('id'))
                            if resolved_id is not None:
                                cid_str = str(resolved_id)
                                if cid_str.startswith('chunk_'):
                                    cid_str = cid_str[6:]
                                context_ids_str.append(cid_str)
                        # Out-of-range index: skip (will be caught as missing)
                    else:
                        cid_str = str(cid)
                        if cid_str.startswith('chunk_'):
                            cid_str = cid_str[6:]
                        context_ids_str.append(cid_str)

                # Check if ALL context chunks are embedded
                all_embedded = True
                for cid_str in context_ids_str:
                    if cid_str in embedded_chunk_ids:
                        continue
                    if f"chunk_{cid_str}" in embedded_chunk_ids:
                        continue
                    all_embedded = False
                    break

                if all_embedded:
                    retrievable_count += 1
                else:
                    unretrievable_count += 1
                    # Find missing chunks (check both prefixed and non-prefixed)
                    missing_for_question = []
                    for cid_str in context_ids_str:
                        if cid_str not in embedded_chunk_ids and f"chunk_{cid_str}" not in embedded_chunk_ids:
                            missing_for_question.append(cid_str)
                    missing_chunks.update(missing_for_question)

                    if len(affected_questions) < 10:  # Store first 10 examples
                        affected_questions.append({
                            "question_id": q.get('id', 'unknown'),
                            "question": q.get('question', '')[:100],
                            "missing_chunks": missing_for_question
                        })

            results["retrievable_questions"] = retrievable_count
            results["unretrievable_questions"] = unretrievable_count
            results["empty_context_questions"] = empty_context_count
            results["coverage_percent"] = round((retrievable_count / len(questions) * 100) if questions else 0, 2)
            results["missing_chunk_ids"] = sorted(list(missing_chunks))[:100]  # First 100
            results["affected_questions"] = affected_questions

            # Validation fails only when questions WITH context references
            # cannot find their chunks in the vector DB (pipeline integrity).
            # Questions with empty context are a data quality issue — warn but
            # don't block evaluation.
            if unretrievable_count > 0:
                results["valid"] = False
                logger.error(f"❌ Synthetic dataset validation FAILED:")
                logger.error(f"   {unretrievable_count}/{questions_with_context} questions with context ({100*unretrievable_count/max(questions_with_context,1):.1f}%) cannot retrieve context")
                logger.error(f"   Missing {len(missing_chunks)} chunk IDs from vector database")
            else:
                results["valid"] = True
                logger.info(f"✅ Synthetic dataset validation PASSED: All {questions_with_context} questions with context can retrieve their chunks")

            if empty_context_count > 0:
                logger.warning(f"⚠️  {empty_context_count}/{len(questions)} questions have empty context (data quality issue, does not block evaluation)")

            return results

        except Exception as e:
            logger.error(f"Error validating synthetic dataset compatibility: {e}")
            results["valid"] = False
            results["errors"].append(str(e))
            return results

    def validate_workflow_completeness(
        self,
        workflow_id: str,
        workflow_results_dir: Optional[Path] = None
    ) -> Dict[str, Any]:
        """
        Validate that a workflow has all required components for evaluation.

        Args:
            workflow_id: Workflow identifier
            workflow_results_dir: Directory containing workflow results

        Returns:
            Validation results
        """
        base_root = Path(workflow_results_dir) if workflow_results_dir else get_root(create=False)
        workflow_dirs = get_workflow_dirs(workflow_id, base_dir=base_root, create=False)
        chunks_dir = workflow_dirs["chunks_dir"]
        synthetic_dir = workflow_dirs["synthetic_dir"]

        results = {
            "valid": True,
            "workflow_id": workflow_id,
            "components_found": [],
            "components_missing": [],
            "errors": []
        }

        # Check for chunks file
        chunk_candidates = []
        for method in ["semantic", "recursive", "propositional"]:
            chunk_candidates.extend([
                chunks_dir / f"{method}_chunks.json",
                chunks_dir / f"{method}_chunks_{workflow_id}.json",
            ])
        chunk_candidates.extend(sorted(chunks_dir.glob("*_chunks.json")))

        chunks_found = False
        for chunk_file in chunk_candidates:
            if chunk_file.exists():
                chunks_found = True
                try:
                    rel_path = chunk_file.relative_to(workflow_dirs["workflow_dir"])
                except ValueError:
                    rel_path = chunk_file
                results["components_found"].append(f"chunks: {rel_path}")
                break

        if not chunks_found:
            results["valid"] = False
            results["components_missing"].append("chunks file")

        # Check for synthetic dataset
        synthetic_candidates = [
            synthetic_dir / f"synthetic-questions_{workflow_id}.json",
            synthetic_dir / f"evaluation-set_{workflow_id}.json",
        ]
        synthetic_candidates.extend(sorted(synthetic_dir.glob("synthetic-questions_*.json")))
        synthetic_candidates.extend(sorted(synthetic_dir.glob("evaluation-set_*.json")))

        synthetic_found = False
        for synthetic_file in synthetic_candidates:
            if synthetic_file.exists():
                synthetic_found = True
                try:
                    rel_path = synthetic_file.relative_to(workflow_dirs["workflow_dir"])
                except ValueError:
                    rel_path = synthetic_file
                results["components_found"].append(f"synthetic_dataset: {rel_path}")
                break

        if not synthetic_found:
            results["valid"] = False
            results["components_missing"].append("synthetic dataset")

        # Check for vector database embeddings
        if self.client:
            try:
                collections = [c.name for c in self.client.list_collections()]
                if collections:
                    results["components_found"].append(f"vector_db: {len(collections)} collections")
                else:
                    results["valid"] = False
                    results["components_missing"].append("vector database collections")
            except Exception as e:
                results["errors"].append(f"Error checking vector database: {e}")
                results["valid"] = False
        else:
            results["components_missing"].append("vector database connection")

        return results


def validate_before_evaluation(
    workflow_id: str,
    chunks_file: str,
    synthetic_dataset_file: str,
    collection_names: List[str],
    vector_db_path: str = "./simple_vector_db",
    document_ids: Optional[List[str]] = None
) -> Tuple[bool, Dict[str, Any]]:
    """
    Comprehensive validation before running evaluation.

    When document_ids is provided, validation scopes to those documents (same as retrieval).
    Caller should pass registry document IDs from get_documents_for_workflow(workflow_id).

    Args:
        workflow_id: Workflow identifier
        chunks_file: Path to chunks JSON file
        synthetic_dataset_file: Path to synthetic dataset JSON
        collection_names: List of vector database collection names
        vector_db_path: Path to vector database
        document_ids: Optional list of document IDs to scope to (aligns with retrieval)

    Returns:
        Tuple of (validation_passed, detailed_results)
    """
    logger.info("=" * 70)
    logger.info("Starting Pre-Evaluation Validation")
    logger.info("=" * 70)

    validator = PipelineValidator(vector_db_path)

    # Validation 1: Chunk coverage in vector database (scoped by document_ids when provided)
    logger.info("\n1. Validating chunk coverage in vector database...")
    chunk_coverage = validator.validate_chunk_coverage(
        chunks_file, collection_names, workflow_id, document_ids=document_ids
    )

    # Validation 2: Synthetic dataset compatibility (scoped by document_ids when provided)
    logger.info("\n2. Validating synthetic dataset compatibility...")
    dataset_compatibility = validator.validate_synthetic_dataset_compatibility(
        synthetic_dataset_file,
        chunks_file,
        collection_names,
        workflow_id,
        document_ids=document_ids
    )

    # Validation 3: Workflow completeness
    logger.info("\n3. Validating workflow completeness...")
    workflow_completeness = validator.validate_workflow_completeness(workflow_id)

    # Aggregate results
    all_valid = (
        chunk_coverage["valid"] and
        dataset_compatibility["valid"] and
        workflow_completeness["valid"]
    )

    detailed_results = {
        "overall_valid": all_valid,
        "chunk_coverage": chunk_coverage,
        "dataset_compatibility": dataset_compatibility,
        "workflow_completeness": workflow_completeness
    }

    # Report results
    logger.info("\n" + "=" * 70)
    if all_valid:
        logger.info("✅ ALL VALIDATIONS PASSED")
        logger.info("   Pipeline is ready for evaluation")
    else:
        logger.error("❌ VALIDATION FAILED")
        logger.error("   Pipeline is NOT ready for evaluation")
        logger.error("\n   Issues found:")

        if not chunk_coverage["valid"]:
            logger.error(f"   - Chunk coverage: Incomplete embeddings in vector database")
            for collection, stats in chunk_coverage.get("coverage_per_collection", {}).items():
                if stats["coverage_percent"] < 100:
                    logger.error(f"     {collection}: {stats['coverage_percent']:.1f}% coverage")

        if not dataset_compatibility["valid"]:
            logger.error(f"   - Dataset compatibility: {dataset_compatibility['unretrievable_questions']} questions cannot retrieve context")

        if not workflow_completeness["valid"]:
            logger.error(f"   - Workflow completeness: Missing components: {workflow_completeness['components_missing']}")

    logger.info("=" * 70)

    return all_valid, detailed_results


if __name__ == "__main__":
    # Example usage
    import sys

    if len(sys.argv) < 4:
        print("Usage: python pipeline_validation.py <workflow_id> <chunks_file> <synthetic_dataset_file>")
        sys.exit(1)

    workflow_id = sys.argv[1]
    chunks_file = sys.argv[2]
    synthetic_dataset_file = sys.argv[3]

    collection_names = [
        f"{base}_{chunk}"
        for base in ['pubmedbert', 'bge_large', 'gte_large', 'med_gte_hybrid']
        for chunk in ['recursive', 'semantic', 'propositional']
    ]

    passed, results = validate_before_evaluation(
        workflow_id,
        chunks_file,
        synthetic_dataset_file,
        collection_names
    )

    sys.exit(0 if passed else 1)
