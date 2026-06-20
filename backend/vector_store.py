import chromadb
import logging
from typing import List, Dict, Any
from backend.config import settings
from backend.parser import DocumentChunk

# Configure module-level logger
logger = logging.getLogger(__name__)

class VectorStore:
    """
    Interface wrapper to handle local ChromaDB database connection and operations.
    Supports persistent disk storage, chunk indexing, and counting.
    """
    def __init__(self, collection_name: str = "ml_textbook_collection"):
        # Setup persistent client pointing to database directory in our workspace folder
        self.client = chromadb.PersistentClient(path=settings.chroma_db_path)
        
        # Connect to or create collection. hnsw:space is configured to cosine similarity
        # since it is mathematically optimal for measuring proximity of text vector models.
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        logger.info(f"Connected to ChromaDB collection: {collection_name}")

    def add_chunks(self, chunks: List[DocumentChunk], embeddings: List[List[float]]):
        """
        Adds text chunks, embeddings, and metadata fields to ChromaDB.
        Splits data stream into batches of 100 to prevent indexing overflow.
        """
        if len(chunks) != len(embeddings):
            logger.error("Mismatch: Chunks list length does not match embeddings list length.")
            raise ValueError("Number of chunks must match the number of generated embeddings.")

        logger.info(f"Adding {len(chunks)} chunks to ChromaDB...")
        
        # Deconstruct DocumentChunk list properties to pass to Chroma collection API
        ids = [chunk.metadata["id"] for chunk in chunks]
        documents = [chunk.content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        # Batch indexing loops (100 elements)
        batch_size = 100
        for i in range(0, len(ids), batch_size):
            end_idx = min(i + batch_size, len(ids))
            self.collection.add(
                ids=ids[i:end_idx],
                embeddings=embeddings[i:end_idx],
                documents=documents[i:end_idx],
                metadatas=metadatas[i:end_idx]
            )
            logger.info(f"Indexed chunks {i} to {end_idx} in ChromaDB...")

    def get_count(self) -> int:
        """
        Retrieves the exact record count within the collection.
        Used to determine whether ingestion needs to run automatically on application startup.
        """
        return self.collection.count()

    def query_similar_chunks(self, query_embedding: List[float], k: int = 5) -> List[Dict[str, Any]]:
        """
        Queries ChromaDB for the top k chunks closest to the query embedding.
        Formats results into a structured list of dictionaries.
        """
        logger.info(f"Querying ChromaDB for {k} nearest neighbors...")
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k
        )
        
        retrieved_chunks = []
        if results and results["documents"] and len(results["documents"][0]) > 0:
            for idx in range(len(results["ids"][0])):
                retrieved_chunks.append({
                    "id": results["ids"][0][idx],
                    "content": results["documents"][0][idx],
                    "metadata": results["metadatas"][0][idx],
                    # Cosine distance (0.0 means identical, 1.0 means perpendicular)
                    "distance": results["distances"][0][idx] if "distances" in results else None
                })
        
        logger.info(f"Found {len(retrieved_chunks)} relevant matches.")
        return retrieved_chunks
