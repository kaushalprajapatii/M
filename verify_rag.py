import time
import logging
import sys
from pathlib import Path
from backend.config import settings

# Setup standard formatting for verification script logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("verify_rag")

def verify_system():
    logger.info("========================================")
    logger.info("       ML TUTOR RAG DIAGNOSTICS         ")
    logger.info("========================================")
    
    # 1. Verify environment configuration loading
    logger.info("Step 1: Checking configuration environment...")
    logger.info(f"Project path: {Path(__file__).resolve().parent}")
    logger.info(f"Target Database Location: {settings.chroma_db_path}")
    logger.info(f"Target Embedding Model: {settings.embedding_model}")
    logger.info(f"Target Generation Model: {settings.generation_model}")
    
    # Verify API key setting
    if not settings.groq_api_key or settings.groq_api_key == "your_groq_api_key_here":
        logger.error("❌ GROQ_API_KEY is not configured in the `.env` file!")
        logger.info("Please set a valid API key in `.env` to perform integration tests.")
        sys.exit(1)
    else:
        logger.info("✅ GROQ_API_KEY configuration variable detected.")

    # 2. Check workspace assets (textbook presence)
    logger.info("Step 2: Checking document assets...")
    pdf_path = Path("ML_Book.pdf")
    if not pdf_path.exists():
        logger.error("❌ ML_Book.pdf is missing from the project root folder!")
        sys.exit(1)
    logger.info(f"✅ Found document: {pdf_path.name} (Size: {pdf_path.stat().st_size / (1024*1024):.2f} MB)")

    # 3. Verify backend packages imports
    logger.info("Step 3: Checking module compatibility and package imports...")
    try:
        from backend.parser import parse_pdf, recursive_split_text
        from backend.generator import GeminiClient
        from backend.vector_store import VectorStore
        logger.info("✅ All local modules successfully imported.")
    except Exception as e:
        logger.error(f"❌ Failed to import backend modules: {e}")
        sys.exit(1)

    # 4. Check Vector Database status
    logger.info("Step 4: Connecting to local ChromaDB database...")
    try:
        db = VectorStore()
        count = db.get_count()
        logger.info(f"✅ ChromaDB connected successfully. Current indexed records count: {count}")
    except Exception as e:
        logger.error(f"❌ Failed to connect to ChromaDB: {e}")
        sys.exit(1)

    # 5. Run Live API checks (Embeddings and LLM Generation)
    logger.info("Step 5: Testing live API endpoints (Local Embeddings & Groq LLM)...")
    try:
        client = GeminiClient()
        
        # Test Embedding Call
        logger.info("Testing embedding model...")
        start_time = time.time()
        test_vector = client.get_embedding("Machine Learning")
        embed_time = time.time() - start_time
        logger.info(f"✅ Embedding generated successfully in {embed_time:.2f}s. Vector dimension: {len(test_vector)}")
        
        # Test Generation Call
        logger.info("Testing text generation model...")
        test_chunks = [{
            "metadata": {"source": "Test.pdf", "page": 1},
            "content": "Supervised learning algorithms build a mathematical model of a set of data that contains both the inputs and the desired outputs."
        }]
        
        start_time = time.time()
        answer_stream = client.generate_answer_stream(
            query="What is supervised learning?", 
            retrieved_chunks=test_chunks
        )
        answer_text = "".join(list(answer_stream))
        gen_time = time.time() - start_time
        
        logger.info(f"✅ Streaming response generated successfully in {gen_time:.2f}s.")
        logger.info("--- Model Response Sample ---")
        logger.info(answer_text)
        logger.info("-----------------------------")
        
    except Exception as e:
        logger.error(f"❌ Failed live API diagnostics: {e}")
        logger.info("Check your internet connection or verify your GROQ_API_KEY is active and correct.")
        sys.exit(1)

    logger.info("========================================")
    logger.info("🎉 All diagnostics passed successfully!  ")
    logger.info("========================================")

if __name__ == "__main__":
    verify_system()
