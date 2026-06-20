import logging
from typing import List, Dict, Any
from groq import Groq
from sentence_transformers import SentenceTransformer
from backend.config import settings

# Configure module-level logger
logger = logging.getLogger(__name__)

class GeminiClient:
    """
    Interface client to handle all operations with the Google Gemini models.
    Supports embedding generation and text generation.
    """
    def __init__(self):
        # Prevent starting if key is unconfigured or set to the default placeholder
        if not settings.groq_api_key or settings.groq_api_key == "your_groq_api_key_here":
            logger.error("GROQ_API_KEY is not configured in environment variables or .env file.")
            raise ValueError("GROQ_API_KEY is required to initialize GeminiClient.")
        
        # Initialize Groq client instance using the groq SDK
        self.client = Groq(api_key=settings.groq_api_key)
        logger.info("Successfully initialized Groq Client.")
        
        # Initialize local SentenceTransformer model for fast, rate-limit-free embeddings
        logger.info(f"Loading local SentenceTransformer model: {settings.embedding_model}...")
        self.embedding_model = SentenceTransformer(settings.embedding_model)
        logger.info("Successfully loaded local embedding model.")

    def get_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generates embeddings locally using sentence-transformers.
        Returns a list of float vectors (384 dimensions for all-MiniLM-L6-v2).
        """
        logger.info(f"Generating local embeddings batch for {len(texts)} texts...")
        try:
            # Encode texts locally. Show progress if batch is large
            show_progress = len(texts) > 100
            embeddings = self.embedding_model.encode(
                texts, 
                show_progress_bar=show_progress,
                convert_to_numpy=True
            )
            # Convert NumPy array results to standard Python float lists for database compatibility
            return [emb.tolist() for emb in embeddings]
        except Exception as e:
            logger.error(f"Error generating local embeddings batch: {e}")
            raise e

    def get_embedding(self, text: str) -> List[float]:
        """
        Generates embedding for a single text string by wrapping batch utility.
        """
        return self.get_embeddings_batch([text])[0]

    def generate_answer_stream(self, query: str, retrieved_chunks: List[Dict[str, Any]]):
        """
        Constructs a strict context prompt and queries the Groq hosted LLM model.
        Yields text fragments in a generator stream.
        """
        logger.info("Assembling context and constructing strict system instructions...")
        
        # Format the retrieved textbook passages as context
        context_blocks = []
        for idx, chunk in enumerate(retrieved_chunks, start=1):
            source = chunk["metadata"].get("source", "Unknown Document")
            page = chunk["metadata"].get("page", "Unknown Page")
            context_blocks.append(
                f"--- Passage {idx} (Source: {source}, Page: {page}) ---\n"
                f"{chunk['content']}"
            )
        
        context_text = "\n\n".join(context_blocks)
        
        # System instructions enforcing Strict RAG constraints and citation formatting
        system_instruction = (
            "You are an expert, helpful Machine Learning Tutor. Your job is to answer the student's question "
            "using ONLY the provided textbook context passages below. Follow these rules strictly:\n"
            "1. Answer the question comprehensively and clearly using only information found in the context.\n"
            "2. If the provided context does not contain the answer, state: 'I am sorry, but the textbook "
            "does not cover this topic.' Do not try to make up an answer or supplement it using external knowledge.\n"
            "3. Whenever you refer to a specific concept or fact from a passage, cite it inline using the format [Page X] "
            "where X is the page number provided in the passage header.\n"
            "4. Do not mention the word 'context' or 'passages' in your final answer to the student. Speak naturally.\n"
            "5. Use Markdown for structuring your answer (bullet points, bold text, etc.) where appropriate.\n"
            "6. Strictly follow any formatting, length, or line constraints requested by the student (e.g., if asked for 'in 5 lines', write exactly 5 distinct lines of text or bullet points separated by newlines)."
        )

        full_prompt = (
            f"TEXTBOOK CONTEXT:\n{context_text}\n\n"
            f"STUDENT QUESTION:\n{query}\n\n"
            f"ANSWER:"
        )

        logger.info(f"Streaming text generation using Groq Model: {settings.generation_model}...")
        try:
            # Request completions stream from Groq
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": full_prompt}
                ],
                model=settings.generation_model,
                stream=True
            )
            # Yield text chunks as they arrive from the Groq API
            for chunk in chat_completion:
                content = chunk.choices[0].delta.content
                if content:
                    yield content
        except Exception as e:
            logger.error(f"Error during Groq generation: {e}")
            raise e
