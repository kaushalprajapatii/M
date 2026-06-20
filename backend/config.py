from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from pathlib import Path

# Resolve the absolute path of the project root dynamically.
# __file__ is backend/config.py. .parent is backend/. .parent.parent is the workspace directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

class Settings(BaseSettings):
    # API key for the Groq model. Defaults to None to allow graceful error checking in UI
    groq_api_key: str | None = Field(default=None, alias="GROQ_API_KEY")
    
    # Local directory path where ChromaDB's SQLite database files will be persisted
    chroma_db_path: str = Field(default="db", alias="CHROMA_DB_PATH")
    
    # Model used for generating vector representations of document chunks
    embedding_model: str = Field(default="all-MiniLM-L6-v2", alias="EMBEDDING_MODEL")
    
    # Model used for answering the user's questions using retrieved chunks as context
    generation_model: str = Field(default="meta-llama/llama-4-scout-17b-16e-instruct", alias="GENERATION_MODEL")
    
    # The size (in characters) of text chunks extracted from the PDF book
    chunk_size: int = Field(default=3000, alias="CHUNK_SIZE")
    
    # The number of overlapping characters between adjacent chunks to preserve context
    chunk_overlap: int = Field(default=400, alias="CHUNK_OVERLAP")
    
    # The number of top relevant text chunks to retrieve from ChromaDB
    retrieval_k: int = Field(default=5, alias="RETRIEVAL_K")

    model_config = SettingsConfigDict(
        # Load values from .env file located at the project root
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        # Ignore variables in .env that are not defined in the class properties
        extra="ignore"
    )

# Create a singleton settings object to be imported and used across the application
settings = Settings()
