import pdfplumber
import logging
from pathlib import Path
from typing import List, Dict, Any
from backend.config import settings

# Setup standard logging configuration for diagnostic observability
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class DocumentChunk:
    """
    Data class representing a distinct textual chunk of a document.
    Stores the text content and corresponding metadata dictionary for retrieval database referencing.
    """
    def __init__(self, content: str, source: str, page: int, chunk_index: int):
        self.content = content
        self.metadata = {
            "source": source,
            "page": page,
            "chunk_index": chunk_index,
            # Create a composite text ID (e.g. ML_Book_page12_chunk3) for database tracking
            "id": f"{Path(source).stem}_page{page}_chunk{chunk_index}"
        }

def recursive_split_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """
    Recursively splits a single block of text down to target chunk sizes.
    Uses hierarchical separators: double newline (paragraphs), single newline, spaces, or raw chars.
    Ensures text structures like paragraphs and sentences are preserved rather than sliced randomly.
    """
    # If the text is already smaller than the target chunk size, return it as a single chunk
    if len(text) <= chunk_size:
        return [text]

    # Select separator based on hierarchy: paragraph break, line break, word break, character break
    separators = ["\n\n", "\n", " ", ""]
    separator = ""
    for s in separators:
        if s in text:
            separator = s
            break

    # Split the text by the selected separator
    splits = text.split(separator) if separator != "" else list(text)
    chunks = []
    current_chunk = []
    current_len = 0

    for split in splits:
        # Calculate length of potential new chunk. Add separator length if chunk already contains content
        split_len = len(split) + (len(separator) if current_len > 0 else 0)
        
        # If adding this split exceeds our limit, package the current chunk and prepare the next
        if current_len + split_len > chunk_size:
            if current_chunk:
                chunks.append(separator.join(current_chunk))
            
            # Form overlapping prefix for the next chunk to preserve context continuity
            overlap_chunk = []
            overlap_len = 0
            # Walk backwards from the current chunk to satisfy target overlap size
            for item in reversed(current_chunk):
                item_len = len(item) + (len(separator) if overlap_len > 0 else 0)
                if overlap_len + item_len <= chunk_overlap:
                    overlap_chunk.insert(0, item)
                    overlap_len += item_len
                else:
                    break
            current_chunk = overlap_chunk
            current_len = overlap_len

        current_chunk.append(split)
        current_len += split_len

    # Append any remaining text
    if current_chunk:
        chunks.append(separator.join(current_chunk))

    # Strip whitespace and drop any empty chunks
    return [c.strip() for c in chunks if c.strip()]

def parse_pdf(file_path: Path) -> List[DocumentChunk]:
    """
    Opens the target PDF file, extracts text page-by-page, split it into smaller overlapping
    chunks, and packages them into list of DocumentChunk instances.
    """
    if not file_path.exists():
        logger.error(f"Target PDF file not found at: {file_path}")
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    logger.info(f"Opening PDF document for extraction: {file_path.name}")
    chunks: List[DocumentChunk] = []

    # Open PDF safely using with block to ensure file streams are cleaned up
    with pdfplumber.open(file_path) as pdf:
        total_pages = len(pdf.pages)
        logger.info(f"Successfully loaded PDF. Total pages: {total_pages}")
        
        # Parse page-by-page to record exact page numbers for students citation features
        for page_idx, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if not text:
                logger.warning(f"Empty text on Page {page_idx}. Skipping page.")
                continue

            # Generate chunks for the page's text content
            page_text_chunks = recursive_split_text(
                text=text, 
                chunk_size=settings.chunk_size, 
                chunk_overlap=settings.chunk_overlap
            )

            # Package each chunk with metadata
            for chunk_idx, text_chunk in enumerate(page_text_chunks, start=1):
                chunk = DocumentChunk(
                    content=text_chunk,
                    source=file_path.name,
                    page=page_idx,
                    chunk_index=chunk_idx
                )
                chunks.append(chunk)

    logger.info(f"Parsing complete. Generated {len(chunks)} text chunks from {file_path.name}.")
    return chunks
