import streamlit as st
import os
import sys
from pathlib import Path

# Insert project root to Python search path dynamically to enable importing local packages
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from backend.config import settings
from backend.parser import parse_pdf
from backend.generator import GeminiClient
from backend.vector_store import VectorStore

# Configure Streamlit browser tab settings
st.set_page_config(
    page_title="ML Tutor - RAG Textbook Helper",
    page_icon="🎓",
    layout="centered"
)

# Render simple, modern page headers
st.title("🎓 ML Student Tutor")
st.write("Ask any question related to machine learning and get answers strictly sourced from the textbook.")

# Verify configuration before launching database connections
if not settings.groq_api_key or settings.groq_api_key == "your_groq_api_key_here":
    st.error("🔑 **Groq API Key is missing!**")
    st.info(
        "Please open the `.env` file in the project root directory "
        "and configure your `GROQ_API_KEY` environmental variable:\n\n"
        "```ini\nGROQ_API_KEY=gsk_...\n```\n"
        "After saving the file, refresh this page."
    )
    st.stop()

# Initialize backend connections using resource caching to avoid multi-session overhead
@st.cache_resource
def get_vector_store():
    return VectorStore()

@st.cache_resource
def get_gemini_client():
    return GeminiClient()

try:
    vector_store = get_vector_store()
    gemini_client = get_gemini_client()
except Exception as e:
    st.error(f"Failed to initialize backend services: {e}")
    st.stop()

# --- AUTO-INGESTION SYSTEM ---
db_count = vector_store.get_count()
if db_count == 0:
    st.warning("📭 **Textbook index not found! Starting auto-ingestion...**")
    pdf_path = project_root / "ML_Book.pdf"
    
    if not pdf_path.exists():
        st.error(f"Cannot find textbook file: `{pdf_path.name}` in the project root directory.")
        st.stop()
        
    status_placeholder = st.empty()
    progress_bar = st.progress(0.0)
    
    try:
        with status_placeholder.container():
            st.info("📖 Parsing PDF textbook and extracting page contents...")
            chunks = parse_pdf(pdf_path)
            
            st.info(f"✨ Generating embeddings and indexing {len(chunks)} text chunks in batches...")
            
            # Embed and index text chunks in incremental batches
            batch_size = 100
            total_chunks = len(chunks)
            all_embeddings = []
            
            for idx in range(0, total_chunks, batch_size):
                end_idx = min(idx + batch_size, total_chunks)
                batch_chunks = chunks[idx:end_idx]
                batch_texts = [chunk.content for chunk in batch_chunks]
                
                # Fetch embeddings via Gemini Client (now generated locally using sentence-transformers)
                embeddings = gemini_client.get_embeddings_batch(batch_texts)
                all_embeddings.extend(embeddings)
                
                # Update progress indicators
                percent_complete = end_idx / total_chunks
                progress_bar.progress(percent_complete)
                st.caption(f"Processed {end_idx} / {total_chunks} chunks...")

            # Index everything inside ChromaDB
            st.info("💾 Saving indices to persistent storage...")
            vector_store.add_chunks(chunks, all_embeddings)
            
        status_placeholder.empty()
        progress_bar.empty()
        st.success("✅ **Ingestion complete! Database is initialized.**")
        st.rerun()
        
    except Exception as ex:
        st.error(f"An error occurred during data ingestion: {ex}")
        st.stop()

# --- CHAT UI ---
# Initialize session chat message history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display conversation history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # Show matching textbook passages for assistant messages
        if msg["role"] == "assistant" and "sources" in msg:
            with st.expander("📚 Source Material References"):
                for src in msg["sources"]:
                    st.markdown(
                        f"**Page {src['metadata']['page']}** (Similarity distance: {src['distance']:.3f})\n\n"
                        f"> {src['content']}"
                    )

# Capture user query input
if user_query := st.chat_input("Enter your machine learning question..."):
    # Display user input in UI
    with st.chat_message("user"):
        st.markdown(user_query)
    
    # Store query in session history
    st.session_state.messages.append({"role": "user", "content": user_query})
    
    try:
        with st.spinner("Retrieving textbook contexts..."):
            # 1. Embed query
            query_vector = gemini_client.get_embedding(user_query)
            
            # 2. Retrieve related textbook passages
            retrieved_chunks = vector_store.query_similar_chunks(
                query_embedding=query_vector, 
                # Retrieve the top K matching chunks as configured in settings
                k=settings.retrieval_k
            )

        # 3. Stream generated answer in UI
        with st.chat_message("assistant"):
            # Display tokens in real-time typing effect
            answer_generator = gemini_client.generate_answer_stream(
                query=user_query, 
                retrieved_chunks=retrieved_chunks
            )
            full_response = st.write_stream(answer_generator)
            
            # Display source reference accordions
            with st.expander("📚 Source Material References"):
                for src in retrieved_chunks:
                    st.markdown(
                        f"**Page {src['metadata']['page']}** (Similarity distance: {src['distance']:.3f})\n\n"
                        f"> {src['content']}"
                    )
        
        # Save assistant response along with its references in history
        st.session_state.messages.append({
            "role": "assistant",
            "content": full_response,
            "sources": retrieved_chunks
        })
        
    except Exception as ex:
        st.error(f"Failed to generate response: {ex}")
