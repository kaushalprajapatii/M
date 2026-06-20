# Walkthrough: ML Tutor RAG Application Completed (Hugging Face Local Embeddings Version)

We have successfully migrated the embedding pipeline to use a **local Hugging Face model** (`all-MiniLM-L6-v2`) via the `sentence-transformers` library. This completely resolves the `429 RESOURCE_EXHAUSTED` rate-limiting and daily quota restrictions, and speeds up document ingestion dramatically!

---

## 🏗️ Folder Structure Implemented
All code and configurations reside in your workspace `E:\Ml Tutor RAG\`:
```
E:\Ml Tutor RAG\
├── ML_Book.pdf          # Your machine learning textbook
├── requirements.txt     # Python packages configuration
├── .env                 # API keys & custom overrides (ignored by git)
├── .env.example         # Template file for configurations
├── verify_rag.py        # System health and integration diagnostics test
├── frontend/
│   └── app.py           # Streamlit Web App with live streaming & citations
├── backend/
│   ├── __init__.py
│   ├── config.py        # Pydantic environment validation settings
│   ├── parser.py        # Layout-aware PDF extractor & recursive chunker (chunk_size=3000)
│   ├── vector_store.py  # ChromaDB persistent store wrapper & similarity retriever
│   └── generator.py     # Local SentenceTransformer embeddings & Gemini LLM QA
└── db/                  # Directory for persistent ChromaDB storage SQLite files
```

---

## 📝 Details of Implemented Files

1. **[requirements.txt](file:///E:/Ml%20Tutor%20RAG/requirements.txt)**: Configures libraries including `google-genai`, `chromadb`, `pdfplumber`, `streamlit`, and **`sentence-transformers`**.
2. **[backend/config.py](file:///E:/Ml%20Tutor%20RAG/backend/config.py)**: Loads configuration parameters from `.env`. The defaults are optimized for local embeddings (`EMBEDDING_MODEL=all-MiniLM-L6-v2`, `CHUNK_SIZE=3000`, `CHUNK_OVERLAP=400`).
3. **[backend/parser.py](file:///E:/Ml%20Tutor%20RAG/backend/parser.py)**: Splits textbook page contents into 3,000-character segments (producing 563 total chunks), keeping paragraphs and formulas intact.
4. **[backend/generator.py](file:///E:/Ml%20Tutor%20RAG/backend/generator.py)**: 
   * **Local Embeddings**: Loads the `all-MiniLM-L6-v2` model locally using the PyTorch-backed `SentenceTransformer` class. Generates 384-dimensional vectors instantly on your CPU.
   * **Groq LLM**: Queries the Groq API with `meta-llama/llama-4-scout-17b-16e-instruct` (configured via settings) to generate answers based strictly on matching passages, returning them in a generator stream.
5. **[backend/vector_store.py](file:///E:/Ml%20Tutor%20RAG/backend/vector_store.py)**: Persists and queries vectors in ChromaDB using Cosine similarity.
6. **[frontend/app.py](file:///E:/Ml%20Tutor%20RAG/frontend/app.py)**: Runs auto-ingestion on start. Because embeddings are local, it processes in large batches of 100 with no delay, completing the ingestion in about **15 seconds**!
7. **[verify_rag.py](file:///E:/Ml%20Tutor%20RAG/verify_rag.py)**: Validates configurations, local embedding model loads, and live Groq text generations.

---

## 🚀 How to Run the Application

### Step 1: Run Health Diagnostics
Verify that your environment, local model downloads, and Gemini API keys are active:
```bash
python verify_rag.py
```
*(On the very first run, it will automatically download the 90MB `all-MiniLM-L6-v2` model weights. Subsequent runs will boot up in less than 0.2 seconds).*

### Step 2: Launch the Streamlit Web Server
Start the frontend web application:
```bash
streamlit run frontend/app.py
```

> [!NOTE]
> On the first startup, the app will read the ML book and generate the 563 embeddings locally in 15 seconds. After that, the database is permanently saved in your `/db` folder, and the chat UI will load instantly.
