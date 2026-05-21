# Regulatory Finance Document Assistant

A local Python RAG demo that lets users ask questions over a small folder of PDF and Markdown documents. The assistant retrieves relevant document chunks, answers only from that retrieved context, and shows source citations.

## What RAG Is

Retrieval-Augmented Generation, or RAG, combines search with a language model. Instead of asking the model to answer from memory, the app first retrieves relevant passages from your own documents. Those passages are placed into the model prompt, and the model is instructed to answer only from that context.

This helps make answers more grounded, auditable, and useful for document-heavy workflows such as regulatory finance review.

## How This App Works

1. You place PDF and Markdown files in `data/`.
2. `ingest.py` loads those files.
3. The documents are split into roughly 800-character chunks with 100-character overlap.
4. Each chunk gets metadata: source file name and chunk id.
5. OpenAI embeddings are created for every chunk.
6. Chunks and embeddings are stored locally in Chroma under `chroma_db/`.
7. `rag_chain.py` retrieves the top 4 chunks for each question.
8. The OpenAI chat model receives only the retrieved context and the user question.
9. `app.py` displays the final answer and the retrieved source chunks.

The system prompt used by the assistant is:

```text
Answer only using the provided context. If the answer is not in the context, say you don't know. Include citations using source file name and chunk id.
```

## Architecture Diagram

```text
data/
  PDF + Markdown files
        |
        v
ingest.py
  load documents
  split into chunks
  add source + chunk_id metadata
  create OpenAI embeddings
        |
        v
chroma_db/
  local Chroma vector store
        |
        v
rag_chain.py
  retrieve top 4 chunks
  build context prompt
  call OpenAI chat model
        |
        v
app.py
  Streamlit question box
  answer with citations
  retrieved source chunks
```

## Project Structure

```text
.
├── app.py
├── data/
├── ingest.py
├── rag_chain.py
├── README.md
└── requirements.txt
```

## How To Run Locally

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Set your OpenAI API key:

```bash
export OPENAI_API_KEY="your-api-key"
```

You can also create a local `.env` file:

```text
OPENAI_API_KEY=your-api-key
```

Add documents:

```bash
cp /path/to/your/files/*.pdf data/
cp /path/to/your/files/*.md data/
```

Build the local vector database:

```bash
python ingest.py
```

Start the Streamlit app:

```bash
streamlit run app.py
```

Open the local Streamlit URL shown in your terminal, usually `http://localhost:8501`.

## Future Improvements

- Reranking to improve retrieval quality after the first vector search.
- Evaluation with curated question and answer sets.
- Hallucination monitoring to detect unsupported claims.
- Access control for regulated or confidential document collections.
- PII filtering before ingestion and before model calls.
- Model observability for latency, cost, retrieved context, and answer quality.

