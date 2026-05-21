"""Build the local Chroma vector database from documents in data/.

Run this script after adding or changing PDF or Markdown files:

    python ingest.py
"""

from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma


DATA_DIR = Path("data")
CHROMA_DIR = Path("chroma_db")
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
EMBEDDING_MODEL = "text-embedding-3-small"


def iter_source_files(data_dir: Path) -> Iterable[Path]:
    """Yield supported source documents from the data directory."""
    patterns = ("*.pdf", "*.md", "*.markdown")
    for pattern in patterns:
        yield from sorted(data_dir.glob(pattern))


def load_document(path: Path) -> list[Document]:
    """Load one PDF or Markdown file into LangChain Document objects."""
    if path.suffix.lower() == ".pdf":
        loader = PyPDFLoader(str(path))
        return loader.load()

    loader = TextLoader(str(path), encoding="utf-8")
    return loader.load()


def load_documents(data_dir: Path) -> list[Document]:
    """Load all supported documents and normalize their source metadata."""
    documents: list[Document] = []

    for path in iter_source_files(data_dir):
        for document in load_document(path):
            # Store only the file name so citations stay readable in the UI.
            document.metadata["source"] = path.name
            documents.append(document)

    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    """Split loaded documents and add stable source/chunk metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    per_source_counts: dict[str, int] = {}
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        chunk_number = per_source_counts.get(source, 0)
        per_source_counts[source] = chunk_number + 1

        # Each chunk needs stable citation metadata for final answers.
        chunk.metadata["source"] = source
        chunk.metadata["chunk_id"] = f"{source}-{chunk_number:04d}"

    return chunks


def build_vector_store(chunks: list[Document]) -> None:
    """Create or replace the persisted local Chroma vector store."""
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    # Chroma appends by default, so rebuild the collection during ingestion.
    if CHROMA_DIR.exists():
        existing_store = Chroma(
            persist_directory=str(CHROMA_DIR),
            embedding_function=embeddings,
            collection_name="regulatory_finance_docs",
        )
        existing_store.delete_collection()

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_name="regulatory_finance_docs",
    )


def main() -> None:
    """Entry point for command-line ingestion."""
    load_dotenv()

    if not DATA_DIR.exists():
        raise FileNotFoundError("Create a data/ folder and add PDF or Markdown files.")

    documents = load_documents(DATA_DIR)
    if not documents:
        raise ValueError("No PDF or Markdown files found in data/. Add documents and retry.")

    chunks = split_documents(documents)
    build_vector_store(chunks)

    print(f"Loaded {len(documents)} document sections.")
    print(f"Created {len(chunks)} chunks in {CHROMA_DIR}/.")


if __name__ == "__main__":
    main()
