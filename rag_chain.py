"""Retrieval and answer generation for the Regulatory Finance Document Assistant."""

from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


CHROMA_DIR = Path("chroma_db")
TOP_K = 4
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = (
    "Answer only using the provided context. If the answer is not in the context, "
    "say you don't know. Include citations using source file name and chunk id."
)


class SourceChunk(TypedDict):
    """Serializable representation of a retrieved source chunk."""

    source: str
    chunk_id: str
    content: str


class RagResult(TypedDict):
    """Answer payload returned to the Streamlit app."""

    answer: str
    sources: list[SourceChunk]


def get_vector_store() -> Chroma:
    """Open the persisted local Chroma vector store."""
    if not CHROMA_DIR.exists():
        raise FileNotFoundError(
            "Vector database not found. Run `python ingest.py` after adding documents."
        )

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
        collection_name="regulatory_finance_docs",
    )


def retrieve_context(question: str, top_k: int = TOP_K) -> list[Document]:
    """Retrieve the most relevant document chunks for a question."""
    vector_store = get_vector_store()

    # The product requirement asks for the top 4 chunks per user question.
    retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
    return retriever.invoke(question)


def format_context(chunks: list[Document]) -> str:
    """Format retrieved chunks with citation labels for the LLM prompt."""
    formatted_chunks = []
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        chunk_id = chunk.metadata.get("chunk_id", "unknown")
        formatted_chunks.append(
            f"Source: {source}\nChunk ID: {chunk_id}\nContent:\n{chunk.page_content}"
        )

    return "\n\n---\n\n".join(formatted_chunks)


def serialize_sources(chunks: list[Document]) -> list[SourceChunk]:
    """Convert LangChain Documents into simple dictionaries for display."""
    sources: list[SourceChunk] = []
    for chunk in chunks:
        sources.append(
            {
                "source": str(chunk.metadata.get("source", "unknown")),
                "chunk_id": str(chunk.metadata.get("chunk_id", "unknown")),
                "content": chunk.page_content,
            }
        )

    return sources


def answer_question(question: str) -> RagResult:
    """Retrieve context, call the chat model, and return answer plus citations."""
    load_dotenv()

    chunks = retrieve_context(question, top_k=TOP_K)
    context = format_context(chunks)

    llm = ChatOpenAI(model=CHAT_MODEL, temperature=0)
    response = llm.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    # Retrieved context is the only evidence the model may use.
                    "Use the context below to answer the question.\n\n"
                    f"Context:\n{context}\n\n"
                    f"Question: {question}"
                )
            ),
        ]
    )

    return {
        "answer": str(response.content),
        "sources": serialize_sources(chunks),
    }
