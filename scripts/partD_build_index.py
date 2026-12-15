"""Part D: Build and persist the local ChromaDB vector index for help_center.json."""

from __future__ import annotations

import json
import os
import shutil

import chromadb

HELP_CENTER_PATH = "data/help_center.json"
CHROMA_DIR = "chroma_store"
COLLECTION_NAME = "zomato_help_center"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_function():
    """Return a local SentenceTransformer embedding function for ChromaDB."""
    from chromadb.utils import embedding_functions

    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL_NAME
    )


def build_index() -> None:
    with open(HELP_CENTER_PATH, "r", encoding="utf-8") as f:
        docs = json.load(f)

    # Rebuild cleanly from scratch
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)
    os.makedirs(CHROMA_DIR, exist_ok=True)

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    try:
        emb_fn = get_embedding_function()
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=emb_fn,
            metadata={"hnsw:space": "cosine"},
        )
        backend = EMBED_MODEL_NAME
    except Exception as exc:
        print(f"Warning: Could not load {EMBED_MODEL_NAME} ({exc}). Using Chroma default embeddings.")
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        backend = "chroma_default_onnx"

    ids = [d["doc_id"] for d in docs]
    texts = [f"{d['doc_id']}: {d['text']}" for d in docs]
    metadatas = [{"doc_id": d["doc_id"], "raw_text": d["text"]} for d in docs]

    collection.add(ids=ids, documents=texts, metadatas=metadatas)

    count = collection.count()
    assert count == len(docs), f"Expected {len(docs)} docs in Chroma, found {count}"
    print(f"Built ChromaDB index at {CHROMA_DIR}/ | docs={count} | backend={backend}")


if __name__ == "__main__":
    build_index()