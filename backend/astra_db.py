from functools import lru_cache
import os
from pathlib import Path
from typing import Any, Dict, List

from astrapy import DataAPIClient
from astrapy.constants import VectorMetric
from astrapy.info import CollectionDefinition
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from backend.chunker import clean_mrn

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

COLLECTION_NAME = (os.getenv("ASTRA_DB_COLLECTION") or "patient_chunks").strip().strip('"').strip("'")
VECTOR_DIMENSION = 384


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    return SentenceTransformer("all-MiniLM-L6-v2")


def embed_text(text: str) -> List[float]:
    return get_model().encode(text, normalize_embeddings=True).tolist()


@lru_cache(maxsize=1)
def get_collection():
    endpoint = (os.getenv("ASTRA_DB_API_ENDPOINT") or "").strip().strip('"').strip("'")
    token = (os.getenv("ASTRA_DB_APPLICATION_TOKEN") or "").strip().strip('"').strip("'")
    if not endpoint or not token:
        raise ValueError("Set ASTRA_DB_API_ENDPOINT and ASTRA_DB_APPLICATION_TOKEN in .env")
    client = DataAPIClient(token)
    db = client.get_database_by_api_endpoint(endpoint)
    definition = (
        CollectionDefinition.builder()
        .with_vector_dimension(VECTOR_DIMENSION)
        .with_vector_metric(VectorMetric.COSINE)
        .build()
    )
    return db.create_collection(COLLECTION_NAME, definition=definition)


def save_chunks(mrn: str, chunks: List[Dict[str, Any]]) -> int:
    norm_mrn = clean_mrn(mrn)
    col = get_collection()

    while True:
        res = col.delete_many({"mrn": norm_mrn})
        if not res.deleted_count or res.deleted_count < 20:
            break

    docs = [
        {
            "mrn": norm_mrn,
            "section": c["section"],
            "chunk_index": c["chunk_index"],
            "text": c["text"],
            "$vector": embed_text(c["text"]),
        }
        for c in chunks
        if c.get("text")
    ]
    if docs:
        col.insert_many(docs)
    return len(docs)


def search_similar(query: str, mrn: str, top_k: int = 3) -> List[Dict[str, Any]]:
    norm_mrn = clean_mrn(mrn)
    col = get_collection()
    q_vec = embed_text(query)
    return list(
        col.find(
            filter={"mrn": norm_mrn},
            sort={"$vector": q_vec},
            limit=top_k,
            projection={"$vector": 0},
        )
    )