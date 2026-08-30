import os
import uuid
from collections.abc import Iterator

import pytest
from qdrant_client import QdrantClient

from citespan.adapters import QdrantVectorStore
from citespan.models import Chunk

pytestmark = pytest.mark.integration

QDRANT_URL = os.environ.get("CITESPAN_QDRANT_URL", "http://localhost:6343")
DIM = 4

DOC_TEXT = "第1条（在宅勤務）\n在宅勤務は週3日まで認める。\n第2条（申請）\n前日までに申請する。"
CHUNKS = [
    Chunk(
        doc_id="kitei",
        doc_title="就業規程",
        chunk_index=0,
        heading="第1条（在宅勤務）",
        start=0,
        end=25,
        text=DOC_TEXT[0:25],
    ),
    Chunk(
        doc_id="kitei",
        doc_title="就業規程",
        chunk_index=1,
        heading="第2条（申請）",
        start=25,
        end=len(DOC_TEXT),
        text=DOC_TEXT[25:],
    ),
    Chunk(
        doc_id="other",
        doc_title="別の文書",
        chunk_index=0,
        heading="はじめに",
        start=0,
        end=5,
        text="別の本文",
    ),
]
VECTORS = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]


@pytest.fixture
def store() -> Iterator[QdrantVectorStore]:
    try:
        client = QdrantClient(url=QDRANT_URL, timeout=3)
        client.get_collections()
    except Exception as exc:  # 繋がらない理由は問わず skip する
        pytest.skip(f"Qdrant に繋がりません（{QDRANT_URL}）: {exc}")

    collection = f"citespan_test_{uuid.uuid4().hex[:8]}"
    yield QdrantVectorStore(url=QDRANT_URL, collection=collection)
    client.delete_collection(collection)


def test_ensure_collection_is_idempotent(store):
    store.ensure_collection(DIM)
    store.ensure_collection(DIM)

    assert store.count() == 0


def test_ensure_collection_rejects_dim_change(store):
    store.ensure_collection(DIM)

    with pytest.raises(ValueError, match="次元"):
        store.ensure_collection(DIM + 1)


def test_search_returns_payload_verbatim(store):
    store.ensure_collection(DIM)
    store.upsert(CHUNKS, VECTORS)

    hits = store.search([1.0, 0.0, 0.0, 0.0], limit=3)

    assert len(hits) == 3
    assert hits[0].score >= hits[1].score >= hits[2].score
    # 位置と本文が保存時のまま返ること。ここがずれると引用を元文書に戻せない
    assert hits[0].chunk == CHUNKS[0]
    assert DOC_TEXT[hits[0].chunk.start : hits[0].chunk.end] == hits[0].chunk.text


def test_delete_document_removes_only_that_doc(store):
    store.ensure_collection(DIM)
    store.upsert(CHUNKS, VECTORS)

    store.delete_document("kitei")

    assert store.count() == 1
    assert {c.chunk.doc_id for c in store.search(VECTORS[0], limit=10)} == {"other"}


def test_upsert_twice_does_not_duplicate(store):
    store.ensure_collection(DIM)
    store.upsert(CHUNKS, VECTORS)
    store.upsert(CHUNKS, VECTORS)

    assert store.count() == len(CHUNKS)
