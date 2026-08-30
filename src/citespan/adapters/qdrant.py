"""Qdrant にチャンクを入れて引く.

payload には `Chunk` の全フィールドを入れる。**`start` / `end` / `text` を落とすと
引用を元文書に戻せなくなる**ので間引かない。

point の ID は Qdrant が整数か UUID しか受け付けないため、`Chunk.point_id`
（`"<doc_id>:<index>"`）を UUID5 に潰して使う。元の文字列は payload にも入れておく。
"""

import uuid
from collections.abc import Sequence

from qdrant_client import QdrantClient, models

from citespan.models import Candidate, Chunk

PAYLOAD_FIELDS = ["doc_id", "doc_title", "chunk_index", "heading", "start", "end", "text"]
"""検索で返してもらう payload のフィールド。既定では payload は返らないので明示する."""

POINT_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_DNS, "citespan")
"""`point_id` を UUID にするときの名前空間。取り込み直しても同じ ID になる."""


class QdrantVectorStore:
    """単一 dense ベクトル・Cosine のコレクションを使う `VectorStore`."""

    def __init__(self, url: str, api_key: str | None = None, collection: str = "citespan") -> None:
        """接続先とコレクション名を受け取る.

        Args:
            url: Qdrant の URL。
            api_key: Qdrant の資格情報。ローカルの素の Qdrant では要らない。
            collection: 使うコレクション名。
        """
        self._client = QdrantClient(url=url, api_key=api_key)
        self._collection = collection

    def _vector_size(self) -> int | None:
        """既存コレクションのベクトル次元。名前付きベクトル構成なら None."""
        vectors = self._client.get_collection(self._collection).config.params.vectors
        return vectors.size if isinstance(vectors, models.VectorParams) else None

    def ensure_collection(self, dim: int) -> None:
        """コレクションが無ければ作る.

        Raises:
            ValueError: 既にあって次元が違うとき。黙って作り直すと既存の索引が消える。
        """
        if self._client.collection_exists(self._collection):
            size = self._vector_size()
            if size != dim:
                raise ValueError(
                    f"コレクション {self._collection!r} は {size} 次元で作られています"
                    f"（要求は {dim} 次元）。埋め込みモデルを変えたなら別のコレクション名を"
                    f"使うか、消してから取り込み直してください"
                )
        else:
            self._client.create_collection(
                self._collection,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )
        # delete_document のフィルタが全走査にならないように索引を張る（張り直しは冪等）
        self._client.create_payload_index(
            self._collection, "doc_id", field_schema=models.PayloadSchemaType.KEYWORD
        )

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        """チャンクとベクトルを入れる。同じ `point_id` は上書きする."""
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(POINT_NAMESPACE, chunk.point_id)),
                vector=list(vector),
                payload={**chunk.model_dump(), "point_id": chunk.point_id},
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        if points:
            self._client.upsert(self._collection, points=points)

    def search(self, vector: Sequence[float], limit: int) -> list[Candidate]:
        """近いチャンクを payload ごと返す。スコアの降順."""
        hits = self._client.query_points(
            self._collection,
            query=list(vector),
            limit=limit,
            with_payload=PAYLOAD_FIELDS,
        ).points
        return [Candidate(score=h.score, chunk=Chunk.model_validate(h.payload)) for h in hits]

    def delete_document(self, doc_id: str) -> None:
        """その文書のチャンクを全部消す."""
        self._client.delete(
            self._collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
                    ]
                )
            ),
        )

    def count(self) -> int:
        """入っているチャンクの総数."""
        return self._client.count(self._collection).count
