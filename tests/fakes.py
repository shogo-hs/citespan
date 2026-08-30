"""テスト用の差し替え実装.

Qdrant も OpenAI も呼ばずに、取り込みから回答までの全経路を通すためのもの。
`citespan.ports` の Protocol を満たしていることは `test_pipeline.py` で確かめる。
"""

import math
from collections import Counter
from collections.abc import Sequence

from citespan.models import Candidate, Chunk, RawAnswer


class FakeEmbedder:
    """文字の出現数から作る決定的なベクトル.

    `hash` ではなく `ord` を使うのは、文字列ハッシュがプロセスごとに変わるため。
    意味は捉えないが、同じ文字を多く共有するテキストほど近くなるので、
    「質問に関係するチャンクが上位に来る」経路の確認には足りる。
    """

    dim = 64
    label = "fake"

    def _vec(self, text: str) -> list[float]:
        counts = Counter(text)
        vec = [0.0] * self.dim
        for ch, n in counts.items():
            vec[ord(ch) % self.dim] += float(n)
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """文書側として埋め込む."""
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        """クエリとして埋め込む."""
        return self._vec(text)


class FakeVectorStore:
    """メモリ上のベクトルストア。内積の降順で返す."""

    def __init__(self) -> None:
        self.points: dict[str, tuple[Chunk, list[float]]] = {}
        self.dim: int | None = None
        self.ensure_calls = 0

    def ensure_collection(self, dim: int) -> None:
        """次元を記録する。違う次元で呼ばれたら例外."""
        self.ensure_calls += 1
        if self.dim is not None and self.dim != dim:
            raise ValueError(f"次元が違います: 既存 {self.dim} / 要求 {dim}")
        self.dim = dim

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        """チャンクを入れる。同じ point_id は上書き."""
        for chunk, vec in zip(chunks, vectors, strict=True):
            self.points[chunk.point_id] = (chunk, list(vec))

    def search(self, vector: Sequence[float], limit: int) -> list[Candidate]:
        """内積の降順で返す."""
        scored = [
            Candidate(score=sum(a * b for a, b in zip(vector, vec, strict=True)), chunk=chunk)
            for chunk, vec in self.points.values()
        ]
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:limit]

    def delete_document(self, doc_id: str) -> None:
        """その文書のチャンクを消す."""
        for key in [k for k, (c, _) in self.points.items() if c.doc_id == doc_id]:
            del self.points[key]

    def count(self) -> int:
        """入っているチャンク数."""
        return len(self.points)


class FakeGenerator:
    """決めた答えを返す生成器。呼ばれたプロンプトを記録する."""

    label = "fake"

    def __init__(self, answer: RawAnswer) -> None:
        self.answer = answer
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> RawAnswer:
        """記録して、決めた答えをそのまま返す."""
        self.prompts.append(prompt)
        return self.answer
