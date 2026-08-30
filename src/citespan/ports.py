"""外部サービスとの境界.

**この Protocol を満たすものは何でも差し替えられる。** テストは fake を差し込むので、
引用の検証・チャンク分割・組み立ての全経路が API キーもコンテナも無しに回る。

実装は `citespan.adapters` にある。domain 側（`models` / `chunking` / `citation` /
`prompts`）からは、この Protocol も含めて一切参照しない。
"""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from citespan.models import Candidate, Chunk, RawAnswer


@runtime_checkable
class Embedder(Protocol):
    """テキストをベクトルにする.

    文書側とクエリ側でメソッドを分けてあるのは、モデルによって前置きの文言が
    変わるため（ruri は「検索文書: 」と「検索クエリ: 」を出し分ける）。
    同じテキストでも呼ぶメソッドで結果が変わってよい。
    """

    @property
    def dim(self) -> int:
        """返すベクトルの次元数。コレクションを作るときに使う."""
        ...

    @property
    def label(self) -> str:
        """どの実装・どのモデルで埋めたか。取り込み結果の記録に残す."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """文書側として埋め込む."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """検索クエリとして埋め込む."""
        ...


@runtime_checkable
class VectorStore(Protocol):
    """チャンクのベクトルと、引用に要る位置情報を保存する.

    保存するのは `Chunk` そのもの。**`start` / `end` を落とすと引用を
    元文書に戻せなくなる**ので、実装側で payload を間引かないこと。
    """

    def ensure_collection(self, dim: int) -> None:
        """コレクションが無ければ作る。既にあって次元が違えば例外にする."""
        ...

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        """チャンクとベクトルを入れる。同じ `point_id` は上書きする."""
        ...

    def search(self, vector: Sequence[float], limit: int) -> list[Candidate]:
        """近いチャンクを返す。スコアの降順."""
        ...

    def delete_document(self, doc_id: str) -> None:
        """その文書のチャンクを全部消す。取り込み直しの前に呼ぶ."""
        ...

    def count(self) -> int:
        """入っているチャンクの総数."""
        ...


@runtime_checkable
class AnswerGenerator(Protocol):
    """プロンプトを渡して、構造化された回答を受け取る.

    返り値の中身は検証していない。`source_id` が範囲外のことも、`quote` が
    原文に無いこともある。確かめるのは `citation.verify_claims` の仕事。
    """

    @property
    def label(self) -> str:
        """どのモデルで生成したか."""
        ...

    def generate(self, prompt: str) -> RawAnswer:
        """回答と、主張ごとの引用を返す."""
        ...
