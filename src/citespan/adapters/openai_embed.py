"""OpenAI の Embeddings API で埋め込む.

API キーは SDK が環境変数（`OPENAI_API_KEY`）から読むので、こちらでは持ち回さない。
ruri と違い prefix は無いので、文書側とクエリ側で結果は変わらない。
"""

from collections.abc import Sequence
from functools import cached_property

from openai import OpenAI

BATCH = 200
"""1 リクエストに送る件数の上限。まとめて送りすぎるとリクエストが弾かれる."""

KNOWN_DIMS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}
"""既知のモデルの次元数。`ensure_collection` の前に API 往復なしで次元を決めるため."""

DIM_PROBE = "次元を測るためのダミー入力"
"""未知のモデルの次元を実測するときに 1 回だけ投げる文字列.

空文字は API に弾かれる（`$.input` が invalid になる）ので、短い実文字列を使う。
"""


class OpenAIEmbedder:
    """OpenAI の埋め込みモデルを使う `Embedder`."""

    def __init__(self, model: str) -> None:
        """モデル名を受け取る。クライアントはまだ作らない（資格情報が要るため）.

        Args:
            model: 埋め込みに使う OpenAI のモデル名。
        """
        self._model = model
        self._dim: int | None = KNOWN_DIMS.get(model)

    @cached_property
    def _client(self) -> OpenAI:
        """OpenAI クライアント。API キーが要るので最初に使うときに作る."""
        return OpenAI()

    @property
    def dim(self) -> int:
        """返すベクトルの次元数.

        既知のモデルなら辞書から返す（API 往復なし）。未知のモデルのときだけ、
        ダミーの1件を埋め込んで実測し、以降は使い回す。
        """
        if self._dim is None:
            self._dim = len(self.embed_query(DIM_PROBE))
        return self._dim

    @property
    def label(self) -> str:
        """どのモデルで埋めたか."""
        return f"openai:{self._model}"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """文書側として埋め込む。`BATCH` 件ずつに分けて投げる."""
        out: list[list[float]] = []
        for i in range(0, len(texts), BATCH):
            res = self._client.embeddings.create(
                model=self._model, input=list(texts[i : i + BATCH])
            )
            out.extend(d.embedding for d in res.data)
        return out

    def embed_query(self, text: str) -> list[float]:
        """検索クエリとして埋め込む."""
        return self.embed_documents([text])[0]
