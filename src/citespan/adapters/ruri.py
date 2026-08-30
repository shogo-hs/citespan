"""ローカルの ruri で埋め込む.

`cl-nagoya/ruri-v3-30m` は検索用の前置き（prefix）を出し分けるモデルで、
クエリ側に「検索クエリ: 」、文書側に「検索文書: 」を付けて埋め込む。
**prefix が乗るのは埋め込みの入力だけ**で、返るベクトルの並びは渡した順のまま。

`sentence-transformers` は optional extra（`citespan[local]`）なので、
**このモジュールのトップレベルで import しない**。未導入の環境でも
`import citespan.adapters` が通る必要がある。
"""

import math
from collections.abc import Sequence
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # 型を見るときだけ。実行時に torch を引かないため
    from sentence_transformers import SentenceTransformer

QUERY_PREFIX = "検索クエリ: "
DOCUMENT_PREFIX = "検索文書: "

MISSING_HINT = (
    "sentence-transformers が入っていません。"
    "`pip install citespan[local]` を入れるか、CITESPAN_EMBED_BACKEND=openai にしてください"
)


def _normalize(vec: list[float]) -> list[float]:
    """L2 正規化する。Qdrant を Cosine で使うので、内積と一致させておく."""
    norm = math.sqrt(sum(x * x for x in vec))
    return vec if norm == 0.0 else [x / norm for x in vec]


class RuriEmbedder:
    """ruri-v3-30m（CPU・256 次元）で埋め込む `Embedder`."""

    def __init__(self, model: str = "cl-nagoya/ruri-v3-30m") -> None:
        """モデル名を受け取る。**モデルはまだ読まない**（`--help` を待たせないため).

        Args:
            model: sentence-transformers に渡すモデル名。

        Raises:
            ImportError: `sentence-transformers` が入っていないとき。
        """
        if find_spec("sentence_transformers") is None:
            raise ImportError(MISSING_HINT)
        self._model_name = model
        self._model: SentenceTransformer | None = None

    def _load(self) -> "SentenceTransformer":
        """最初に埋め込むときだけモデルを読む."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name, device="cpu")
        return self._model

    @property
    def dim(self) -> int:
        """モデルが返すベクトルの次元数（ruri-v3-30m は 256）.

        Raises:
            RuntimeError: モデルが次元数を返さない場合（構成が壊れている）。
        """
        model = self._load()
        # sentence-transformers 6 で get_embedding_dimension に改名された。
        # 旧名も残っているが FutureWarning が出るので、新しい名前があればそちらを使う
        getter = getattr(model, "get_embedding_dimension", None) or (
            model.get_sentence_embedding_dimension
        )
        size = getter()
        if size is None:
            raise RuntimeError(f"{self._model_name} が次元数を返しません")
        return int(size)

    @property
    def label(self) -> str:
        """どのモデルで埋めたか."""
        return f"ruri:{self._model_name}"

    def _encode(self, texts: Sequence[str], prefix: str) -> list[list[float]]:
        """prefix を付けて埋め込み、L2 正規化した素の list にして返す."""
        if not texts:
            return []
        # 正規化は自前でやる（normalize_embeddings に任せると numpy のまま返る）
        raw: Any = self._load().encode(
            [prefix + t for t in texts],
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        return [_normalize([float(x) for x in row]) for row in raw]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """文書側として埋め込む."""
        return self._encode(texts, DOCUMENT_PREFIX)

    def embed_query(self, text: str) -> list[float]:
        """検索クエリとして埋め込む."""
        return self._encode([text], QUERY_PREFIX)[0]
