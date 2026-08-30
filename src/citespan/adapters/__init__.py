"""`citespan.ports` の Protocol を満たす実装.

**ここでだけ外部サービスを知る。** domain 側（`models` / `chunking` / `citation` /
`prompts`）からは参照しない。

`sentence-transformers` は optional extra（`citespan[local]`）なので、
`RuriEmbedder` は `build_embedder` の中で遅延 import する。
未導入の環境でも `import citespan.adapters` は通る。
"""

from citespan.adapters.openai_embed import OpenAIEmbedder
from citespan.adapters.openai_gen import OpenAIAnswerGenerator
from citespan.adapters.qdrant import QdrantVectorStore
from citespan.config import Settings
from citespan.ports import Embedder

__all__ = [
    "OpenAIAnswerGenerator",
    "OpenAIEmbedder",
    "QdrantVectorStore",
    "build_embedder",
]


def build_embedder(settings: Settings) -> Embedder:
    """設定の `embed_backend` に対応する `Embedder` を作る.

    Raises:
        ImportError: ruri を選んだが `sentence-transformers` が入っていないとき。
    """
    if settings.embed_backend == "openai":
        return OpenAIEmbedder(settings.openai_embedding_model)
    from citespan.adapters.ruri import RuriEmbedder  # torch を引くのでここで import する

    return RuriEmbedder(settings.ruri_model)
