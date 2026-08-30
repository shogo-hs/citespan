"""設定から実物の部品を組み立てる.

**外部サービスに触るのはここから下だけ。** `pipeline` は Protocol しか知らないので、
テストや別の使い方をするときは `CiteSpan` に自前の実装を渡せばよい。
"""

from citespan.adapters import build_embedder
from citespan.adapters.openai_gen import OpenAIAnswerGenerator
from citespan.adapters.qdrant import QdrantVectorStore
from citespan.config import Settings
from citespan.docstore import DocumentStore
from citespan.pipeline import CiteSpan


def build_pipeline(settings: Settings | None = None) -> CiteSpan:
    """設定どおりの `CiteSpan` を作る.

    Args:
        settings: 設定。省略すると環境変数と `.env` から読む。

    Returns:
        すぐ使える `CiteSpan`。埋め込みモデルの読み込みは最初に必要になるまで遅延する。
    """
    settings = settings or Settings()
    return CiteSpan(
        embedder=build_embedder(settings),
        store=QdrantVectorStore(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            collection=settings.collection,
        ),
        generator=OpenAIAnswerGenerator(model=settings.openai_model),
        docstore=DocumentStore(settings.docs_dir),
        top_k=settings.top_k,
        max_chars=settings.max_chars,
    )
