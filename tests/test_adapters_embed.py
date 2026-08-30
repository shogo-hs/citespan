import sys
from importlib.util import find_spec

import pytest

from citespan.adapters import OpenAIEmbedder, build_embedder
from citespan.config import Settings

HAS_SENTENCE_TRANSFORMERS = find_spec("sentence_transformers") is not None


def test_import_does_not_pull_sentence_transformers():
    # optional extra なので、未導入でも citespan.adapters が import できる必要がある。
    # （このファイルの import 自体がその確認。副作用で読み込んでいないことも見る）
    assert "citespan.adapters" in sys.modules
    assert "sentence_transformers" not in sys.modules


def test_build_embedder_openai():
    settings = Settings(embed_backend="openai")
    embedder = build_embedder(settings)

    assert isinstance(embedder, OpenAIEmbedder)
    assert embedder.label == f"openai:{settings.openai_embedding_model}"


def test_openai_dim_of_known_model_needs_no_api_call():
    # 既知のモデルは辞書から次元が決まる（キーもネットワークも要らない）
    settings = Settings(embed_backend="openai", openai_embedding_model="text-embedding-3-small")
    assert build_embedder(settings).dim == 1536


def test_build_embedder_ruri():
    settings = Settings(embed_backend="ruri")

    if not HAS_SENTENCE_TRANSFORMERS:
        with pytest.raises(ImportError, match=r"citespan\[local\]"):
            build_embedder(settings)
        return

    from citespan.adapters.ruri import RuriEmbedder

    embedder = build_embedder(settings)
    assert isinstance(embedder, RuriEmbedder)
    assert embedder.label == f"ruri:{settings.ruri_model}"
    # モデルはまだ読まれていない（dim を触ると読みに行くので触らない）
    assert embedder._model is None
