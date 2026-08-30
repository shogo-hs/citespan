"""環境変数から読む設定.

`.env` を置けばそこから読む。API キーはここでは受け取らない
（`openai` の SDK が自分で環境から読むので、こちらで持ち回さない）。
"""

from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """citespan 全体の設定.

    環境変数は `CITESPAN_` を前に付ける（`CITESPAN_TOP_K=6` など）。
    OpenAI のモデル名だけは、既に環境にある `OPENAI_MODEL` /
    `OPENAI_EMBEDDING_MODEL` も見る。
    """

    model_config = SettingsConfigDict(
        env_prefix="CITESPAN_", env_file=".env", extra="ignore", populate_by_name=True
    )

    qdrant_url: str = "http://localhost:6343"
    """既定は compose.yaml が出すポート。6333 ではないのは、この機体で
    別用途の Qdrant が 6333 を握っているため（compose.yaml のコメント参照）."""

    qdrant_api_key: str | None = None
    collection: str = "citespan"

    data_dir: Path = Path("data")
    """元文書の全文を置く場所。**ここが原文の正本**で、Qdrant はチャンクの索引でしかない."""

    embed_backend: Literal["ruri", "openai"] = "ruri"
    ruri_model: str = "cl-nagoya/ruri-v3-30m"
    openai_embedding_model: str = Field(
        "text-embedding-3-small",
        validation_alias=AliasChoices("CITESPAN_OPENAI_EMBEDDING_MODEL", "OPENAI_EMBEDDING_MODEL"),
    )
    openai_model: str = Field(
        "gpt-5.6-luna",
        validation_alias=AliasChoices("CITESPAN_OPENAI_MODEL", "OPENAI_MODEL"),
    )

    top_k: int = 4
    max_chars: int = 1200

    host: str = "127.0.0.1"
    port: int = 8129

    @property
    def docs_dir(self) -> Path:
        """元文書の JSON を置くディレクトリ."""
        return self.data_dir / "docs"
