"""OpenAI の構造化出力で、引用つきの回答を作る.

`text.format` に JSON Schema を渡し、主張ごとの `source_id` と `quote` を返させる。
返ってきた中身は検証しない（`source_id` が範囲外のことも、`quote` が原文に無いこともある）。
確かめるのは `citation.verify_claims` の仕事。
"""

from functools import cached_property

from openai import OpenAI
from pydantic import ValidationError

from citespan.models import RawAnswer
from citespan.prompts import ANSWER_SCHEMA


class OpenAIAnswerGenerator:
    """OpenAI の Responses API を使う `AnswerGenerator`."""

    def __init__(self, model: str) -> None:
        """モデル名を受け取る。クライアントはまだ作らない（資格情報が要るため）.

        Args:
            model: 生成に使う OpenAI のモデル名。
        """
        self._model = model

    @cached_property
    def _client(self) -> OpenAI:
        """OpenAI クライアント。環境から資格情報を読むので最初に使うときに作る."""
        return OpenAI()

    @property
    def label(self) -> str:
        """どのモデルで生成したか."""
        return f"openai:{self._model}"

    def generate(self, prompt: str) -> RawAnswer:
        """回答と、主張ごとの引用を返す.

        Raises:
            ValueError: 返ってきた本文が `RawAnswer` として読めないとき。
        """
        response = self._client.responses.create(
            model=self._model,
            input=prompt,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "cited_answer",
                    "schema": ANSWER_SCHEMA,
                    "strict": True,
                }
            },
        )
        body = response.output_text
        try:
            return RawAnswer.model_validate_json(body)
        except ValidationError as exc:
            raise ValueError(f"{self.label} の出力を読めませんでした: {body!r}") from exc
