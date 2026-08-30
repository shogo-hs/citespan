"""citespan が受け渡すデータの形.

**この層は外部サービスを知らない。** Qdrant にも OpenAI にも依存しないので、
引用の規則に関するテストは API キーもコンテナも無しに回る。

位置はすべて**元文書の先頭からの文字数**（0 始まり・終端は含まない）で表す。
バイト数ではないので、日本語でも見た目の文字数と一致する。
"""

from enum import StrEnum

from pydantic import BaseModel, Field


class Document(BaseModel):
    """取り込んだ元文書の全文.

    `text` はチャンクの位置（`start` / `end`）が指す座標系そのもの。
    **取り込んだあとに書き換えると、保存済みの引用位置が全部ずれる。**
    """

    doc_id: str
    title: str
    text: str
    source_path: str | None = None


class DocumentMeta(BaseModel):
    """一覧に出すための、本文を含まない文書の情報."""

    doc_id: str
    title: str
    n_chars: int
    n_chunks: int


class Chunk(BaseModel):
    """検索の単位。元文書のどこを切り出したかを併せ持つ.

    不変条件: `document.text[start:end] == text`。
    **`text` を `strip()` して保存してはいけない。** 前後の空白を落とすと
    `start + len(text)` が `end` と合わなくなり、引用の位置がずれる。
    """

    doc_id: str
    doc_title: str
    chunk_index: int
    heading: str
    start: int
    end: int
    text: str

    @property
    def point_id(self) -> str:
        """ベクトルストア上の一意な ID。同じ文書を入れ直しても同じ値になる."""
        return f"{self.doc_id}:{self.chunk_index}"


class Candidate(BaseModel):
    """検索で返ってきたチャンク1件。プロンプトでは 1 始まりの番号を振る."""

    score: float
    chunk: Chunk


class Span(BaseModel):
    """元文書内の位置。UI で原文の該当箇所を反転表示するのに使う."""

    doc_id: str
    start: int
    end: int
    text: str


class RawClaim(BaseModel):
    """LLM が返した検証前の主張1件.

    `source_id` はプロンプトに並べた候補の番号（1 始まり）。範囲内である保証は無い。
    `quote` が候補の本文に実在する保証も無い。どちらも `citation.verify_claims` で確かめる。
    """

    text: str
    source_id: int
    quote: str


class RawAnswer(BaseModel):
    """LLM が構造化出力で返したもの。まだ検証していない."""

    answer: str
    claims: list[RawClaim] = Field(default_factory=list)


class ClaimStatus(StrEnum):
    """引用の検証結果.

    捨てずに残すのは、**何件落としたかを利用者に見せるため**。黙って除くと
    「引用が付かなかった」のか「付いたが検証で落ちた」のかが区別できない。
    """

    LOCATED = "located"
    """引用が候補の本文にそのまま在り、元文書の位置を特定できた"""

    OUT_OF_RANGE = "out_of_range"
    """`source_id` が候補の範囲外。存在しない文書を指している"""

    NOT_FOUND = "not_found"
    """`quote` が候補の本文に無い。言い換えたか、作った可能性がある"""


class Claim(BaseModel):
    """検証を通したあとの主張1件."""

    text: str
    source_id: int
    quote: str
    status: ClaimStatus
    span: Span | None = None
    doc_title: str | None = None
    heading: str | None = None

    @property
    def is_located(self) -> bool:
        """引用の位置を特定できたか."""
        return self.status is ClaimStatus.LOCATED


class CitedAnswer(BaseModel):
    """利用者に返す最終形.

    `claims` が空なのは異常ではない。**文書に根拠が無いときは空で返るのが正しい**
    （プロンプトでそう指示している）。`answer` 側には「記載がない」旨が入る。
    """

    question: str
    answer: str
    claims: list[Claim] = Field(default_factory=list)
    candidates: list[Candidate] = Field(default_factory=list)

    @property
    def located_claims(self) -> list[Claim]:
        """位置を特定できた主張だけ."""
        return [c for c in self.claims if c.is_located]

    @property
    def n_rejected(self) -> int:
        """検証で落ちた引用の件数."""
        return len(self.claims) - len(self.located_claims)
