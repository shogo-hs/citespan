"""引用の検証と、元文書の位置への変換.

**ここが citespan の中核。** LLM が返した引用を、そのまま信じずに3段で確かめる。

1. `source_id` が候補の範囲内か → 範囲外なら `OUT_OF_RANGE`
2. `quote` が候補の本文に一字一句あるか → 無ければ `NOT_FOUND`
3. 候補が元文書のどこから始まるかを足して、引用の位置を出す → `LOCATED`

**弾けないものが1つ残る。** 「その引用が主張を本当に支持しているか」は、
文字列の照合では判定できない。原文どおりの引用を、無関係な主張に付けることは
できてしまう。ここを機械で見るには NLI（自然言語推論）のモデルが要る（`docs/adr/0004`）。
"""

from collections.abc import Sequence

from citespan.models import (
    Candidate,
    Chunk,
    CitedAnswer,
    Claim,
    ClaimStatus,
    RawAnswer,
    Span,
)


def locate(quote: str, chunk: Chunk) -> Span | None:
    """引用が候補チャンクにそのまま含まれていれば、元文書内の位置を返す.

    payload に入っているのは**チャンクの範囲**（第4条なら 182〜278）で、引用文は
    その中の一部でしかない。チャンクの開始位置に、チャンク内での引用の位置を足すと
    元文書内の位置になる。

    Args:
        quote: LLM が返した引用文。
        chunk: `source_id` で引いた候補チャンク。

    Returns:
        元文書内の `[start, end)` を持つ `Span`。見つからなければ `None`。
    """
    # 空文字は find が 0 を返してしまい、文書の先頭を指す偽のスパンができる
    if not quote:
        return None
    pos = chunk.text.find(quote)
    if pos < 0:
        return None
    start = chunk.start + pos
    return Span(doc_id=chunk.doc_id, start=start, end=start + len(quote), text=quote)


def verify_claims(raw: RawAnswer, candidates: Sequence[Candidate]) -> list[Claim]:
    """LLM が返した主張を1件ずつ検証する.

    **落ちたものも捨てずに返す。** 黙って除くと「引用が付かなかった」のか
    「付いたが検証で落ちた」のかを利用者が区別できない。

    Args:
        raw: 構造化出力で返ってきたもの。
        candidates: プロンプトに並べた候補（`source_id` の 1 が先頭）。

    Returns:
        `status` の付いた主張の並び。順序は `raw.claims` のまま。
    """
    verified: list[Claim] = []
    for rc in raw.claims:
        if not 1 <= rc.source_id <= len(candidates):
            verified.append(
                Claim(
                    text=rc.text,
                    source_id=rc.source_id,
                    quote=rc.quote,
                    status=ClaimStatus.OUT_OF_RANGE,
                )
            )
            continue

        chunk = candidates[rc.source_id - 1].chunk
        span = locate(rc.quote, chunk)
        verified.append(
            Claim(
                text=rc.text,
                source_id=rc.source_id,
                quote=rc.quote,
                status=ClaimStatus.LOCATED if span else ClaimStatus.NOT_FOUND,
                span=span,
                doc_title=chunk.doc_title,
                heading=chunk.heading,
            )
        )
    return verified


def build_cited_answer(
    question: str, raw: RawAnswer, candidates: Sequence[Candidate]
) -> CitedAnswer:
    """検証を通した最終形に組み立てる.

    Args:
        question: 利用者の質問。
        raw: 構造化出力で返ってきたもの。
        candidates: プロンプトに並べた候補。

    Returns:
        主張ごとに検証結果と位置が付いた回答。
    """
    return CitedAnswer(
        question=question,
        answer=raw.answer,
        claims=verify_claims(raw, candidates),
        candidates=list(candidates),
    )
