"""`examples/kitei/` の3本を、記事の検証結果と突き合わせる.

この実装の元になった検証（[LLMの回答に根拠を添える一般的なアプローチを調査した]
https://zenn.dev/shogo_h/articles/rag-citation-approaches）が報告した文字位置を、
citespan のチャンク分割と `locate` で再現できるかを見る。

**LLM も Qdrant も呼ばない。** 見ているのは「元文書 → チャンク → 引用の位置」の経路で、
そこにモデルの当たり外れは入らない。モデルが同じ引用を返すかどうかは別の話
（`examples/questions.md` に、実行ごとに変わりうると書いてある）。
"""

from pathlib import Path

import pytest

from citespan.chunking import chunk_document
from citespan.citation import locate
from citespan.models import Document
from citespan.pipeline import guess_title, normalize_text

KITEI_DIR = Path(__file__).resolve().parents[1] / "examples" / "kitei"

# 記事の「調査環境」と「動かしてみた結果」に出てくる値
# 本文に題名の行が無いので、題名はファイル名から来る（= doc_id と同じ）。
# 記事の原文を1文字も変えられないため、見出し行を足していない。
EXPECTED_DOCS = {
    "在宅勤務規程": 530,
    "経費精算規程": 485,
    "情報セキュリティ規程": 446,
}
EXPECTED_CHUNKS = {"在宅勤務規程": 7, "経費精算規程": 7, "情報セキュリティ規程": 6}

# 記事が方式2で返したと報告している引用の位置（元文書内の [start, end)）
EXPECTED_SPANS = [
    ("在宅勤務規程", 132, 187),
    ("在宅勤務規程", 310, 368),
    ("在宅勤務規程", 330, 368),
    ("経費精算規程", 56, 95),
    ("経費精算規程", 111, 163),
    ("経費精算規程", 163, 180),
    ("経費精算規程", 227, 276),
    ("経費精算規程", 435, 484),
    ("情報セキュリティ規程", 177, 218),
]


def load(doc_id: str) -> Document:
    """例の文書を1本読む."""
    text = normalize_text((KITEI_DIR / f"{doc_id}.md").read_text(encoding="utf-8"))
    return Document(doc_id=doc_id, title=guess_title(text, doc_id), text=text)


@pytest.mark.parametrize("doc_id", sorted(EXPECTED_DOCS))
def test_文書の題名と文字数が記事と一致する(doc_id: str):
    doc = load(doc_id)
    assert doc.title == doc_id
    assert len(doc.text) == EXPECTED_DOCS[doc_id]


@pytest.mark.parametrize("doc_id", sorted(EXPECTED_DOCS))
def test_チャンク数が記事と一致する(doc_id: str):
    assert len(chunk_document(load(doc_id))) == EXPECTED_CHUNKS[doc_id]


def test_3本あわせて20チャンク():
    """記事の調査環境に「条文単位で20チャンク」とある."""
    total = sum(len(chunk_document(load(d))) for d in EXPECTED_DOCS)
    assert total == 20


def test_経費精算の第4条は182から278():
    doc = load("経費精算規程")
    chunk = next(c for c in chunk_document(doc) if c.heading.startswith("第4条"))
    assert (chunk.start, chunk.end) == (182, 278)


def test_ただし書きは227から276():
    """記事が繰り返し例に出す位置。ここがずれたら例の文書が書き換わっている."""
    doc = load("経費精算規程")
    assert doc.text[227:276] == (
        "ただし、東京都特別区、大阪市および名古屋市に宿泊する場合は、1泊あたり15,000円を上限とする。"
    )


@pytest.mark.parametrize(("doc_id", "start", "end"), EXPECTED_SPANS)
def test_記事が返した引用の位置を再現できる(doc_id: str, start: int, end: int):
    """その位置の文字列を引用として渡すと、同じ位置に戻ってくるか.

    LLM が返す `quote` の代わりに、元文書から切り出した文字列を使う。
    チャンクの切り方と `locate` の計算が記事と揃っていれば一致する。
    """
    doc = load(doc_id)
    quote = doc.text[start:end]
    chunks = [c for c in chunk_document(doc) if c.start <= start and end <= c.end]
    assert chunks, f"{doc_id} の {start}〜{end} を含むチャンクが無い"

    span = locate(quote, chunks[0])
    assert span is not None
    assert (span.start, span.end) == (start, end)
    assert doc.text[span.start : span.end] == quote


def test_全チャンクで位置の不変条件が成り立つ():
    """`doc.text[start:end] == text`。ここが崩れると引用が全部ずれる."""
    for doc_id in EXPECTED_DOCS:
        doc = load(doc_id)
        for c in chunk_document(doc):
            assert doc.text[c.start : c.end] == c.text
            assert c.start + len(c.text) == c.end
