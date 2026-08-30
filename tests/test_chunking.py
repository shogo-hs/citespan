"""チャンク分割のテスト.

いちばん大事なのは `doc.text[chunk.start:chunk.end] == chunk.text`。
これが崩れると引用の位置が全部ずれるので、どのケースでも確かめる。
"""

import pytest

from citespan.chunking import chunk_document, find_sections, split_oversized
from citespan.models import Document


def _doc(text: str) -> Document:
    return Document(doc_id="d1", title="テスト文書", text=text)


def assert_positions_intact(doc: Document, chunks: list) -> None:
    """全チャンクが元文書の位置と一致することを確かめる."""
    for c in chunks:
        assert doc.text[c.start : c.end] == c.text, f"{c.chunk_index} 番目でずれた"
        assert c.start + len(c.text) == c.end


ARTICLE_DOC = """在宅勤務規程

第1条（目的）
この規程は、従業員が自宅で勤務する場合の取扱いについて定める。

第2条（適用範囲）
この規程は、雇用期間の定めのない従業員に適用する。

第3条（申請）
在宅勤務を行う場合は、前日までに申請する。
"""


def test_条文で切ると条ごとのチャンクになる():
    doc = _doc(ARTICLE_DOC)
    chunks = chunk_document(doc)
    headings = [c.heading for c in chunks]
    assert headings == ["", "第1条（目的）", "第2条（適用範囲）", "第3条（申請）"]
    assert_positions_intact(doc, chunks)


def test_マークダウンの見出しでも切れる():
    doc = _doc("前文\n\n## セットアップ\n手順です。\n\n### 補足\nおまけ。\n")
    chunks = chunk_document(doc)
    assert [c.heading for c in chunks] == ["", "## セットアップ", "### 補足"]
    assert_positions_intact(doc, chunks)


def test_見出しが無ければ全体で1チャンク():
    doc = _doc("見出しのない文章がただ続くだけの文書です。")
    chunks = chunk_document(doc)
    assert len(chunks) == 1
    assert chunks[0].start == 0
    assert chunks[0].end == len(doc.text)
    assert_positions_intact(doc, chunks)


def test_空の文書はチャンクにならない():
    assert chunk_document(_doc("")) == []
    assert chunk_document(_doc("   \n\n  \n")) == []


def test_条文のただし書きの位置が元文書と一致する():
    """記事の検証と同じ形。チャンク内の位置とチャンクの開始位置を足して原文に戻せるか."""
    doc = _doc(ARTICLE_DOC)
    chunks = chunk_document(doc)
    third = next(c for c in chunks if c.heading == "第3条（申請）")
    quote = "前日までに申請する。"
    pos = third.text.find(quote)
    assert pos >= 0
    start = third.start + pos
    assert doc.text[start : start + len(quote)] == quote


def test_長い節は段落の境目で割れる():
    para = "あ" * 400
    doc = _doc(f"## 見出し\n{para}\n\n{para}\n\n{para}\n")
    chunks = chunk_document(doc, max_chars=500)
    assert len(chunks) > 1
    assert_positions_intact(doc, chunks)
    # 分割しても本文が欠けない
    assert "".join(c.text for c in chunks) == doc.text


def test_1段落が上限を超えたら強制的に割る():
    doc = _doc("## 見出し\n" + "あ" * 1000)
    chunks = chunk_document(doc, max_chars=200)
    assert all(len(c.text) <= 200 for c in chunks)
    assert_positions_intact(doc, chunks)
    assert "".join(c.text for c in chunks) == doc.text


def test_チャンク番号は0から連番():
    doc = _doc(ARTICLE_DOC)
    chunks = chunk_document(doc)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_ポイントidは文書と番号から決まる():
    doc = _doc(ARTICLE_DOC)
    chunks = chunk_document(doc)
    assert chunks[0].point_id == "d1:0"
    assert len({c.point_id for c in chunks}) == len(chunks)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", []),
        ("本文だけ", [(0, 4, "")]),
        ("# 見出し\n本文", [(0, 8, "# 見出し")]),
    ],
)
def test_節の切り出し(text: str, expected: list[tuple[int, int, str]]):
    assert find_sections(text) == expected


def test_上限以下ならそのまま1片():
    assert split_oversized("あいう", 10, 100) == [(10, 13)]


def test_割った片は隙間なく元の範囲を覆う():
    text = "あ" * 50 + "\n\n" + "い" * 50 + "\n\n" + "う" * 50
    pieces = split_oversized(text, 7, 60)
    assert pieces[0][0] == 7
    assert pieces[-1][1] == 7 + len(text)
    for (_, prev_end), (next_start, _) in zip(pieces, pieces[1:]):
        assert prev_end == next_start
