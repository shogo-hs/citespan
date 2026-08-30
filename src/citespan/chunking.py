"""元文書を検索の単位に切り、切り出した位置を一緒に持たせる.

**位置を後から計算し直すことはできない。** 切るときに記録しなかったら、
引用を元文書のどこかに戻す手段が無くなる。この層の役目はそこだけ。

切り方は「見出しの行で区切る」。Markdown の `#` 見出しと、日本語の条文
（`第4条（宿泊費）`）の両方を既定のパターンに入れてある。
"""

import re

from citespan.models import Chunk, Document

DEFAULT_HEADING_PATTERN = r"^(?:#{1,6}[ \t]+\S.*|第[0-9０-９]+条(?:（[^）]*）)?[ \t]*)$"
"""既定の見出し。Markdown の ATX 見出しか、行がまるごと条文の見出しであるもの."""

DEFAULT_MAX_CHARS = 1200
"""1 チャンクの上限。超えた節は段落の境目で割る."""


def find_sections(text: str, pattern: str = DEFAULT_HEADING_PATTERN) -> list[tuple[int, int, str]]:
    """見出しの行で区切り、`(開始, 終了, 見出し)` の並びを返す.

    見出しより前に本文があれば、見出しが空文字の節として先頭に入る。
    見出しが1つも無ければ全体で1節になる。

    Args:
        text: 元文書の全文。
        pattern: 見出しの行にマッチする正規表現（`re.MULTILINE` で当てる）。

    Returns:
        `(start, end, heading)` の並び。`start`/`end` は元文書内の文字位置で、
        隣り合う節は隙間なく連続する。
    """
    marks = [(m.start(), m.group(0).strip()) for m in re.finditer(pattern, text, re.MULTILINE)]
    if not marks:
        return [(0, len(text), "")] if text else []

    sections: list[tuple[int, int, str]] = []
    if marks[0][0] > 0:
        sections.append((0, marks[0][0], ""))
    for i, (start, heading) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        sections.append((start, end, heading))
    return sections


def split_oversized(text: str, offset: int, max_chars: int) -> list[tuple[int, int]]:
    """長すぎる節を段落の境目で割り、`(開始, 終了)` の並びを返す.

    段落そのものが上限を超える場合は、その段落を上限ごとに切る。
    どの経路を通っても、返る範囲は隙間なく連続し、元の範囲全体を覆う。

    Args:
        text: 節の本文（元文書から切り出したもの）。
        offset: `text` の先頭が元文書の何文字目か。
        max_chars: 1 片の上限。

    Returns:
        元文書の座標系での `(start, end)` の並び。
    """
    if len(text) <= max_chars:
        return [(offset, offset + len(text))]

    # 区切り文字を後ろの片に付けず前に残すため、区切りごと保持して足し合わせる
    paragraphs = [p for p in re.split(r"(\n{2,})", text) if p]
    pieces: list[tuple[int, int]] = []
    buf_start, buf_len = 0, 0
    pos = 0
    for para in paragraphs:
        if buf_len and buf_len + len(para) > max_chars:
            pieces.append((buf_start, buf_start + buf_len))
            buf_start, buf_len = pos, 0
        if len(para) > max_chars:
            if buf_len:
                pieces.append((buf_start, buf_start + buf_len))
                buf_len = 0
            for cut in range(0, len(para), max_chars):
                pieces.append((pos + cut, pos + min(cut + max_chars, len(para))))
            buf_start = pos + len(para)
        else:
            buf_len += len(para)
        pos += len(para)
    if buf_len:
        pieces.append((buf_start, buf_start + buf_len))
    return [(offset + s, offset + e) for s, e in pieces]


def chunk_document(
    doc: Document,
    max_chars: int = DEFAULT_MAX_CHARS,
    pattern: str = DEFAULT_HEADING_PATTERN,
) -> list[Chunk]:
    """文書をチャンクに切る.

    中身が空白だけの節は捨てる（検索に載せても意味が無いため）。
    捨てた節のぶん位置は飛ぶが、残ったチャンクの `start`/`end` は
    元文書の座標のままなので、引用を戻す計算には影響しない。

    Args:
        doc: 取り込んだ文書。
        max_chars: 1 チャンクの上限文字数。
        pattern: 見出しの行にマッチする正規表現。

    Returns:
        `doc.text[c.start:c.end] == c.text` を満たすチャンクの並び。
    """
    chunks: list[Chunk] = []
    for sec_start, sec_end, heading in find_sections(doc.text, pattern):
        body = doc.text[sec_start:sec_end]
        for start, end in split_oversized(body, sec_start, max_chars):
            if not doc.text[start:end].strip():
                continue
            chunks.append(
                Chunk(
                    doc_id=doc.doc_id,
                    doc_title=doc.title,
                    chunk_index=len(chunks),
                    heading=heading,
                    start=start,
                    end=end,
                    # strip しない。前後の空白を落とすと end と長さが合わなくなる
                    text=doc.text[start:end],
                )
            )
    return chunks
