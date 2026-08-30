from pathlib import Path

import pytest
from fakes import FakeEmbedder, FakeGenerator, FakeVectorStore
from fastapi.testclient import TestClient

from citespan.docstore import DocumentStore
from citespan.models import Document, RawAnswer, RawClaim
from citespan.pipeline import CiteSpan
from citespan.web.app import create_app, split_highlight

# 見出しが1つだけなのでチャンクは1個。候補の1番が必ずこの本文になる
QUOTE = "宿泊費は、東京23区内では1泊15,000円を上限とする。"
KITEI = Document(
    doc_id="kitei",
    title="出張旅費規程",
    text=f"# 出張旅費規程\n\n{QUOTE}\n出張の申請は前日までに行う。\n",
)

XSS_MARK = "ここが引用される範囲。"
XSS = Document(
    doc_id="xss",
    title="危険な例 <script>alert(1)</script>",
    text=f"# 危険な例\n\n<script>alert(1)</script> を含む本文。{XSS_MARK}\n",
)


def build(tmp_path: Path, raw: RawAnswer, docs: tuple[Document, ...] = (KITEI,)):
    """fake だけで組んだパイプラインと、それを差し込んだクライアントを返す。"""
    pipeline = CiteSpan(
        embedder=FakeEmbedder(),
        store=FakeVectorStore(),
        generator=FakeGenerator(raw),
        docstore=DocumentStore(tmp_path / "docs"),
    )
    for doc in docs:
        pipeline.ingest_document(doc)
    return pipeline, TestClient(create_app(pipeline))


ANSWER_WITH_ALL_STATUSES = RawAnswer(
    answer="東京23区内の宿泊費は1泊15,000円までです。",
    claims=[
        RawClaim(text="23区内の上限は15,000円。", source_id=1, quote=QUOTE),
        RawClaim(text="申請は3日前まで。", source_id=1, quote="申請は3日前までに行う。"),
        RawClaim(text="出典の無い主張。", source_id=99, quote=QUOTE),
    ],
)


def test_一覧に取り込み済みの文書が出る(tmp_path: Path):
    _, client = build(tmp_path, RawAnswer(answer=""))
    res = client.get("/")
    assert res.status_code == 200
    assert "出張旅費規程" in res.text
    assert f"{len(KITEI.text)}" in res.text  # 文字数
    assert "/doc/kitei" in res.text


def test_引用文と出典と位置が回答画面に出る(tmp_path: Path):
    _, client = build(tmp_path, ANSWER_WITH_ALL_STATUSES)
    res = client.post("/ask", data={"question": "宿泊費はいくらまで出ますか"})
    assert res.status_code == 200
    start = KITEI.text.index(QUOTE)
    end = start + len(QUOTE)
    assert QUOTE in res.text
    assert "出張旅費規程" in res.text
    assert f"{start}〜{end} 文字目" in res.text
    # 引用カードは右のビューアを差し替えるリンクになっている
    assert f'href="/doc/kitei?start={start}&amp;end={end}#hl"' in res.text
    assert 'target="viewer"' in res.text
    assert '<iframe name="viewer"' in res.text


def test_検証で落ちた引用が理由つきで出る(tmp_path: Path):
    _, client = build(tmp_path, ANSWER_WITH_ALL_STATUSES)
    res = client.post("/ask", data={"question": "宿泊費はいくらまで出ますか"})
    assert "検証で落ちた引用（2 件）" in res.text
    assert "モデルが原文に無い文を引用として返した" in res.text  # not_found
    assert "存在しない番号を指した" in res.text  # out_of_range
    assert "申請は3日前までに行う。" in res.text  # 落ちた引用も黙って消さない


def test_根拠が無いときは見つからなかったと出る(tmp_path: Path):
    _, client = build(tmp_path, RawAnswer(answer="文書に記載がありません。", claims=[]))
    res = client.post("/ask", data={"question": "有給の日数は"})
    assert res.status_code == 200
    assert "文書に根拠が見つかりませんでした" in res.text


def test_該当範囲が_mark_で囲まれ前後はエスケープされる(tmp_path: Path):
    _, client = build(tmp_path, RawAnswer(answer=""), docs=(XSS,))
    start = XSS.text.index(XSS_MARK)
    res = client.get(f"/doc/xss?start={start}&end={start + len(XSS_MARK)}")
    assert res.status_code == 200
    assert f'<mark id="hl">{XSS_MARK}</mark>' in res.text
    # 反転範囲の手前にある原文の HTML はタグとして出ない
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in res.text


def test_原文の_script_はエスケープされて出る(tmp_path: Path):
    _, client = build(tmp_path, RawAnswer(answer=""), docs=(XSS,))
    for path in ("/", "/doc/xss"):
        res = client.get(path)
        assert res.status_code == 200
        assert "<script>alert(1)</script>" not in res.text
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in res.text


def test_範囲を指定しなければ反転表示しない(tmp_path: Path):
    _, client = build(tmp_path, RawAnswer(answer=""))
    res = client.get("/doc/kitei")
    assert res.status_code == 200
    assert "<mark" not in res.text
    assert QUOTE in res.text


def test_存在しない文書は404(tmp_path: Path):
    _, client = build(tmp_path, RawAnswer(answer=""))
    assert client.get("/doc/nosuch").status_code == 404
    assert client.get("/doc/%2e%2e").status_code == 404  # ディレクトリを指す ID も 404
    assert client.post("/documents/nosuch/delete").status_code == 404


def test_パスを取り込んで削除できる(tmp_path: Path):
    pipeline, client = build(tmp_path, RawAnswer(answer=""))
    src = tmp_path / "src"
    src.mkdir()
    (src / "wfh.md").write_text("# 在宅勤務規程\n\n週2日まで在宅で勤務できる。\n", encoding="utf-8")

    res = client.post("/ingest", data={"path": str(src)})
    assert res.status_code == 200  # リダイレクトを追った先
    assert "在宅勤務規程" in res.text
    assert {m.doc_id for m in pipeline.documents()} == {"kitei", "wfh"}

    res = client.post("/documents/wfh/delete")
    assert res.status_code == 200
    assert [m.doc_id for m in pipeline.documents()] == ["kitei"]

    res = client.post("/ingest", data={"path": str(tmp_path / "no-such-dir")})
    assert "取り込めませんでした" in res.text


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (None, None, ("abcde", "", "")),
        (1, 3, ("a", "bc", "de")),
        (2, 2, ("abcde", "", "")),  # 空の範囲は反転しない
        (-5, 2, ("", "ab", "cde")),  # 原文の外を指しても落とさず丸める
        (3, 999, ("abc", "de", "")),
    ],
)
def test_split_highlight(start, end, expected):
    assert split_highlight("abcde", start, end) == expected
