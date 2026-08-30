"""元文書の保存のテスト."""

import pytest

from citespan.docstore import DocumentStore
from citespan.models import Document


def _store(tmp_path) -> DocumentStore:
    return DocumentStore(tmp_path / "docs")


def test_保存して読むと同じ文書が返る(tmp_path):
    store = _store(tmp_path)
    doc = Document(
        doc_id="wfh", title="在宅勤務規程", text="第1条（目的）\n本文", source_path="a.md"
    )
    store.save(doc)
    assert store.load("wfh") == doc


def test_改行や空白がそのまま残る(tmp_path):
    """原文の1文字でも変わると、保存済みの引用位置がずれる."""
    store = _store(tmp_path)
    text = "  前後に空白  \n\n\n改行も3つ\t タブ"
    store.save(Document(doc_id="raw", title="t", text=text))
    assert store.load("raw").text == text


def test_同じidで保存すると上書きされる(tmp_path):
    store = _store(tmp_path)
    store.save(Document(doc_id="a", title="旧", text="旧本文"))
    store.save(Document(doc_id="a", title="新", text="新本文"))
    assert store.load("a").title == "新"
    assert store.list_ids() == ["a"]


def test_無い文書を読むと例外(tmp_path):
    with pytest.raises(FileNotFoundError):
        _store(tmp_path).load("none")


def test_一覧は名前順(tmp_path):
    store = _store(tmp_path)
    for doc_id in ("c", "a", "b"):
        store.save(Document(doc_id=doc_id, title=doc_id, text="x"))
    assert store.list_ids() == ["a", "b", "c"]


def test_消しても他は残る(tmp_path):
    store = _store(tmp_path)
    store.save(Document(doc_id="a", title="a", text="x"))
    store.save(Document(doc_id="b", title="b", text="x"))
    store.delete("a")
    assert store.list_ids() == ["b"]
    assert not store.exists("a")


def test_無い文書を消しても落ちない(tmp_path):
    _store(tmp_path).delete("none")


@pytest.mark.parametrize("bad", ["", ".", "..", "../secret", "a/b", "a\\b", "a\x00b"])
def test_危険なidは拒否される(tmp_path, bad: str):
    """id はそのままファイル名になるので、ディレクトリを遡らせない."""
    store = _store(tmp_path)
    with pytest.raises(ValueError):
        store.save(Document(doc_id=bad, title="t", text="x"))
    with pytest.raises(ValueError):
        store.load(bad)


def test_日本語のidは使える(tmp_path):
    store = _store(tmp_path)
    store.save(Document(doc_id="在宅勤務規程", title="t", text="x"))
    assert store.load("在宅勤務規程").text == "x"
