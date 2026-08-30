"""取り込みから回答までの結合テスト.

外部サービスは fake に差し替える。ここが通れば、Qdrant と OpenAI を
差し替えても組み立ての筋は変わらない。
"""

import pytest
from fakes import FakeEmbedder, FakeGenerator, FakeVectorStore

from citespan.docstore import DocumentStore
from citespan.models import ClaimStatus, Document, RawAnswer, RawClaim
from citespan.pipeline import CiteSpan, guess_title, make_doc_id, normalize_text
from citespan.ports import AnswerGenerator, Embedder, VectorStore

KITEI = """# 経費精算規程

第1条（目的）
この規程は、業務に要した費用の精算について定める。

第2条（宿泊費）
国内出張の宿泊費は、1泊あたり12,000円を上限として実費を支給する。ただし、東京都特別区に宿泊する場合は、1泊あたり15,000円を上限とする。
"""


def _pipeline(tmp_path, answer: RawAnswer | None = None) -> CiteSpan:
    return CiteSpan(
        embedder=FakeEmbedder(),
        store=FakeVectorStore(),
        generator=FakeGenerator(answer or RawAnswer(answer="", claims=[])),
        docstore=DocumentStore(tmp_path / "docs"),
    )


def test_fakeはportsのprotocolを満たす():
    assert isinstance(FakeEmbedder(), Embedder)
    assert isinstance(FakeVectorStore(), VectorStore)
    assert isinstance(FakeGenerator(RawAnswer(answer="")), AnswerGenerator)


def test_取り込むと文書と索引の両方に入る(tmp_path):
    cs = _pipeline(tmp_path)
    result = cs.ingest_document(Document(doc_id="expense", title="経費精算規程", text=KITEI))
    assert result.n_chunks == 3
    assert result.n_chars == len(KITEI)
    assert cs.store.count() == 3
    assert cs.docstore.load("expense").text == KITEI


def test_取り込み直しても索引が二重にならない(tmp_path):
    cs = _pipeline(tmp_path)
    doc = Document(doc_id="expense", title="経費精算規程", text=KITEI)
    cs.ingest_document(doc)
    cs.ingest_document(doc)
    assert cs.store.count() == 3


def test_短く切り直すと古いチャンクが残らない(tmp_path):
    """切り方を変えたときに、前の切り方のチャンクが索引に残っていると誤検索の元になる."""
    cs = _pipeline(tmp_path)
    doc = Document(doc_id="expense", title="経費精算規程", text=KITEI)
    cs.ingest_document(doc)
    before = cs.store.count()
    cs.max_chars = 40
    cs.ingest_document(doc)
    after = cs.store.count()
    assert after > before, "細かく切り直したのにチャンクが増えていない"
    # 残っているのは新しい切り方のぶんだけ。番号が 0..n-1 で埋まっていれば古いものは無い
    assert sorted(c.chunk_index for c, _ in cs.store.points.values()) == list(range(after))


def test_ファイルから取り込む(tmp_path):
    path = tmp_path / "expense.md"
    path.write_text(KITEI, encoding="utf-8")
    cs = _pipeline(tmp_path)
    result = cs.ingest_file(path)
    assert result.doc_id == "expense"
    assert result.title == "経費精算規程"


def test_ディレクトリを再帰的に取り込む(tmp_path):
    src = tmp_path / "src" / "sub"
    src.mkdir(parents=True)
    (tmp_path / "src" / "a.md").write_text("# A\n本文", encoding="utf-8")
    (src / "b.txt").write_text("B の本文", encoding="utf-8")
    (src / "skip.pdf").write_bytes(b"%PDF-")
    cs = _pipeline(tmp_path)
    results = cs.ingest_path(tmp_path / "src")
    assert sorted(r.doc_id for r in results) == ["a", "b"]


def test_無いパスは例外(tmp_path):
    with pytest.raises(FileNotFoundError):
        _pipeline(tmp_path).ingest_path(tmp_path / "none")


def test_引用が原文の位置に戻る(tmp_path):
    """LLM が返した引用文が、元文書のどの範囲かに戻ることを端から端まで確かめる."""
    quote = "ただし、東京都特別区に宿泊する場合は、1泊あたり15,000円を上限とする。"
    question = "東京23区のホテルに1泊します。宿泊費はいくらまで出ますか。"
    cs = _pipeline(tmp_path)
    cs.ingest_document(Document(doc_id="expense", title="経費精算規程", text=KITEI))

    # fake の埋め込みは意味を捉えないので、順位に依存しないよう
    # 実際に引用を含む候補の番号を引いてから答えを組む
    source_id = next(i for i, c in enumerate(cs.search(question), 1) if quote in c.chunk.text)
    cs.generator = FakeGenerator(
        RawAnswer(
            answer="東京23区なら15,000円までです。",
            claims=[RawClaim(text="東京23区は15,000円が上限。", source_id=source_id, quote=quote)],
        )
    )
    answer = cs.ask(question)

    assert len(answer.located_claims) == 1
    span = answer.located_claims[0].span
    assert span is not None
    # 元文書を span で切り出すと、引用そのものになる
    assert KITEI[span.start : span.end] == quote


def test_候補が無ければ生成を呼ばない(tmp_path):
    cs = _pipeline(tmp_path)
    answer = cs.ask("何もない状態で質問する")
    assert answer.claims == []
    assert cs.generator.prompts == []


def test_根拠が無ければ主張が空で返る(tmp_path):
    cs = _pipeline(tmp_path, RawAnswer(answer="文書には記載がありません。", claims=[]))
    cs.ingest_document(Document(doc_id="expense", title="経費精算規程", text=KITEI))
    answer = cs.ask("育児休業は最長でどれくらい取得できますか。")
    assert answer.claims == []
    assert "記載がありません" in answer.answer
    assert answer.candidates  # 候補は引けている（答えられないだけ）


def test_捏造した引用は落ちる(tmp_path):
    cs = _pipeline(
        tmp_path,
        RawAnswer(
            answer="20,000円までです。",
            claims=[
                RawClaim(text="上限は20,000円。", source_id=1, quote="1泊20,000円を上限とする。")
            ],
        ),
    )
    cs.ingest_document(Document(doc_id="expense", title="経費精算規程", text=KITEI))
    answer = cs.ask("宿泊費はいくらまで出ますか。")
    assert answer.located_claims == []
    assert answer.n_rejected == 1
    assert answer.claims[0].status is ClaimStatus.NOT_FOUND


def test_一覧に文字数とチャンク数が出る(tmp_path):
    cs = _pipeline(tmp_path)
    cs.ingest_document(Document(doc_id="expense", title="経費精算規程", text=KITEI))
    metas = cs.documents()
    assert len(metas) == 1
    assert metas[0].n_chars == len(KITEI)
    assert metas[0].n_chunks == 3


def test_消すと索引からも消える(tmp_path):
    cs = _pipeline(tmp_path)
    cs.ingest_document(Document(doc_id="expense", title="経費精算規程", text=KITEI))
    cs.delete_document("expense")
    assert cs.store.count() == 0
    assert cs.documents() == []


def test_引用の周辺を切り出せる(tmp_path):
    cs = _pipeline(tmp_path)
    cs.ingest_document(Document(doc_id="expense", title="経費精算規程", text=KITEI))
    excerpt = cs.excerpt("expense", 10, 20, margin=5)
    assert excerpt == KITEI[5:25]


def test_改行コードは揃えるがそれ以外は触らない():
    assert normalize_text("a\r\nb\rc") == "a\nb\nc"
    assert normalize_text("　全角空白　と１２３") == "　全角空白　と１２３"


def test_題名は先頭の見出しから拾う():
    assert guess_title("# タイトル\n本文", "fallback") == "タイトル"
    assert guess_title("\n\n### 深い見出し\n本文", "fallback") == "深い見出し"
    assert guess_title("", "fallback") == "fallback"
    # 見出しでない行は題名にしない（条文だけの文書の1行目を拾わないため）
    assert guess_title("第1条（目的）\n本文", "fallback") == "fallback"
    assert guess_title("ただの1行目\n本文", "fallback") == "fallback"


def test_文書idにパス区切りが混ざらない(tmp_path):
    assert make_doc_id(tmp_path / "a b.md") == "a b"
    assert "/" not in make_doc_id(tmp_path / "x.md")
