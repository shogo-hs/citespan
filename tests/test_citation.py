"""引用の検証のテスト.

3つの状態（位置を特定できた / 番号が範囲外 / 引用が原文に無い）を
それぞれ作って確かめる。**落ちたものも返る**ことが要件なので、件数も見る。
"""

from citespan.citation import build_cited_answer, locate, verify_claims
from citespan.models import Candidate, Chunk, ClaimStatus, RawAnswer, RawClaim

# 記事の検証と同じ形の値を使う。第4条は元文書の 182〜278 文字目にあり、
# ただし書きはその中の 45 文字目から始まる（= 元文書の 227 文字目）。
BODY = (
    "第4条（宿泊費）\n国内出張の宿泊費は、1泊あたり12,000円を上限として実費を支給する。"
    "ただし、東京都特別区、大阪市および名古屋市に宿泊する場合は、"
    "1泊あたり15,000円を上限とする。"
)
CHUNK = Chunk(
    doc_id="expense",
    doc_title="経費精算規程",
    chunk_index=3,
    heading="第4条（宿泊費）",
    start=182,
    end=182 + len(BODY),
    text=BODY,
)
CANDIDATES = [Candidate(score=0.9, chunk=CHUNK)]
QUOTE = (
    "ただし、東京都特別区、大阪市および名古屋市に宿泊する場合は、1泊あたり15,000円を上限とする。"
)


def test_引用の位置はチャンクの開始位置に足して求まる():
    span = locate(QUOTE, CHUNK)
    assert span is not None
    assert span.doc_id == "expense"
    assert span.start == CHUNK.start + BODY.find(QUOTE)
    assert span.end == span.start + len(QUOTE)
    assert span.text == QUOTE


def test_原文に無い引用は位置が出ない():
    assert locate("1泊あたり20,000円を上限とする。", CHUNK) is None


def test_空の引用は文書の先頭を指さない():
    """`"".find("")` は 0 を返すので、素通しにすると偽のスパンができる."""
    assert locate("", CHUNK) is None


def test_位置を特定できた主張():
    raw = RawAnswer(
        answer="15,000円まで支給されます。",
        claims=[RawClaim(text="東京23区は15,000円が上限。", source_id=1, quote=QUOTE)],
    )
    claims = verify_claims(raw, CANDIDATES)
    assert len(claims) == 1
    assert claims[0].status is ClaimStatus.LOCATED
    assert claims[0].is_located
    assert claims[0].span is not None
    assert claims[0].span.start == 227
    assert claims[0].doc_title == "経費精算規程"
    assert claims[0].heading == "第4条（宿泊費）"


def test_候補の番号が範囲外なら落ちる():
    for bad in (0, 2, -1, 99):
        raw = RawAnswer(answer="", claims=[RawClaim(text="x", source_id=bad, quote=QUOTE)])
        claims = verify_claims(raw, CANDIDATES)
        assert claims[0].status is ClaimStatus.OUT_OF_RANGE
        assert claims[0].span is None


def test_引用が原文に無ければ落ちる():
    raw = RawAnswer(
        answer="",
        claims=[RawClaim(text="x", source_id=1, quote="宿泊費は20,000円まで支給する。")],
    )
    claims = verify_claims(raw, CANDIDATES)
    assert claims[0].status is ClaimStatus.NOT_FOUND
    assert claims[0].span is None
    # 落ちても中身は残る（何が返ってきたか利用者に見せるため）
    assert claims[0].quote == "宿泊費は20,000円まで支給する。"


def test_落ちた引用も捨てずに返す():
    raw = RawAnswer(
        answer="",
        claims=[
            RawClaim(text="a", source_id=1, quote=QUOTE),
            RawClaim(text="b", source_id=9, quote=QUOTE),
            RawClaim(text="c", source_id=1, quote="存在しない引用"),
        ],
    )
    answer = build_cited_answer("質問", raw, CANDIDATES)
    assert len(answer.claims) == 3
    assert len(answer.located_claims) == 1
    assert answer.n_rejected == 2


def test_根拠が無いときは主張が空で返る():
    """棄却が効いた状態。異常ではなく、これが正しい形."""
    raw = RawAnswer(answer="文書には記載がありません。", claims=[])
    answer = build_cited_answer("育児休業は最長でどれくらい取得できますか。", raw, CANDIDATES)
    assert answer.claims == []
    assert answer.located_claims == []
    assert answer.n_rejected == 0
    assert answer.candidates == CANDIDATES


def test_同じ引用が2回出ても両方位置が付く():
    raw = RawAnswer(
        answer="",
        claims=[
            RawClaim(text="a", source_id=1, quote=QUOTE),
            RawClaim(text="b", source_id=1, quote=QUOTE),
        ],
    )
    claims = verify_claims(raw, CANDIDATES)
    assert [c.status for c in claims] == [ClaimStatus.LOCATED, ClaimStatus.LOCATED]
    assert claims[0].span == claims[1].span
