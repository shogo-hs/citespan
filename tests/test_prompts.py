"""プロンプトと出力スキーマのテスト."""

from citespan.models import Candidate, Chunk
from citespan.prompts import (
    ANSWER_SCHEMA,
    REJECTION_RULE,
    build_prompt,
    render_sources,
)


def _cand(i: int, heading: str, text: str) -> Candidate:
    return Candidate(
        score=1.0 - i * 0.1,
        chunk=Chunk(
            doc_id=f"d{i}",
            doc_title="社内規程",
            chunk_index=i,
            heading=heading,
            start=0,
            end=len(text),
            text=text,
        ),
    )


def test_候補は1から番号が振られる():
    text = render_sources([_cand(0, "第1条", "本文A"), _cand(1, "第2条", "本文B")])
    assert "文書[1]（社内規程 第1条）" in text
    assert "文書[2]（社内規程 第2条）" in text
    assert "文書[0]" not in text


def test_見出しが空でも括弧が崩れない():
    text = render_sources([_cand(0, "", "本文")])
    assert "文書[1]（社内規程）" in text


def test_候補が無ければ空文字():
    assert render_sources([]) == ""


def test_プロンプトに棄却の逃げ道が入る():
    """この1文が無いと、根拠が無くても引用が埋まる（記事の検証）."""
    prompt = build_prompt("質問です", [_cand(0, "第1条", "本文")])
    assert REJECTION_RULE in prompt
    assert "claims を空の配列" in prompt


def test_プロンプトに質問と候補の本文が入る():
    prompt = build_prompt("宿泊費はいくらまで出ますか。", [_cand(0, "第4条", "1泊15,000円まで。")])
    assert "宿泊費はいくらまで出ますか。" in prompt
    assert "1泊15,000円まで。" in prompt


def test_スキーマは3つとも必須で余計なキーを許さない():
    item = ANSWER_SCHEMA["properties"]["claims"]["items"]
    assert set(item["required"]) == {"text", "source_id", "quote"}
    assert item["additionalProperties"] is False
    assert ANSWER_SCHEMA["additionalProperties"] is False
    assert set(ANSWER_SCHEMA["required"]) == {"answer", "claims"}


def test_スキーマは引用をそのまま写せと指示している():
    """スキーマ側の説明文とプロンプト側の指示が食い違わないようにする."""
    desc = ANSWER_SCHEMA["properties"]["claims"]["items"]["properties"]["quote"]["description"]
    assert "一字一句" in desc
