"""候補チャンクの並べ方と、LLM に渡すプロンプト・出力スキーマ.

引用を作るのは LLM、位置を計算するのはこちら、という分担にしている。
LLM に文字位置を直接出させると、その数字が正しいかを確かめる手段が無い。
引用**文**を返させれば、原文に実在するかを `str.find` で機械的に判定できる。
"""

from collections.abc import Sequence
from typing import Any

from citespan.models import Candidate

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {
            "type": "string",
            "description": "利用者に見せる回答の全文。引用の番号は付けず、地の文だけを書く",
        },
        "claims": {
            "type": "array",
            "description": "回答を主張ごとに分け、1件ずつ根拠を付けたもの。根拠が無ければ空",
            "items": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "回答のうちの1つの主張。answer を分解したもの",
                    },
                    "source_id": {
                        "type": "integer",
                        "description": (
                            "根拠にした文書の番号。プロンプトの 文書[1] に対応する（1 始まり）"
                        ),
                    },
                    "quote": {
                        "type": "string",
                        "description": (
                            "根拠になった箇所を、その文書から一字一句そのまま抜き出したもの"
                        ),
                    },
                },
                # 3つとも必須。ただし必須にしただけでは「根拠が無いのに埋める」のを防げないので、
                # プロンプト側で claims を空にしてよいと明示する（REJECTION_RULE）。
                "required": ["text", "source_id", "quote"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["answer", "claims"],
    "additionalProperties": False,
}
"""方式2（構造化出力で引用文を返させる）の JSON スキーマ."""

REJECTION_RULE = (
    "文書に根拠が見つからない主張には引用を付けず、その場合は claims を空の配列にしてください。"
)
"""根拠が無いときの逃げ道.

**この1文が無いと、根拠が無くても claims が埋まる。** 元になった検証では、
3本の規程のどれにも書いていないことを聞いた質問に対し、モデルは「記載がない」と
正しく答えながら無関係な4条文を引用として付けてきた。引用文自体は原文どおりなので、
原文との照合では弾けない。この1文を足したところ claims は空になった
（ただし各条件1回ずつの観測なので、必ず直るとまでは言えない）。
"""

PROMPT_TEMPLATE = """以下の文書だけを根拠にして、質問に日本語で答えてください。

回答を主張ごとに分け、それぞれについて根拠にした文書の番号と、その文書からの引用を返してください。
引用は文書の本文を**一字一句そのまま**写してください。要約や言い換えをしてはいけません。
{rejection_rule}

{sources}

質問: {question}
"""


def render_sources(candidates: Sequence[Candidate]) -> str:
    """候補チャンクを `文書[1]` から始まる連番で並べる.

    この番号が、そのまま `source_id` として返ってくる。**1 始まり**なのは、
    自然文で「文書[0]」と書かせるとモデルが番号を飛ばしやすいため。

    Args:
        candidates: 検索で返ってきた候補（スコアの降順）。

    Returns:
        プロンプトに埋める文字列。
    """
    blocks = []
    for i, cand in enumerate(candidates, 1):
        chunk = cand.chunk
        label = f"{chunk.doc_title} {chunk.heading}".strip()
        blocks.append(f"文書[{i}]（{label}）\n{chunk.text.strip()}")
    return "\n\n".join(blocks)


def build_prompt(question: str, candidates: Sequence[Candidate]) -> str:
    """質問と候補から、生成に渡すプロンプトを組む.

    Args:
        question: 利用者の質問。
        candidates: 検索で返ってきた候補。

    Returns:
        プロンプトの全文。
    """
    return PROMPT_TEMPLATE.format(
        rejection_rule=REJECTION_RULE,
        sources=render_sources(candidates),
        question=question,
    )
