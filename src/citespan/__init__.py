"""citespan — 回答の主張ごとに、根拠になった元文書の文字位置を添えて返す RAG.

使い方の最短経路:

    from citespan.factory import build_pipeline

    cs = build_pipeline()
    cs.ingest_path(Path("examples/kitei"))
    answer = cs.ask("東京23区のホテルに出張で1泊します。宿泊費はいくらまで出ますか。")
    for claim in answer.located_claims:
        print(claim.text, claim.span.doc_id, claim.span.start, claim.span.end)

`factory` は Qdrant と OpenAI に触るので、それらを使わずに部品だけ組みたい場合は
`citespan.pipeline.CiteSpan` に自前の実装を渡す（`citespan.ports` の Protocol を満たすもの）。
"""

from citespan.models import (
    Candidate,
    Chunk,
    CitedAnswer,
    Claim,
    ClaimStatus,
    Document,
    DocumentMeta,
    RawAnswer,
    RawClaim,
    Span,
)
from citespan.pipeline import CiteSpan, IngestResult

__version__ = "0.1.0"

__all__ = [
    "Candidate",
    "Chunk",
    "CiteSpan",
    "CitedAnswer",
    "Claim",
    "ClaimStatus",
    "Document",
    "DocumentMeta",
    "IngestResult",
    "RawAnswer",
    "RawClaim",
    "Span",
    "__version__",
]
