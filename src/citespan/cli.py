"""コマンドライン.

    citespan ingest examples/kitei
    citespan ask "東京23区のホテルに出張で1泊します。宿泊費はいくらまで出ますか。"
    citespan serve

`ask` は**検証で落ちた引用も表示する**。黙って消すと、引用が付かなかったのか
付いたが落ちたのかを利用者が区別できない。
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from citespan import __version__
from citespan.models import CitedAnswer, ClaimStatus

REJECTED_REASON = {
    ClaimStatus.NOT_FOUND: "引用文が原文に見つからない（モデルが言い換えたか、作った）",
    ClaimStatus.OUT_OF_RANGE: "存在しない候補の番号を指している",
}


def format_answer(answer: CitedAnswer) -> str:
    """回答と引用を、端末で読める形に整える.

    Args:
        answer: 検証済みの回答。

    Returns:
        表示用の文字列。
    """
    lines = [answer.answer, ""]

    located = answer.located_claims
    if not located:
        lines.append("根拠: 文書の中に見つかりませんでした。")
    for i, claim in enumerate(located, 1):
        span = claim.span
        assert span is not None  # located なら必ず入っている
        where = f"{claim.doc_title or span.doc_id} {claim.heading or ''}".strip()
        lines.append(f"根拠 {i}  {where}  {span.start}〜{span.end} 文字目")
        lines.append(f"  「{claim.quote}」")

    rejected = [c for c in answer.claims if not c.is_located]
    if rejected:
        lines.append("")
        lines.append(f"検証で落ちた引用: {len(rejected)} 件")
        for claim in rejected:
            lines.append(f"  [{claim.source_id}] {REJECTED_REASON[claim.status]}")
            lines.append(f"      「{claim.quote[:60]}」")
    return "\n".join(lines)


def cmd_ingest(args: argparse.Namespace) -> int:
    """文書を取り込む."""
    from citespan.factory import build_pipeline

    pipeline = build_pipeline()
    results = pipeline.ingest_path(Path(args.path))
    for r in results:
        print(f"{r.doc_id}\t{r.title}\t{r.n_chars} 文字\t{r.n_chunks} チャンク")
    print(f"取り込み: {len(results)} 件")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    """質問して、引用付きの回答を出す."""
    from citespan.factory import build_pipeline

    pipeline = build_pipeline()
    if args.top_k:
        pipeline.top_k = args.top_k
    answer = pipeline.ask(args.question)
    print(answer.model_dump_json(indent=2) if args.json else format_answer(answer))
    return 0


def cmd_ls(args: argparse.Namespace) -> int:
    """取り込み済みの文書を一覧する."""
    from citespan.factory import build_pipeline

    for meta in build_pipeline().documents():
        print(f"{meta.doc_id}\t{meta.title}\t{meta.n_chars} 文字\t{meta.n_chunks} チャンク")
    return 0


def cmd_rm(args: argparse.Namespace) -> int:
    """文書と索引を消す."""
    from citespan.factory import build_pipeline

    build_pipeline().delete_document(args.doc_id)
    print(f"消しました: {args.doc_id}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Web UI を起動する."""
    import uvicorn

    from citespan.config import Settings
    from citespan.factory import build_pipeline
    from citespan.web.app import create_app

    settings = Settings()
    host = args.host or settings.host
    port = args.port or settings.port
    print(f"http://{host}:{port}")
    uvicorn.run(create_app(build_pipeline(settings)), host=host, port=port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """引数の定義を組む."""
    parser = argparse.ArgumentParser(
        prog="citespan",
        description="回答の主張ごとに、根拠になった元文書の文字位置を添えて返す RAG",
    )
    parser.add_argument("--version", action="version", version=f"citespan {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="文書を取り込む（ファイルまたはディレクトリ）")
    p_ingest.add_argument("path", help="取り込む .md / .txt のパス")
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="質問して引用付きで答えさせる")
    p_ask.add_argument("question", help="質問")
    p_ask.add_argument("--top-k", type=int, default=None, help="候補に載せるチャンク数")
    p_ask.add_argument("--json", action="store_true", help="JSON で出す")
    p_ask.set_defaults(func=cmd_ask)

    p_ls = sub.add_parser("ls", help="取り込み済みの文書を一覧する")
    p_ls.set_defaults(func=cmd_ls)

    p_rm = sub.add_parser("rm", help="文書と索引を消す")
    p_rm.add_argument("doc_id", help="消す文書の ID")
    p_rm.set_defaults(func=cmd_rm)

    p_serve = sub.add_parser("serve", help="Web UI を起動する")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """入口.

    Args:
        argv: コマンドライン引数。省略すると `sys.argv` を使う。

    Returns:
        終了コード。
    """
    args = build_parser().parse_args(argv)
    try:
        result: int = args.func(args)
        return result
    except (FileNotFoundError, ValueError) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
