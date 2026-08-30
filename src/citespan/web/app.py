"""引用の位置つき回答を見せる Web UI.

**この画面の存在理由は「引用を押すと原文の該当箇所へ飛べること」**。左の引用カードは
`target="viewer"` で右の `<iframe>` を差し替えるだけの素の HTML リンクなので、
JavaScript を1行も使わずに切り替えとスクロールが成立する。

**位置の計算はすべて Python 側で行う。** ブラウザ側で `textContent` から数えると
改行や空白の扱いでずれるため、反転表示は `/doc/{doc_id}?start=&end=` を受けた
サーバー側で原文を3つに割って組み立てる（`split_highlight`）。

起動:

    uv run uvicorn citespan.web.app:create_default_app --factory --port 8129
"""

from pathlib import Path
from urllib.parse import parse_qs, quote, urlencode

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from citespan.models import ClaimStatus, Document
from citespan.pipeline import CiteSpan

WEB_DIR = Path(__file__).resolve().parent

REJECT_REASONS = {
    ClaimStatus.NOT_FOUND: "モデルが原文に無い文を引用として返した",
    ClaimStatus.OUT_OF_RANGE: "存在しない番号を指した",
}
"""検証で落ちた引用を、なぜ落ちたかの日本語で見せるための対応表."""


def split_highlight(text: str, start: int | None, end: int | None) -> tuple[str, str, str]:
    """原文を「反転表示の前・反転表示する範囲・後」の3つに割る.

    **HTML を混ぜずに文字列のまま返す。** テンプレートの自動エスケープが3片それぞれに
    掛かるので、原文に `<script>` が入っていても文字として出る。範囲が原文の外を
    指していても落とさず、原文の長さに丸める（索引と原文がずれていても画面は出す）。

    Args:
        text: 元文書の全文。
        start: 反転表示の開始位置。`None` なら反転表示しない。
        end: 反転表示の終了位置（含まない）。

    Returns:
        `(前, 反転表示する範囲, 後)`。反転表示しないときは真ん中と後ろが空。
    """
    if start is None or end is None:
        return text, "", ""
    begin = max(0, min(start, len(text)))
    finish = max(begin, min(end, len(text)))
    if begin == finish:
        return text, "", ""
    return text[:begin], text[begin:finish], text[finish:]


async def _form(request: Request) -> dict[str, str]:
    """urlencoded なフォーム本文を読む.

    `python-multipart` を足さずに済ませるため、標準ライブラリで解く
    （この画面のフォームは文字列だけで、ファイルは受け取らない）。

    Args:
        request: POST のリクエスト。

    Returns:
        項目名から値への辞書。同じ名前が複数あれば最初のものを使う。
    """
    body = (await request.body()).decode("utf-8")
    return {k: v[0] for k, v in parse_qs(body).items() if v}


def _redirect_home(msg: str = "", err: str = "") -> RedirectResponse:
    """一覧に戻る。結果は文言をクエリに載せて伝える."""
    params = {k: v for k, v in (("msg", msg), ("err", err)) if v}
    return RedirectResponse(f"/?{urlencode(params)}" if params else "/", status_code=303)


def create_app(pipeline: CiteSpan) -> FastAPI:
    """パイプラインを受け取って FastAPI アプリを作る.

    **組み立て済みの `CiteSpan` を引数で受ける。** テストは fake を差し込むことで、
    Qdrant も OpenAI も無しに画面の全経路を通せる。

    Args:
        pipeline: 取り込みと質問応答の入口。

    Returns:
        `/static` を配ったうえで画面の経路を登録した FastAPI アプリ。
    """
    app = FastAPI(title="citespan")
    app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")
    templates = Jinja2Templates(directory=str(WEB_DIR / "templates"))
    # 文書 ID はファイル名そのままで `?` や `#` を含みうるので、URL に埋める前に必ず通す
    templates.env.filters["urlq"] = lambda value: quote(str(value), safe="")
    templates.env.globals["reject_reasons"] = REJECT_REASONS

    def load_doc(doc_id: str) -> Document:
        """文書を読む。無い ID とパスに使えない ID はどちらも 404 にする."""
        try:
            return pipeline.docstore.load(doc_id)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=f"文書が見つかりません: {doc_id}") from exc

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request, msg: str = "", err: str = "") -> HTMLResponse:
        """質問フォームと、取り込み済み文書の一覧."""
        context = {"documents": pipeline.documents(), "msg": msg, "err": err}
        return templates.TemplateResponse(request, "index.html", context)

    @app.post("/ask", response_class=HTMLResponse)
    async def ask(request: Request) -> Response:
        """質問に答え、引用カードと原文ビューアを並べて返す."""
        question = (await _form(request)).get("question", "").strip()
        if not question:
            return _redirect_home(err="質問を入力してください")
        answer = pipeline.ask(question)
        # 既定のビューアは1位の候補の文書。引用を押せばそのつど切り替わる
        viewer = answer.candidates[0].chunk.doc_id if answer.candidates else ""
        context = {
            "answer": answer,
            "located": answer.located_claims,
            "rejected": [c for c in answer.claims if not c.is_located],
            "viewer_doc_id": viewer,
        }
        return templates.TemplateResponse(request, "answer.html", context)

    @app.get("/doc/{doc_id}", response_class=HTMLResponse)
    def read_doc(
        request: Request, doc_id: str, start: int | None = None, end: int | None = None
    ) -> HTMLResponse:
        """原文の全文。`?start=&end=` を受けたらその範囲を `<mark id="hl">` で反転する."""
        doc = load_doc(doc_id)
        before, marked, after = split_highlight(doc.text, start, end)
        context = {
            "doc": doc,
            "before": before,
            "marked": marked,
            "after": after,
            "start": start,
            "end": end,
        }
        return templates.TemplateResponse(request, "doc.html", context)

    @app.post("/ingest")
    async def ingest(request: Request) -> RedirectResponse:
        """サーバー上のパスを取り込む（ファイルのアップロードは受けない）."""
        raw = (await _form(request)).get("path", "").strip()
        if not raw:
            return _redirect_home(err="取り込むパスを入力してください")
        try:
            results = pipeline.ingest_path(Path(raw).expanduser())
        except (OSError, ValueError) as exc:
            return _redirect_home(err=f"取り込めませんでした: {exc}")
        if not results:
            return _redirect_home(err=f"対象のファイルがありませんでした: {raw}")
        titles = "、".join(r.title for r in results)
        return _redirect_home(msg=f"{len(results)} 件取り込みました: {titles}")

    @app.post("/documents/{doc_id}/delete")
    def delete_doc(doc_id: str) -> RedirectResponse:
        """文書と、その索引を消す."""
        doc = load_doc(doc_id)
        pipeline.delete_document(doc.doc_id)
        return _redirect_home(msg=f"{doc.title} を削除しました")

    return app


def create_default_app() -> FastAPI:
    """設定から実物のパイプラインを組んでアプリを作る.

    Returns:
        `factory.build_pipeline()` を使う FastAPI アプリ。

    Note:
        `factory` は Qdrant と OpenAI を引くので、読み込みはこの関数の中に閉じてある。
    """
    from citespan.factory import build_pipeline

    return create_app(build_pipeline())
