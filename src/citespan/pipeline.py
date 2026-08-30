"""取り込みと質問応答の組み立て.

**この層は外部サービスを直接知らない。** 受け取るのは `ports` の Protocol を
満たす何かなので、テストでは fake を差し込んで全経路を API 無しで回せる。
実物を組み立てるのは `citespan.factory` の仕事。
"""

import re
import unicodedata
from pathlib import Path

from pydantic import BaseModel

from citespan.chunking import DEFAULT_MAX_CHARS, chunk_document
from citespan.citation import build_cited_answer
from citespan.docstore import DocumentStore
from citespan.models import Candidate, CitedAnswer, Document, DocumentMeta
from citespan.ports import AnswerGenerator, Embedder, VectorStore
from citespan.prompts import build_prompt

TEXT_SUFFIXES = (".md", ".markdown", ".txt")
"""取り込むファイルの拡張子。変換を挟む形式は扱わない（位置がずれるため）."""


class IngestResult(BaseModel):
    """1 文書を取り込んだ結果."""

    doc_id: str
    title: str
    n_chars: int
    n_chunks: int


def normalize_text(raw: str) -> str:
    """取り込む前にテキストを整える.

    改行コードだけを揃える。**それ以外は触らない。** 全角を半角に寄せるような
    正規化を掛けると、画面に出す原文と引用の位置がずれる。

    Args:
        raw: ファイルから読んだ文字列。

    Returns:
        改行を LF に揃え、BOM を除いた文字列。
    """
    return raw.replace("﻿", "").replace("\r\n", "\n").replace("\r", "\n")


def guess_title(text: str, fallback: str) -> str:
    """本文の先頭にある Markdown 見出しから題名を拾う.

    **見出し以外の行は題名にしない。** 条文だけを並べた文書の1行目は
    「第1条（目的）」のような中身の最初の項目で、文書の名前ではない。
    そういう文書では `fallback`（ふつうはファイル名）を題名にする。

    Args:
        text: 文書の全文。
        fallback: 見出しが無いときに使う名前。

    Returns:
        題名。
    """
    for line in text.split("\n", 20)[:20]:
        stripped = line.strip()
        if not stripped:
            continue
        matched = re.match(r"^#{1,6}\s+(.+)$", stripped)
        return matched.group(1).strip() if matched else fallback
    return fallback


def make_doc_id(path: Path) -> str:
    """ファイルパスから文書 ID を作る.

    ファイル名をそのまま使う。同じ名前のファイルを別のディレクトリから
    取り込むと上書きになるので、その場合は呼び出し側で ID を明示する。

    Args:
        path: 取り込むファイル。

    Returns:
        ファイル名（拡張子なし）を正規化したもの。
    """
    stem = unicodedata.normalize("NFC", path.stem).strip()
    return re.sub(r"[\\/\x00]", "_", stem) or "untitled"


class CiteSpan:
    """取り込みと質問応答をまとめた入口."""

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        generator: AnswerGenerator,
        docstore: DocumentStore,
        top_k: int = 4,
        max_chars: int = DEFAULT_MAX_CHARS,
    ) -> None:
        """部品を受け取る.

        Args:
            embedder: テキストを埋め込むもの。
            store: ベクトルと位置情報を保存するもの。
            generator: 引用付きの回答を返すもの。
            docstore: 元文書の全文を置く場所。
            top_k: 1 回の質問で候補に載せるチャンク数。
            max_chars: 1 チャンクの上限文字数。
        """
        self.embedder = embedder
        self.store = store
        self.generator = generator
        self.docstore = docstore
        self.top_k = top_k
        self.max_chars = max_chars

    def ingest_document(self, doc: Document) -> IngestResult:
        """文書1本を取り込む.

        同じ ID の文書が既にあれば、**先にそのチャンクを消してから入れ直す**。
        消さずに上書きすると、切り方が変わったときに古いチャンクが残る。

        Args:
            doc: 取り込む文書。

        Returns:
            取り込んだ結果の要約。
        """
        chunks = chunk_document(doc, max_chars=self.max_chars)
        self.store.ensure_collection(self.embedder.dim)
        self.store.delete_document(doc.doc_id)
        if chunks:
            vectors = self.embedder.embed_documents([c.text for c in chunks])
            self.store.upsert(chunks, vectors)
        self.docstore.save(doc)
        return IngestResult(
            doc_id=doc.doc_id,
            title=doc.title,
            n_chars=len(doc.text),
            n_chunks=len(chunks),
        )

    def ingest_file(self, path: Path, doc_id: str | None = None) -> IngestResult:
        """ファイル1本を取り込む.

        Args:
            path: `.md` / `.markdown` / `.txt` のいずれか。
            doc_id: 文書 ID。省略するとファイル名から作る。

        Returns:
            取り込んだ結果の要約。
        """
        text = normalize_text(path.read_text(encoding="utf-8"))
        return self.ingest_document(
            Document(
                doc_id=doc_id or make_doc_id(path),
                title=guess_title(text, path.stem),
                text=text,
                source_path=str(path),
            )
        )

    def ingest_path(self, path: Path) -> list[IngestResult]:
        """ファイルかディレクトリを取り込む.

        ディレクトリなら再帰的に探し、対象の拡張子のものだけを取り込む。

        Args:
            path: ファイルまたはディレクトリ。

        Returns:
            取り込んだ順の結果。

        Raises:
            FileNotFoundError: パスが存在しない場合。
        """
        if not path.exists():
            raise FileNotFoundError(f"見つかりません: {path}")
        if path.is_file():
            return [self.ingest_file(path)]
        targets = sorted(p for p in path.rglob("*") if p.suffix.lower() in TEXT_SUFFIXES)
        return [self.ingest_file(p) for p in targets]

    def search(self, question: str, limit: int | None = None) -> list[Candidate]:
        """質問に近いチャンクを引く.

        Args:
            question: 検索クエリ。
            limit: 返す件数。省略すると `top_k`。

        Returns:
            スコアの降順の候補。
        """
        vector = self.embedder.embed_query(question)
        return self.store.search(vector, limit or self.top_k)

    def ask(self, question: str) -> CitedAnswer:
        """質問に、引用と元文書の位置を添えて答える.

        候補が1件も無いときは生成を呼ばない（根拠が無いのにモデルに答えさせても、
        引用の付けようが無いため）。

        Args:
            question: 利用者の質問。

        Returns:
            主張ごとに検証済みの引用が付いた回答。
        """
        candidates = self.search(question)
        if not candidates:
            return CitedAnswer(
                question=question,
                answer="取り込んだ文書の中に、この質問に関係する箇所が見つかりませんでした。",
            )
        raw = self.generator.generate(build_prompt(question, candidates))
        return build_cited_answer(question, raw, candidates)

    def documents(self) -> list[DocumentMeta]:
        """取り込み済みの文書を一覧する.

        チャンク数は保存していないので、その場で切り直して数える
        （文書の数だけの処理で、埋め込みは呼ばない）。

        Returns:
            文書 ID 順の一覧。
        """
        metas: list[DocumentMeta] = []
        for doc_id in self.docstore.list_ids():
            doc = self.docstore.load(doc_id)
            metas.append(
                DocumentMeta(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    n_chars=len(doc.text),
                    n_chunks=len(chunk_document(doc, max_chars=self.max_chars)),
                )
            )
        return metas

    def delete_document(self, doc_id: str) -> None:
        """文書と、その索引を消す."""
        self.store.delete_document(doc_id)
        self.docstore.delete(doc_id)

    def excerpt(self, doc_id: str, start: int, end: int, margin: int = 120) -> str:
        """引用の周辺を切り出す（UI で前後の文脈を見せるため）.

        Args:
            doc_id: 文書 ID。
            start: 引用の開始位置。
            end: 引用の終了位置。
            margin: 前後に足す文字数。

        Returns:
            元文書から切り出した文字列。
        """
        text = self.docstore.load(doc_id).text
        return text[max(0, start - margin) : min(len(text), end + margin)]
