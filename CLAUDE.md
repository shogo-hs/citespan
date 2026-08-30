# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 概要

**citespan** — 文書を取り込み、質問に答え、**回答の主張ごとに「どの文書の何文字目から
何文字目が根拠か」**を添えて返す RAG。Qdrant の payload にチャンクの元文書内の位置
（`start` / `end`）を持たせ、LLM が構造化出力で返した引用文を
`chunk.start + chunk.text.find(quote)` で元文書の位置に戻す。

スタックは **uv + Qdrant + FastAPI + Jinja2**。埋め込みは既定がローカルの
`cl-nagoya/ruri-v3-30m`（256次元・`[local]` extra）で、`CITESPAN_EMBED_BACKEND=openai`
でも動く。生成は OpenAI の構造化出力。配布は GitHub（`shogo-hs/citespan`）。

## 最重要

### 1. `data/docs/` が原文の正本。Qdrant は索引でしかない

引用の `start` / `end` は**元文書の全文の中の位置**を指す。全文は `data/docs/` にあり、
Qdrant に入っているのはそれを切ったチャンクの写しと座標だけ。

- **Qdrant のコレクションは消して作り直してよい。** 取り込み直せば同じ索引に戻る
- **`data/docs/` を消すと引用が指す先が失われる。** 位置だけ残っても原文が無ければ
  何も表示できない。`docker compose down -v` は索引を消すだけなので安全、
  `rm -rf data/` は取り返しがつかない

### 2. 取り込み済みの文書の本文を書き換えない

`Chunk` の不変条件は `document.text[start:end] == text`（`src/citespan/models.py`）。
元文書を1文字でも足せば、それ以降のチャンクの `start` / `end` が全部ずれる。
**ずれても例外は出ない** — 引用が原文の少し手前や後ろを指すようになるだけで、
壊れたことに気づけない。

直すときは本文を編集してから**その文書を取り込み直す**（`delete_document` してから
入れ直す）。編集だけして済ませない。

同じ理由で、チャンクの `text` を `strip()` してはいけない。前後の空白を落とすと
`start + len(text)` が `end` と合わなくなる。

### 3. Qdrant はホスト 6343

**6333 は既存の `qdrant-guide` コンテナ（guidepost-mcp 用）が使っている。**
`compose.yaml` はホスト側 6343 → コンテナ 6333 で出す。6333 を奪わないこと。

## よく使うコマンド

| 目的 | コマンド |
|------|----------|
| 依存導入 | `uv sync` |
| 依存導入（ローカル埋め込み込み） | `uv sync --extra local` |
| Qdrant 起動 | `docker compose up -d` |
| Qdrant 停止 | `docker compose down` |
| 取り込み | `uv run citespan ingest <dir>` |
| 質問 | `uv run citespan ask "<質問>"` |
| Web UI | `uv run citespan serve` |
| lint | `uv run ruff check .` |
| format | `uv run ruff format .` |
| 型チェック | `uv run mypy src` |
| テスト | `uv run pytest -q -m "not integration"` |
| テスト（Qdrant 込み） | `uv run pytest -q -m integration` |
| 一括チェック | `./scripts/check.sh` |

環境変数は `.env.example` に全項目がある。正本は `src/citespan/config.py`。

## 規約

- **Python は必ず `uv run python` で実行する。`python3` を直に叩かない**
  （`~/.claude/settings.json` の `permissions.deny` で拒否される）
- **型ヒント必須＋日本語 Google スタイル docstring 必須**（mypy `strict`、対象は `src`）
- **ruff**（line-length 100、`pydocstyle=google`）。日本語のため
  `D400`/`D403`/`D415`/`RUF001-003` を無視
- 実際の Qdrant に繋ぐテストは `@pytest.mark.integration` を付ける。付けないと
  コンテナの無い CI で落ちる
- 新規コードは必ず `./scripts/check.sh` を通すこと

## ディレクトリ構成

| パス | 中身 |
|------|------|
| `src/citespan/models.py` | 受け渡すデータの形。外部サービスを知らない |
| `src/citespan/ports.py` | `Embedder` / `VectorStore` / `AnswerGenerator` の Protocol |
| `src/citespan/adapters/` | Protocol の実装（Qdrant・OpenAI・ruri）。**ここだけが外部を知る** |
| `src/citespan/chunking.py` | 見出しで切り、切った位置を記録する |
| `src/citespan/citation.py` | LLM の引用を検証し、元文書の位置に戻す |
| `src/citespan/docstore.py` | `data/docs/` の読み書き |
| `src/citespan/prompts.py` | プロンプトと構造化出力のスキーマ |
| `src/citespan/pipeline.py` | 取り込みと質問の組み立て |
| `src/citespan/factory.py` | 設定から実装を選ぶ |
| `src/citespan/web/` | FastAPI の Web UI |
| `src/citespan/config.py` | 環境変数から読む設定。`.env.example` の正本 |
| `tests/` | テスト。`-m integration` が実 Qdrant を要るもの |
| `examples/` | 取り込みの例に使う文書 |
| `docs/adr/` | 設計判断の記録。方針を変えるときは既存を書き換えず新しい ADR を足す |
| `scripts/check.sh` | lint / format / 型 / テストの一括実行 |
| `compose.yaml` | Qdrant（ホスト 6343） |
| `citespan.service` | systemd ユニット（`MemoryHigh`/`MemoryMax` 明示） |
| `data/` | 取り込んだ文書（git 管理外・**正本**） |

## ポート

| 番号 | 用途 |
|------|------|
| 8129 | citespan の Web UI（`citespan serve`） |
| 6343 | citespan の Qdrant（`compose.yaml`） |
| 6333 | **別用途**（guidepost-mcp の `qdrant-guide`）。使わない |

同じ機体の 8123=tansu / 8124=html-hub / 8125=kanban / 8126=marimo /
8127=guidepost-mcp / 8128=zenn-preview も触らない。
