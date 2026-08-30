# citespan

質問に答え、**回答の主張ごとに「どの文書の何文字目から何文字目が根拠か」**を添えて返す RAG。

引用を原文の位置（span）まで戻すので、UI 側で該当箇所をそのまま反転表示できる。
「出典はこの文書です」ではなく「この文書の 1284〜1322 文字目です」まで出る。

## 仕組み

1. 取り込みのとき、文書を見出しで切り、**切り出した位置（`start` / `end`）をチャンクと一緒に
   Qdrant の payload へ入れる**
2. 質問のとき、候補チャンクに 1 始まりの番号を振ってプロンプトに並べ、LLM に
   「主張・根拠にした番号・原文からの引用文」を構造化出力で返させる
3. 返ってきた引用文を `chunk.start + chunk.text.find(quote)` で元文書の位置に戻す

位置は**元文書の先頭からの文字数**（0 始まり・終端を含まない）。バイト数ではないので
日本語でも見た目の文字数と一致する。

## 出力の形

`citespan ask` が返す `CitedAnswer` を JSON にしたもの（候補一覧の `candidates` は省略）。

```json
{
  "question": "出張の宿泊費はいくらまで出ますか",
  "answer": "国内出張の宿泊費は1泊あたり10,000円を上限として実費が支給されます。上限を超えた分は自己負担です。",
  "claims": [
    {
      "text": "国内出張の宿泊費は1泊あたり10,000円が上限",
      "source_id": 1,
      "quote": "国内出張における宿泊費は、1泊につき10,000円を上限として実費を支給する",
      "status": "located",
      "span": {
        "doc_id": "shukko-kitei",
        "start": 1284,
        "end": 1322,
        "text": "国内出張における宿泊費は、1泊につき10,000円を上限として実費を支給する"
      },
      "doc_title": "出張旅費規程",
      "heading": "第4条（宿泊費）"
    }
  ]
}
```

`status` は 3 種類。`located` は原文の位置を特定できたもの、それ以外は検証で落ちたもの
（下の「引用の検証」を参照）。**落ちた引用も捨てずに残す** — 黙って除くと
「引用が付かなかった」のか「付いたが検証で落ちた」のか区別できなくなるため。

`claims` が空になるのは異常ではない。取り込んだ文書に根拠が無ければ空で返り、
`answer` 側に「記載がない」旨が入る。

## インストール

```bash
git clone https://github.com/shogo-hs/citespan.git
cd citespan
uv sync
```

既定の埋め込み（ローカルの `cl-nagoya/ruri-v3-30m`）を使うなら optional extra が要る。
`sentence-transformers` 経由で torch が入るので数百 MB になる。

```bash
uv sync --extra local
```

ライブラリとして使うだけなら pip でも入る（PyPI にはまだ出していない）。

```bash
pip install git+https://github.com/shogo-hs/citespan.git
```

## Qdrant を起動する

```bash
docker compose up -d
```

ホスト側は **6343** で開く（6333 ではない）。停止は `docker compose down`、
索引ごと捨てるなら `docker compose down -v`。

**索引は捨ててよい。取り込み直せば戻る。** 捨ててはいけないのは元文書のほうで、
`data/docs/` を消すと引用の位置が指す先が無くなる。

## 使い方

```bash
uv run citespan ingest <dir>       # ディレクトリ配下の文書を取り込む
uv run citespan ask "<質問>"       # 引用付きで答える
uv run citespan serve              # Web UI（既定 http://127.0.0.1:8129）
```

Web UI では回答の引用をクリックすると、元文書の該当箇所が反転表示される。

## 設定

環境変数の接頭辞は `CITESPAN_`。`.env.example` を `.env` にコピーして書き換える。

| 環境変数 | 既定値 | 意味 |
|----------|--------|------|
| `CITESPAN_QDRANT_URL` | `http://localhost:6343` | Qdrant の繋ぎ先 |
| `CITESPAN_QDRANT_API_KEY` | （なし） | 認証のある Qdrant を使うときだけ |
| `CITESPAN_COLLECTION` | `citespan` | コレクション名 |
| `CITESPAN_DATA_DIR` | `data` | 元文書の置き場所（実体は `<data_dir>/docs/`） |
| `CITESPAN_EMBED_BACKEND` | `ruri` | `ruri`（ローカル）か `openai` |
| `CITESPAN_RURI_MODEL` | `cl-nagoya/ruri-v3-30m` | ローカル埋め込みのモデル |
| `CITESPAN_OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI 埋め込みのモデル |
| `CITESPAN_OPENAI_MODEL` | `gpt-5.6-luna` | 回答生成のモデル |
| `CITESPAN_TOP_K` | `4` | 1 問あたり LLM に渡すチャンク数 |
| `CITESPAN_MAX_CHARS` | `1200` | 候補 1 件あたりプロンプトに載せる最大文字数 |
| `CITESPAN_HOST` | `127.0.0.1` | `citespan serve` の待ち受けアドレス |
| `CITESPAN_PORT` | `8129` | `citespan serve` の待ち受けポート |

OpenAI の資格情報は citespan では受け取らない。`openai` の SDK が環境から直接読む。

`CITESPAN_OPENAI_MODEL` と `CITESPAN_OPENAI_EMBEDDING_MODEL` は、接頭辞なしの
`OPENAI_MODEL` / `OPENAI_EMBEDDING_MODEL` も見る。

## 引用の検証 — 何を弾いて、何を弾けないか

LLM が返した引用は、そのままでは信用できない。citespan は 2 つだけ機械的に確かめる。

**弾けるもの**

| 状態 | 何を見ているか |
|------|----------------|
| `out_of_range` | `source_id` がプロンプトに並べた候補の番号の範囲外。存在しない文書を指している |
| `not_found` | `quote` が候補チャンクの本文に文字列として存在しない。言い換えたか、作った |

どちらも文字列の一致で決まるので、判定に LLM を使わない。落ちた件数は
`CitedAnswer.n_rejected` で数えられる。

**弾けないもの**

- **その引用が、隣に書いてある主張を実際に支持しているか。** 原文に実在する文をそのまま
  引きながら、主張のほうが原文と違うことを言っている場合、検証は通る
- 引用が短すぎて文脈が変わる場合（原文の「〜ただし例外とする」を落として引くなど）
- 同じ文字列が 1 つのチャンクに複数回出るとき、どちらを指していたか
  （`str.find` の仕様で最初の 1 つになる）

つまり**「原文にこう書いてある」ことは保証するが、「だから主張が正しい」ことは保証しない**。
位置まで出すのは、そこを人間が 1 クリックで確かめられるようにするため。

## 開発

```bash
./scripts/check.sh                        # ruff / mypy / pytest
uv run pytest -q -m integration           # 実 Qdrant に繋ぐテスト（要 docker compose up）
```

常駐させる場合は `citespan.service`（systemd）を使う。手順はファイル末尾のコメントに書いてある。

## ライセンス

MIT
